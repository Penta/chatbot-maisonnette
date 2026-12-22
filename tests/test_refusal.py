"""Tests des refus de Claude (stop_reason « refusal ») et des appels d'outil mal formés (« schema_enforcement_failed ») :
ce qui a été écrit avant n'est pas une réponse.
Lancer depuis la racine du projet : python -m unittest"""

import unittest
from types import SimpleNamespace
from unittest import mock

from bot.claude_client import MALFORMED_ERROR, REFUSAL_ERROR, REFUSAL_RESET_HINT, ClaudeClient, ClaudeError
from bot.memory import MEMORY_TOOL, ToolResult


def response(stop_reason: str, text: str | None) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0, server_tool_use=None)
    content = [SimpleNamespace(type="text", text=text)] if text is not None else []
    details = SimpleNamespace(type="refusal", category="cyber", explanation=None) if stop_reason == "refusal" else None
    return SimpleNamespace(stop_reason=stop_reason, stop_details=details, model="modele", usage=usage, content=content)


def client_answering(*responses: SimpleNamespace) -> ClaudeClient:
    client = ClaudeClient.__new__(ClaudeClient)  # sans __init__ : pas de client Anthropic à créer
    client.settings = SimpleNamespace(
        model="modele", max_tokens=100, api_timeout=1, web_search=False, presence=False, thinking=False,
        effort=None, price_input_per_mtok=None, price_output_per_mtok=None, price_web_search_per_1000=10.0)
    client.memory = None
    client.personality = lambda: "Tu es Rika."
    client._client = SimpleNamespace(messages=SimpleNamespace(create=mock.AsyncMock(side_effect=responses)))
    return client


class RefusalTest(unittest.IsolatedAsyncioTestCase):
    async def test_refusal_mid_answer_not_sent(self):
        # Refus en cours de route : le début de phrase n'est pas une réponse, il ne part pas sur Discord.
        client = client_answering(response("refusal", "Alors, pour commencer, il te faut"))
        with self.assertLogs("chatbot.claude", "WARNING") as logs, self.assertRaises(ClaudeError) as ctx:
            await client.ask([], [("Bonjour", [])])
        self.assertEqual(ctx.exception.user_message, REFUSAL_ERROR)
        self.assertIn("cyber", "\n".join(logs.output))

    async def test_discarded_text_not_logged(self):
        # Même avec une réflexion écrite dans le texte (retirée et journalisée d'ordinaire), le texte jeté
        # n'est pas recopié dans le journal.
        client = client_answering(response("refusal", "<thinking>adresse de Paulo</thinking>Alors"))
        with self.assertLogs("chatbot.claude", "INFO") as logs, self.assertRaises(ClaudeError):
            await client.ask([], [("Bonjour", [])])
        journal = "\n".join(logs.output)
        self.assertNotIn("Paulo", journal)
        self.assertIn("Refus de Claude (réponse, catégorie : cyber)", journal)

    async def test_refusal_before_answer(self):
        # Refus avant le premier mot : Rika ne prétend pas n'avoir rien trouvé à dire.
        client = client_answering(response("refusal", None))
        with self.assertLogs("chatbot.claude", "WARNING"), self.assertRaises(ClaudeError) as ctx:
            await client.ask([], [("Bonjour", [])])
        self.assertEqual(ctx.exception.user_message, REFUSAL_ERROR)

    async def test_reset_suggested_when_memory_may_be_the_cause(self):
        # Dans le salon dédié, c'est peut-être la conversation gardée en mémoire qui déclenche le refus : tous les
        # messages suivants seraient refusés aussi, sans que personne sache quoi faire. Une mention n'a pas de mémoire.
        client = client_answering(response("refusal", None))
        history = [{"role": "user", "content": "Salut"}, {"role": "assistant", "content": "Coucou"}]
        with self.assertLogs("chatbot.claude", "WARNING"), self.assertRaises(ClaudeError) as ctx:
            await client.ask(history, [("Bonjour", [])])
        self.assertEqual(ctx.exception.user_message, f"{REFUSAL_ERROR} {REFUSAL_RESET_HINT}")
        self.assertIn("/reset", REFUSAL_RESET_HINT)

    async def test_custom_status_refused(self):
        client = client_answering(response("refusal", "Fatiguée mais"))
        with self.assertLogs("chatbot.claude", "WARNING"):
            self.assertIsNone(await client.write_custom_status("pensee", "18:00", "1 heure", [], 128))

    async def test_normal_answer_unchanged(self):
        client = client_answering(response("end_turn", "Salut !"))
        self.assertEqual((await client.ask([], [("Bonjour", [])])).text, "Salut !")


class MalformedToolCallTest(unittest.IsolatedAsyncioTestCase):
    """À partir d'Opus 5.6, une réponse s'arrête (« schema_enforcement_failed ») quand un appel d'outil ne respecte pas
    le format imposé : elle est jetée en entier, sans exécuter ses autres appels, et demandée une deuxième fois."""

    async def test_asked_again_once(self):
        failed = response("schema_enforcement_failed", "Je note ça.")
        failed.content.append(SimpleNamespace(type="tool_use", id="appel", name=MEMORY_TOOL["name"], input={}))
        failed.usage.output_tokens = 500
        client = client_answering(failed, response("end_turn", "Trois chats, la chance !"))
        client.settings.memory_max_operations = 5
        client.memory = mock.Mock(run=mock.AsyncMock(return_value=ToolResult("Noté.")), member_limit=3000,
                                  server_limit=5000)
        client.memory.system_context.return_value = ""
        with self.assertLogs("chatbot.claude", "INFO") as logs:
            answer = await client.ask([], [("J'ai trois chats.", [])])
        self.assertEqual(answer.text, "Trois chats, la chance !")
        client.memory.run.assert_not_awaited()
        first, second = (call.kwargs for call in client._client.messages.create.await_args_list)
        self.assertEqual(second, first)  # même demande : la réponse jetée n'y figure pas
        self.assertIn("sortie : 501 tokens", "\n".join(logs.output))  # jetée, mais facturée

    async def test_text_not_kept(self):
        # Sans appel d'outil après lui, le texte jeté ne se colle pas au début de la vraie réponse.
        client = client_answering(response("schema_enforcement_failed", "Je note"), response("end_turn", "Salut !"))
        with self.assertLogs("chatbot.claude", "WARNING"):
            self.assertEqual((await client.ask([], [("Bonjour", [])])).text, "Salut !")

    async def test_error_if_it_fails_again(self):
        client = client_answering(*[response("schema_enforcement_failed", "Je note") for _ in range(2)])
        with self.assertLogs("chatbot.claude", "WARNING"), self.assertRaises(ClaudeError) as ctx:
            await client.ask([], [("Bonjour", [])])
        self.assertEqual(ctx.exception.user_message, MALFORMED_ERROR)


if __name__ == "__main__":
    unittest.main()
