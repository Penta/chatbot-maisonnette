"""Tests du tri d'un univers d'anime par Claude (histoire principale, sans résumés ni remontages).
Lancer depuis la racine du projet : python -m unittest"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from bot.claude_client import UNIVERSE_SCHEMA, ClaudeClient

LINES = ["- 80 : Gundam (TV, 1979-04, 43 épisodes) ; liens : SUMMARY 81, SEQUEL 85",
         "- 81 : Gundam I (MOVIE, 1981-03, film) ; liens : PARENT 80",
         "- 85 : Z Gundam (TV, 1985-03, 50 épisodes) ; liens : PREQUEL 80"]


def response(text: str | None, stop_reason: str = "end_turn") -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0, server_tool_use=None)
    content = [SimpleNamespace(type="text", text=text)] if text is not None else []
    details = SimpleNamespace(type="refusal", category="cyber", explanation=None) if stop_reason == "refusal" else None
    return SimpleNamespace(stop_reason=stop_reason, stop_details=details, model="modele", usage=usage, content=content)


def client_answering(*answers) -> ClaudeClient:
    client = ClaudeClient.__new__(ClaudeClient)  # sans __init__ : pas de client Anthropic à créer
    client.settings = SimpleNamespace(
        model="claude-sonnet-5-5", api_timeout=1, price_input_per_mtok=None, price_output_per_mtok=None,
        price_web_search_per_1000=10.0)
    client._client = SimpleNamespace(messages=SimpleNamespace(create=mock.AsyncMock(side_effect=answers)))
    return client


class MainStoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_identifiers_to_keep(self):
        client = client_answering(response(json.dumps({"garder": [80, 85]})))
        with self.assertLogs("chatbot.claude", "INFO"):  # consommation journalisée, comme tout appel
            self.assertEqual(await client.main_story(LINES, []), [80, 85])
        params = client._client.messages.create.await_args.kwargs
        prompt = params["messages"][0]["content"]
        self.assertIn("À trier :\n" + "\n".join(LINES), prompt)
        self.assertNotIn("Déjà triés", prompt)
        # Réponse au format imposé : rien d'autre qu'une liste d'identifiants à lire.
        self.assertEqual(params["extra_body"]["output_config"],
                         {"effort": "low", "format": {"type": "json_schema", "schema": UNIVERSE_SCHEMA}})

    async def test_what_is_already_sorted_given(self):
        client = client_answering(response('{"garder": []}'))
        with self.assertLogs("chatbot.claude", "INFO"):
            self.assertEqual(await client.main_story(LINES[1:2], ["- 80 : Gundam (1979) : gardé"]), [])
        prompt = client._client.messages.create.await_args.kwargs["messages"][0]["content"]
        self.assertIn("Déjà triés, à ne pas redonner :\n- 80 : Gundam (1979) : gardé", prompt)

    async def test_only_whole_numbers_kept(self):
        client = client_answering(response('{"garder": [80, "85", true, 85.5, 85]}'))
        with self.assertLogs("chatbot.claude", "INFO"):
            self.assertEqual(await client.main_story(LINES, []), [80, 85])

    async def test_unusable_answer(self):
        # Coupée (max_tokens) ou hors format : rien n'est trié, tout sera gardé (voir PresenceManager.main_story).
        for text in ('{"garder": [80,', '{"autre": [80]}', '{"garder": 80}', "[80, 85]"):
            with self.subTest(text=text), self.assertLogs("chatbot.claude", "WARNING"):
                self.assertIsNone(await client_answering(response(text)).main_story(LINES, []))

    async def test_refusal(self):
        client = client_answering(response('{"garder": [', stop_reason="refusal"))
        with self.assertLogs("chatbot.claude", "WARNING") as logs:
            self.assertIsNone(await client.main_story(LINES, []))
        self.assertIn("tri d'un univers d'anime", "\n".join(logs.output))

    async def test_format_never_matched(self):
        # Opus 5.6 : réponse arrêtée faute de respecter le format imposé. Même lisible, elle n'est pas complète.
        client = client_answering(response('{"garder": [80]}', stop_reason="schema_enforcement_failed"))
        with self.assertLogs("chatbot.claude", "WARNING") as logs:
            self.assertIsNone(await client.main_story(LINES, []))
        self.assertIn("réponse inutilisable", "\n".join(logs.output))

    async def test_api_unreachable(self):
        client = client_answering(asyncio.TimeoutError())
        with self.assertLogs("chatbot.claude", "WARNING"):
            self.assertIsNone(await client.main_story(LINES, []))


if __name__ == "__main__":
    unittest.main()
