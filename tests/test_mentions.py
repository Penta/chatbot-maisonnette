"""Tests des mentions hors du salon dédié : une rafale ne lance pas un appel par message.
Lancer depuis la racine du projet : python -m unittest"""

import asyncio
import contextlib
import unittest
from unittest import mock

import aiohttp
import discord

from bot.attachments import HeldFiles
from bot.claude_client import ClaudeError
from bot.discord_bot import CUT_ERROR, UNEXPECTED_ERROR, ChatBot, Posted
from bot.discord_bot import typing as real_typing  # la classe de tests remplace bot.discord_bot.typing
from bot.media import PDF_MEDIA_TYPE, ImageData

CHANNEL_ID = 20


def fake_bot() -> mock.Mock:
    bot = mock.Mock()
    bot._mentions, bot._waiters, bot._pending, bot._preparing = {}, {}, {}, {}
    bot._deleted, bot._waiting = set(), set()
    bot.held_files = HeldFiles()
    bot.history.delete = mock.AsyncMock(return_value=False)
    bot.available.return_value = True
    lock = asyncio.Lock()
    bot.history.lock.return_value = lock
    bot.answer_mentions = lambda channel, late=None: ChatBot.answer_mentions(bot, channel, late)
    bot.answer_mention = lambda mentions, late=None: ChatBot.answer_mention(bot, mentions, late)
    bot.mention_part = lambda message: ChatBot.mention_part(bot, message)
    bot.mention_context = lambda channel, ids, before=None: ChatBot.mention_context(bot, channel, ids, before)
    bot.describe_quoted = ChatBot.describe_quoted
    bot.forwarded_text = lambda message: ChatBot.forwarded_text(bot, message)
    bot.clean_mentions = mock.AsyncMock(side_effect=lambda text, guild: text.replace("<@1>", "@Paulo"))
    bot.settings.context_message_limit = 20
    bot.settings.pdf_max_pages = 100
    bot.presence_note.return_value = None
    bot.timestamp = lambda message: "03/11/2026 18:00"
    bot.read_reply = mock.AsyncMock(return_value=(None, [], []))
    bot.read_gif = mock.AsyncMock(return_value=None)  # pas de GIF du sélecteur de Discord
    bot.member_notes = mock.AsyncMock(return_value="")
    bot.claude.ask = mock.AsyncMock(return_value=mock.Mock(text="Coucou"))
    bot.send_answer = mock.AsyncMock(return_value=Posted([100]))
    bot.safe_reply = mock.AsyncMock()
    return bot


def fake_mention(message_id: int, text: str, channel: mock.Mock) -> mock.Mock:
    message = mock.Mock(id=message_id, clean_content=f"@Rika {text}", attachments=[], stickers=[])
    message.channel = channel
    message.guild.me.display_name = "Rika"
    message.author.display_name = message.author.name = f"membre{message_id}"
    return message


def fake_channel(history: list) -> mock.Mock:
    channel = mock.Mock(id=CHANNEL_ID)
    channel.name = "général"

    async def read(limit, before):
        for msg in reversed([m for m in history if before is None or m.id < before.id][-limit:]):
            yield msg
    channel.history = read
    return channel


@mock.patch("bot.discord_bot.typing", lambda channel: contextlib.nullcontext())
@mock.patch("bot.discord_bot.emoji_names", lambda guild: [])
class MentionTest(unittest.IsolatedAsyncioTestCase):
    async def test_typing_failure_does_not_stop_the_answer(self):
        errors = (discord.DiscordServerError(mock.Mock(status=503, reason="indisponible"), "panne"),
                  aiohttp.ClientConnectionError("réseau coupé"), TimeoutError("délai dépassé"))
        for error in errors:
            with self.subTest(type(error).__name__):
                channel = mock.Mock()
                channel.typing.return_value.__aenter__ = mock.AsyncMock(side_effect=error)
                reached = False
                with self.assertLogs("chatbot.discord", "WARNING"):
                    async with real_typing(channel):
                        reached = True
                self.assertTrue(reached)

    async def test_burst_grouped(self):
        # 10 mentions en rafale : la première part seule, les 9 autres attendent puis partent ensemble.
        bot = fake_bot()
        calls, release = [], asyncio.Event()

        async def answer(mentions, late=None):
            calls.append([m.id for m in mentions])
            await release.wait()
        bot.answer_mention = answer
        channel = mock.Mock(id=CHANNEL_ID)
        tasks = [asyncio.create_task(ChatBot.handle_mention(bot, mock.Mock(id=1, channel=channel, attachments=[])))]
        await asyncio.sleep(0)
        tasks += [asyncio.create_task(ChatBot.handle_mention(bot, mock.Mock(id=i, channel=channel, attachments=[])))
                  for i in range(2, 11)]
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(*tasks)
        self.assertEqual(calls, [[1], list(range(2, 11))])
        self.assertEqual(bot._mentions, {})

    async def test_one_call_for_grouped_mentions(self):
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        history += [mock.Mock(id=1, clean_content="salut tout le monde", attachments=[], stickers=[]),
                    fake_mention(2, "ça va ?", channel),
                    mock.Mock(id=3, clean_content="il dort", attachments=[], stickers=[]),
                    fake_mention(4, "réveille-toi", channel)]
        for msg in history:
            msg.author.display_name = msg.author.name = f"membre{msg.id}"
        bot._mentions[CHANNEL_ID] = [history[3], history[1]]
        await ChatBot.answer_mentions(bot, channel)

        bot.claude.ask.assert_awaited_once()
        parts = bot.claude.ask.await_args.args[1]
        self.assertEqual(len(parts), 2)  # une partie par mention, dans l'ordre
        context, second = parts[0][0], parts[1][0]
        self.assertIn("salut tout le monde", context)
        self.assertIn("il dort", context)
        self.assertNotIn("membre2 : ", context)  # la mention n'est pas recopiée dans le contexte
        self.assertTrue(context.endswith("membre2 te mentionne et écrit : ça va ?"))
        self.assertEqual(second, "03/11/2026 18:00, membre4 te mentionne et écrit : réveille-toi")
        bot.member_notes.assert_awaited_once_with([history[1], history[3]])
        bot.send_answer.assert_awaited_once_with(history[3], "Coucou", reply=False)

    async def test_forward_in_context(self):
        # Alice transfère un message, puis Bob demande à Rika ce qu'elle en pense : un transfert n'a ni texte ni
        # fichier à lui, il était sauté et Rika ne voyait pas de quoi on lui parlait.
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        snapshot = mock.Mock(content="Sortie de <@1> le 12 mars", attachments=[mock.Mock(filename="affiche.png")],
                             stickers=[])
        forward = mock.Mock(id=1, clean_content="", attachments=[], stickers=[], message_snapshots=[snapshot])
        forward.author.display_name = forward.author.name = "Alice"
        history += [forward, fake_mention(2, "t'en penses quoi ?", channel)]
        await ChatBot.answer_mention(bot, history[1:])
        self.assertIn("Alice : [message transféré] « Sortie de @Paulo le 12 mars » [pièce jointe]",
                      bot.claude.ask.await_args.args[1][0][0])

    async def test_long_forward_in_context_not_cut(self):
        # « Je transfère un article, @Rika résume-le » : le transfert est un message de la discussion comme les
        # autres, pas une citation (coupée à QUOTE_MAX_LENGTH). Rika doit le lire en entier.
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        article = "Annonce officielle. " + "Le studio détaille la suite du jeu. " * 30 + "Sortie le 12 mars."
        snapshot = mock.Mock(content=article, attachments=[], stickers=[])
        forward = mock.Mock(id=1, clean_content="", attachments=[], stickers=[], message_snapshots=[snapshot])
        forward.author.display_name = forward.author.name = "Alice"
        history += [forward, fake_mention(2, "résume-le", channel)]
        await ChatBot.answer_mention(bot, history[1:])
        self.assertIn(f"Alice : [message transféré] « {article} »", bot.claude.ask.await_args.args[1][0][0])

    async def test_grouped_answer_sees_previous_answer(self):
        # La réponse à la 1re mention est postée après les mentions regroupées : elle doit être dans le contexte.
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        history += [fake_mention(1, "tu fais quoi ce soir ?", channel), fake_mention(2, "?", channel),
                    fake_mention(3, "réponds !", channel),
                    mock.Mock(id=4, clean_content="Je regarde un film !", attachments=[], stickers=[])]
        history[3].author.display_name = history[3].author.name = "Rika"
        await ChatBot.answer_mention(bot, history[1:3])
        self.assertIn("Rika : Je regarde un film !", bot.claude.ask.await_args.args[1][0][0])

    async def test_late_context_stops_at_last_mention(self):
        # En retard, la discussion qui a suivi les mentions ne remplace pas celle qui les entoure.
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        history += [mock.Mock(id=1, clean_content="avant", attachments=[], stickers=[]),
                    fake_mention(2, "tu es là ?", channel),
                    mock.Mock(id=3, clean_content="après", attachments=[], stickers=[])]
        for msg in history:
            msg.author.display_name = msg.author.name = f"membre{msg.id}"
        bot.presence.late_note.return_value = "(en retard)"
        await ChatBot.answer_mention(bot, [history[1]], late=mock.Mock())
        context = bot.claude.ask.await_args.args[1][0][0]
        self.assertIn("avant", context)
        self.assertNotIn("après", context)

    async def test_refused_attachment_drops_only_that_mention(self):
        bot = fake_bot()
        channel = fake_channel([])
        first, second = fake_mention(1, "regarde", channel), fake_mention(2, "et ça ?", channel)
        bot.mention_part = mock.AsyncMock(side_effect=[None, ("texte", [])])
        await ChatBot.answer_mention(bot, [first, second])
        self.assertEqual(bot.claude.ask.await_args.args[1], [("texte", [])])
        bot.member_notes.assert_awaited_once_with([second])

    async def test_error_warns_every_author(self):
        bot = fake_bot()
        channel = fake_channel([])
        first, second = fake_mention(1, "salut", channel), fake_mention(2, "coucou", channel)
        bot.claude.ask.side_effect = ClaudeError("Erreur.")
        await ChatBot.answer_mention(bot, [first, second])
        self.assertCountEqual(bot.safe_reply.await_args_list, [mock.call(first, "Erreur."), mock.call(second, "Erreur.")])

    async def test_answers_without_context_when_discord_fails(self):
        # Le contexte n'est qu'un complément : la panne ne doit pas priver la personne de sa réponse.
        errors = (discord.DiscordServerError(mock.Mock(status=503, reason="indisponible"), "panne"),
                  aiohttp.ClientConnectionError("réseau coupé"), TimeoutError("délai dépassé"))
        for error in errors:
            with self.subTest(type(error).__name__):
                bot = fake_bot()
                channel = fake_channel([])

                async def failing(limit, before, error=error):
                    raise error
                    yield  # générateur, comme channel.history
                channel.history = failing
                message = fake_mention(1, "salut", channel)
                with self.assertLogs("chatbot.discord", "WARNING") as logs:
                    await ChatBot.answer_mention(bot, [message])
                self.assertIn("sans ce contexte", logs.output[0])
                bot.claude.ask.assert_awaited_once()
                bot.send_answer.assert_awaited_once()
                bot.safe_reply.assert_not_awaited()

    async def test_context_read_before_the_failure_is_kept(self):
        bot = fake_bot()
        channel = fake_channel([])
        earlier = mock.Mock(id=1, clean_content="bonjour", attachments=[], stickers=[])
        earlier.author.display_name = earlier.author.name = "membre1"

        async def failing(limit, before):
            yield earlier
            raise discord.DiscordServerError(mock.Mock(status=503, reason="indisponible"), "panne")
        channel.history = failing
        with self.assertLogs("chatbot.discord", "WARNING"):
            await ChatBot.answer_mention(bot, [fake_mention(2, "salut", channel)])
        self.assertIn("membre1 : bonjour", bot.claude.ask.await_args.args[1][0][0])

    async def test_unexpected_error_while_preparing_call_warns_author(self):
        bot = fake_bot()
        channel = fake_channel([])
        bot.mention_context = mock.AsyncMock(side_effect=RuntimeError("panne"))
        message = fake_mention(1, "salut", channel)
        with self.assertLogs("chatbot.discord", "ERROR"):
            await ChatBot.answer_mention(bot, [message])
        bot.safe_reply.assert_awaited_once_with(message, UNEXPECTED_ERROR)

    async def test_unreadable_mention_warned_and_others_answered(self):
        bot = fake_bot()
        channel = fake_channel([])
        first, second = fake_mention(1, "salut", channel), fake_mention(2, "coucou", channel)
        bot.mention_part = mock.AsyncMock(side_effect=[aiohttp.ClientConnectionError("réseau coupé"), ("coucou", [])])
        with self.assertLogs("chatbot.discord", "ERROR"):
            await ChatBot.answer_mention(bot, [first, second])
        bot.safe_reply.assert_awaited_once_with(first, UNEXPECTED_ERROR)
        bot.send_answer.assert_awaited_once()
        self.assertEqual(bot.send_answer.await_args.args[0], second)

    async def test_long_text_files_split(self):
        # Quatre mentions avec un fichier texte de 100 Ko : trop longues pour partir dans la même requête.
        bot = fake_bot()
        channel = fake_channel([])
        mentions = [fake_mention(i, "lis ça", channel) for i in (1, 2, 3, 4)]
        bot.mention_part = mock.AsyncMock(return_value=("x" * 100_000, []))
        await ChatBot.answer_mention(bot, mentions)
        self.assertEqual([len(call.args[1]) for call in bot.claude.ask.await_args_list], [3, 1])

    async def test_heavy_mentions_split(self):
        # Deux mentions avec chacune un PDF de 15 Mo : trop lourdes pour une seule requête, elles reçoivent
        # deux réponses à la suite, et la seconde voit la première dans le contexte.
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        history += [mock.Mock(id=1, clean_content="salut", attachments=[], stickers=[]),
                    fake_mention(2, "lis ça", channel), fake_mention(3, "et ça", channel)]
        history[0].author.display_name = history[0].author.name = "membre1"
        heavy = ImageData(PDF_MEDIA_TYPE, bytes(15_000_000), name="doc.pdf")
        bot.mention_part = mock.AsyncMock(side_effect=[("lis ça", [heavy]), ("et ça", [heavy])])

        async def post(message, text, reply=False):
            answer = mock.Mock(id=len(history) + 1, clean_content=text, attachments=[], stickers=[])
            answer.author.display_name = answer.author.name = "Rika"
            history.append(answer)
            return Posted([answer.id])
        bot.send_answer = mock.AsyncMock(side_effect=post)
        await ChatBot.answer_mention(bot, history[1:3])

        first, second = (call.args[1] for call in bot.claude.ask.await_args_list)
        self.assertEqual([len(first), len(second)], [1, 1])
        self.assertIn("membre1 : salut", first[0][0])
        self.assertTrue(first[0][0].endswith("lis ça"))
        self.assertNotIn("Rika : Coucou", first[0][0])
        self.assertIn("Rika : Coucou", second[0][0])
        self.assertTrue(second[0][0].endswith("et ça"))
        self.assertEqual(bot.member_notes.await_args_list, [mock.call([history[1]]), mock.call([history[2]])])
        self.assertEqual(bot.send_answer.await_args_list,
                         [mock.call(history[1], "Coucou", reply=True), mock.call(history[2], "Coucou", reply=True)])

    def heavy_split_setup(self, late: bool):
        """Deux mentions trop lourdes pour une seule requête, suivies d'un message d'un membre ;
        chaque réponse du bot est ajoutée au salon."""
        bot = fake_bot()
        history = []
        channel = fake_channel(history)
        history += [fake_mention(1, "lis ça", channel), fake_mention(2, "et ça", channel)]
        heavy = ImageData(PDF_MEDIA_TYPE, bytes(15_000_000), name="doc.pdf")
        bot.mention_part = mock.AsyncMock(side_effect=[("lis ça", [heavy]), ("et ça", [heavy])])
        bot.presence.late_note.return_value = "(en retard)"
        for message in history:
            message.guild.me.display_name = message.guild.me.name = "Rika"
        if late:
            history.append(mock.Mock(id=3, clean_content="après", attachments=[], stickers=[]))
            history[2].author.display_name = history[2].author.name = "membre3"
        answers = iter(["Réponse un", "Réponse deux"])
        bot.claude.ask = mock.AsyncMock(side_effect=lambda *a, **k: mock.Mock(text=next(answers)))

        async def post(message, text, reply=False):
            answer = mock.Mock(id=len(history) + 1, clean_content=text, attachments=[], stickers=[])
            answer.author.display_name = answer.author.name = "Rika"
            history.append(answer)
            return Posted([answer.id])
        bot.send_answer = mock.AsyncMock(side_effect=post)
        return bot, history[:2]

    async def test_heavy_split_next_group_sees_answered_mention(self):
        # La 2e réponse voit la 1re mention (déjà traitée) comme un message normal, et la réponse du bot.
        bot, mentions = self.heavy_split_setup(late=False)
        await ChatBot.answer_mention(bot, mentions)
        first, second = (call.args[1][0][0] for call in bot.claude.ask.await_args_list)
        self.assertNotIn("membre1 : ", first)
        self.assertNotIn("membre2 : ", first)
        self.assertIn("membre1 : @Rika lis ça", second)
        self.assertNotIn("membre2 : ", second)  # la mention en cours reste décrite à part
        self.assertIn("Rika : Réponse un", second)

    async def test_late_heavy_split_next_group_sees_previous_answer(self):
        # En retard, le contexte s'arrête à la dernière mention, mais la 2e réponse voit quand même
        # la 1re mention et la réponse que le bot vient d'y faire.
        bot, mentions = self.heavy_split_setup(late=True)
        await ChatBot.answer_mention(bot, mentions, late=mock.Mock())
        first, second = (call.args[1][0][0] for call in bot.claude.ask.await_args_list)
        self.assertNotIn("Réponse un", first)
        self.assertIn("membre1 : @Rika lis ça", second)
        self.assertIn("Rika : Réponse un", second)
        self.assertNotIn("membre2 : ", second)
        self.assertNotIn("après", second)
        self.assertLess(second.index("membre1 : @Rika lis ça"), second.index("Rika : Réponse un"))

    async def test_all_refused_no_call(self):
        bot = fake_bot()
        channel = fake_channel([])
        bot.mention_part = mock.AsyncMock(return_value=None)
        await ChatBot.answer_mention(bot, [fake_mention(1, "regarde", channel)])
        bot.claude.ask.assert_not_awaited()
        bot.send_answer.assert_not_awaited()

    async def test_deleted_while_reading_not_answered(self):
        bot = fake_bot()
        channel = fake_channel([])
        first, second = fake_mention(1, "regarde", channel), fake_mention(2, "et ça ?", channel)

        async def read(message):
            if message is first:  # supprimée pendant le téléchargement de sa pièce jointe
                await ChatBot.forget_deleted(bot, CHANNEL_ID, {1})
            return f"texte {message.id}", []
        bot.mention_part = read
        await ChatBot.answer_mention(bot, [first, second])
        self.assertEqual(bot.claude.ask.await_args.args[1], [("texte 2", [])])
        bot.send_answer.assert_awaited_once_with(second, "Coucou", reply=False)

    async def test_deleted_before_answer_not_answered(self):
        # Supprimée pendant que Rika met à jour le registre des membres, avant d'entrer dans la file.
        bot = fake_bot()
        await ChatBot.forget_deleted(bot, CHANNEL_ID, {1})
        await ChatBot.answer_mention(bot, [fake_mention(1, "salut", fake_channel([]))])
        bot.claude.ask.assert_not_awaited()

    async def test_deleted_during_answer_not_sent(self):
        bot = fake_bot()
        channel = fake_channel([])

        async def ask(*args, **kwargs):
            await ChatBot.forget_deleted(bot, CHANNEL_ID, {1})
            return mock.Mock(text="Coucou")
        bot.claude.ask.side_effect = ask
        await ChatBot.answer_mention(bot, [fake_mention(1, "salut", channel)])
        bot.send_answer.assert_not_awaited()

    async def test_cut_answer_author_warned(self):
        # Seul le début de la réponse est parti : l'auteur sait qu'il peut redemander la fin.
        bot = fake_bot()
        mention = fake_mention(1, "raconte", fake_channel([]))
        bot.send_answer.return_value = Posted([100], "Il était une fois")
        await ChatBot.answer_mention(bot, [mention])
        bot.safe_reply.assert_awaited_once_with(mention, CUT_ERROR)


NETWORK_ERRORS = (aiohttp.ClientConnectionError("réseau coupé"), TimeoutError("délai dépassé"), OSError("réseau coupé"))


@mock.patch("bot.discord_bot.discord_emojis", lambda text, guild: text)
class SendFailureTest(unittest.IsolatedAsyncioTestCase):
    """Réseau coupé au moment d'écrire sur Discord : noté dans le journal, comme une erreur de Discord."""

    async def test_answer_stops_at_first_failure(self):
        for error in NETWORK_ERRORS:
            with self.subTest(type(error).__name__):
                channel = mock.Mock(send=mock.AsyncMock(side_effect=error))
                message = mock.Mock(channel=channel)
                with self.assertLogs("chatbot.discord", "ERROR"), mock.patch("bot.code_files.split_message",
                                                                            lambda text: ["un", "deux"]):
                    await ChatBot.send_answer(mock.Mock(), message, "réponse")
                channel.send.assert_awaited_once()

    async def test_cut_answer_gives_what_was_sent(self):
        # Le 1er morceau part, pas le 2e : seul « un » a été vu, c'est lui que la mémoire doit garder.
        channel = mock.Mock(send=mock.AsyncMock(side_effect=[mock.Mock(id=20), OSError("réseau coupé")]))
        message = mock.Mock(channel=channel)
        with self.assertLogs("chatbot.discord", "WARNING"), mock.patch("bot.code_files.split_message",
                                                                        lambda text: ["un :sob:", "deux"]):
            posted = await ChatBot.send_answer(mock.Mock(), message, "réponse")
        self.assertEqual(posted.ids, [20])
        self.assertEqual(posted.cut, "un :sob:")

    async def test_complete_answer_not_cut(self):
        channel = mock.Mock(send=mock.AsyncMock(side_effect=[mock.Mock(id=20), mock.Mock(id=21)]))
        with mock.patch("bot.code_files.split_message", lambda text: ["un", "deux"]):
            posted = await ChatBot.send_answer(mock.Mock(), mock.Mock(channel=channel), "réponse")
        self.assertEqual(posted, Posted([20, 21]))
        self.assertIsNone(posted.cut_memory)

    async def test_warning_falls_back_on_channel(self):
        for error in NETWORK_ERRORS:
            with self.subTest(type(error).__name__):
                channel = mock.Mock(send=mock.AsyncMock(), fetch_message=mock.AsyncMock())  # message toujours là
                message = mock.Mock(channel=channel, reply=mock.AsyncMock(side_effect=error))
                await ChatBot.safe_reply(mock.Mock(), message, "Erreur.")
                channel.send.assert_awaited_once_with("Erreur.")

    async def test_no_warning_for_deleted_message(self):
        # Paul supprime son message pendant que Claude est en panne : l'avertissement ne se rapporterait à rien.
        channel = mock.Mock(send=mock.AsyncMock(),
                            fetch_message=mock.AsyncMock(side_effect=discord.NotFound(mock.Mock(status=404), "inconnu")))
        message = mock.Mock(channel=channel, reply=mock.AsyncMock(
            side_effect=discord.HTTPException(mock.Mock(status=400), "Unknown message")))
        await ChatBot.safe_reply(mock.Mock(), message, "Erreur.")
        channel.send.assert_not_awaited()

    async def test_warning_sent_when_existence_unknown(self):
        for error in NETWORK_ERRORS:
            with self.subTest(type(error).__name__):
                channel = mock.Mock(send=mock.AsyncMock(), fetch_message=mock.AsyncMock(side_effect=error))
                message = mock.Mock(channel=channel, reply=mock.AsyncMock(side_effect=error))
                await ChatBot.safe_reply(mock.Mock(), message, "Erreur.")
                channel.send.assert_awaited_once_with("Erreur.")

    async def test_warning_impossible_is_logged(self):
        for error in NETWORK_ERRORS:
            with self.subTest(type(error).__name__):
                channel = mock.Mock(send=mock.AsyncMock(side_effect=error), fetch_message=mock.AsyncMock())
                message = mock.Mock(channel=channel, reply=mock.AsyncMock(side_effect=error))
                with self.assertLogs("chatbot.discord", "ERROR"):
                    await ChatBot.safe_reply(mock.Mock(), message, "Erreur.")

    async def test_cited_message_unreadable_is_ignored(self):
        # Paul répond à un message que Discord n'a pas fourni avec le sien : Rika répond sans le message cité.
        for error in NETWORK_ERRORS:
            with self.subTest(type(error).__name__):
                message = mock.Mock(channel=mock.Mock(fetch_message=mock.AsyncMock(side_effect=error)))
                message.reference.type = discord.MessageReferenceType.reply
                message.reference.message_id = 1
                message.reference.resolved = None
                self.assertIsNone(await ChatBot.fetch_cited(mock.Mock(), message))

    @mock.patch("bot.discord_bot.typing", lambda channel: contextlib.nullcontext())
    @mock.patch("bot.discord_bot.emoji_names", lambda guild: [])
    async def test_other_mention_answered_when_warning_fails(self):
        # Le scénario signalé : la première mention est illisible, et le réseau coupe en prévenant son auteur.
        bot = fake_bot()
        bot.safe_reply = ChatBot.safe_reply.__get__(bot)
        channel = fake_channel([])
        channel.send = mock.AsyncMock(side_effect=aiohttp.ClientConnectionError("réseau coupé"))
        channel.fetch_message = mock.AsyncMock(side_effect=aiohttp.ClientConnectionError("réseau coupé"))
        first, second = fake_mention(1, "salut", channel), fake_mention(2, "coucou", channel)
        first.reply = mock.AsyncMock(side_effect=aiohttp.ClientConnectionError("réseau coupé"))
        bot.mention_part = mock.AsyncMock(side_effect=[RuntimeError("illisible"), ("coucou", [])])
        with self.assertLogs("chatbot.discord", "ERROR"):
            await ChatBot.answer_mention(bot, [first, second])
        bot.send_answer.assert_awaited_once()
        self.assertEqual(bot.send_answer.await_args.args[0], second)


if __name__ == "__main__":
    unittest.main()
