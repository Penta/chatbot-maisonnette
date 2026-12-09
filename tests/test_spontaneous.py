"""Tests des messages spontanés (fin d'un anime ou d'une partie de jeu, salon calme). Lancer depuis la racine du
projet : python -m unittest"""

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import discord
from discord.utils import time_snowflake

from bot.discord_bot import ChatBot
from bot.history import UNSENT_MARKER
from bot.presence import Kind, Status
from bot.presence_sources import Track
from bot.spontaneous import SpontaneousLog, finished_activity, is_silence, occasion_note

UTC = timezone.utc
NOW = datetime(2026, 11, 7, 15, 0, tzinfo=UTC)
CHANNEL_ID = 10
ANIME_EP4 = Status(Kind.ANIME, title="Frieren", episode=4)
MUSIC = Status(Kind.MUSIC, track=Track(title="Idol", artist="YOASOBI", duration=200))


def message_id(when: datetime) -> int:
    """Identifiant d'un message Discord écrit à cette date."""
    return time_snowflake(when)


class FinishedActivityTest(unittest.TestCase):
    def test_end_of_anime_or_game(self):
        self.assertTrue(finished_activity(ANIME_EP4, MUSIC))
        self.assertTrue(finished_activity(ANIME_EP4, Status(Kind.ANIME, title="Dandadan", episode=1)))
        self.assertTrue(finished_activity(Status(Kind.GAME, title="Hades"), Status(Kind.ONLINE)))

    def test_not_an_end(self):
        # Épisode suivant du même anime : la séance continue.
        self.assertFalse(finished_activity(ANIME_EP4, Status(Kind.ANIME, title="Frieren", episode=5)))
        # Part se coucher ou s'absenter : il ne lance pas la conversation.
        for after in (Status(Kind.NIGHT), Status(Kind.DND), Status(Kind.IDLE, title="courses")):
            self.assertFalse(finished_activity(ANIME_EP4, after))
        # Musique, pensée, en ligne : rien de fini à raconter.
        self.assertFalse(finished_activity(MUSIC, Status(Kind.ONLINE)))
        self.assertFalse(finished_activity(Status(Kind.THOUGHT, title="…"), Status(Kind.ONLINE)))


class SilenceTest(unittest.TestCase):
    def test_silence(self):
        for text in ("RIEN", "RIEN.", " rien\n", "**Rien**", ""):
            self.assertTrue(is_silence(text), text)

    def test_silence_with_an_explanation(self):
        # Claude explique son silence : le mot RIEN suffit, rien n'est envoyé dans le salon.
        for text in ("RIEN, je n'ai pas d'idée.", "RIEN.\nJe préfère attendre que quelqu'un parle.",
                     "RIEN — rien ne me vient.", "(Pas d'idée qui sonne naturelle.)\nRIEN"):
            self.assertTrue(is_silence(text), text)

    def test_real_message(self):
        for text in ("Rien à dire de plus, cet épisode était parfait.", "RIEN ne vaut un bon épisode de Frieren.",
                     "Je n'ai rien compris à la fin, mais RIEN ne m'a préparée à ça."):
            self.assertFalse(is_silence(text), text)

    def test_occasion_note_names_what_was_finished(self):
        note = occasion_note(ANIME_EP4, datetime(2026, 11, 7, 16, 42, tzinfo=ZoneInfo("Europe/Paris")))
        self.assertIn("16:42", note)
        self.assertIn("l'épisode 4 de l'anime « Frieren »", note)
        self.assertIn("RIEN", note)


class SpontaneousLogTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "spontaneous_messages.json"

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_when_the_channel_is_calm(self):
        log = SpontaneousLog(self.path, per_day=1)
        self.assertFalse(log.allowed(NOW, message_id(NOW - timedelta(hours=2))))
        self.assertTrue(log.allowed(NOW, message_id(NOW - timedelta(hours=3))))
        self.assertTrue(log.allowed(NOW, None))  # salon vide

    def test_calm_shortened_by_presence_speed(self):
        log = SpontaneousLog(self.path, per_day=1, speed=10)
        self.assertTrue(log.allowed(NOW, message_id(NOW - timedelta(minutes=18))))
        self.assertFalse(log.allowed(NOW, message_id(NOW - timedelta(minutes=17))))

    def test_limit_per_day(self):
        log = SpontaneousLog(self.path, per_day=2)
        old = message_id(NOW - timedelta(hours=10))
        log.record(1, NOW - timedelta(hours=20))
        log.record(2, NOW - timedelta(hours=12))
        self.assertFalse(log.allowed(NOW, old))
        # 24 h après le premier, il compte de nouveau.
        self.assertTrue(log.allowed(NOW + timedelta(hours=4, minutes=1), old))

    def test_not_twice_without_an_answer(self):
        # Aucun membre n'a écrit depuis son dernier message spontané, 6 h plus tard : il ne reparle pas seul.
        log = SpontaneousLog(self.path, per_day=5)
        log.record(message_id(NOW - timedelta(hours=6)), NOW - timedelta(hours=6))
        self.assertFalse(log.allowed(NOW, message_id(NOW - timedelta(hours=8))))
        self.assertFalse(log.allowed(NOW, None))  # plus aucun message de membre parmi les derniers du salon
        # Un membre a écrit depuis (il y a 4 h) : le salon est de nouveau calme, il peut reparler.
        self.assertTrue(log.allowed(NOW, message_id(NOW - timedelta(hours=4))))

    def test_kept_after_a_restart(self):
        SpontaneousLog(self.path, per_day=1).record(message_id(NOW - timedelta(hours=6)), NOW - timedelta(hours=6))
        log = SpontaneousLog(self.path, per_day=5)
        # Pas deux fois de suite, même après un redémarrage.
        self.assertFalse(log.allowed(NOW, message_id(NOW - timedelta(hours=8))))
        self.assertFalse(SpontaneousLog(self.path, per_day=1).allowed(NOW, None))  # limite du jour atteinte

    def test_unreadable_file_ignored(self):
        self.path.write_text("pas du json", encoding="utf-8")
        with self.assertLogs("chatbot.spontaneous", "WARNING"):
            log = SpontaneousLog(self.path, per_day=1)
        self.assertTrue(log.allowed(NOW, None))


class OccasionNoteTest(unittest.TestCase):
    """Séries regardées dans l'ordre : le dernier épisode est la fin de la série, un vrai sujet à raconter."""

    def note(self, episode: int, episodes: int, airing: bool = False) -> str:
        status = Status(Kind.ANIME, title="Frieren", episode=episode, episodes=episodes, airing=airing)
        return occasion_note(status, datetime(2026, 12, 9, 21, 0))

    def test_series_finished(self):
        self.assertIn("tu viens de terminer l'anime « Frieren » : tu as vu son dernier épisode", self.note(28, 28))

    def test_season_finished_with_a_sequel(self):
        # Une saison suivante existe : ce n'est pas la fin de l'histoire.
        status = Status(Kind.ANIME, title="Shingeki no Kyojin", episode=25, episodes=25, sequel=True)
        note = occasion_note(status, datetime(2026, 12, 9, 21, 0))
        self.assertIn("tu viens de finir cette saison de l'anime « Shingeki no Kyojin » : ce n'est pas la fin", note)
        self.assertNotIn("bientôt", note)  # la suite n'est peut-être pas encore sortie
        self.assertNotIn("terminer l'anime", note)

    def test_movie_between_seasons_finished(self):
        status = Status(Kind.ANIME, title="Kimetsu no Yaiba: Mugen Ressha-hen", follows=True, sequel=True)
        note = occasion_note(status, datetime(2026, 12, 9, 21, 0))
        self.assertIn("tu viens de finir le film « Kimetsu no Yaiba: Mugen Ressha-hen » : ce n'est pas la fin, "
                      "l'histoire a une suite", note)

    def test_caught_up_with_an_airing_series(self):
        self.assertIn("le dernier sorti : tu es à jour et tu attends la suite", self.note(6, 6, airing=True))

    def test_series_goes_on(self):
        self.assertIn("tu viens de finir de regarder l'épisode 4 de l'anime « Frieren »", self.note(4, 28))


@mock.patch("bot.discord_bot.emoji_names", lambda guild: [])
@mock.patch("bot.discord_bot.discord.utils.utcnow", lambda: NOW)
@mock.patch("bot.discord_bot.random.random", lambda: 0.0)
class SpeakUpTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.after = MUSIC
        self.bot = bot = mock.Mock()
        bot.settings.timezone = ZoneInfo("Europe/Paris")
        bot.settings.channel_id = CHANNEL_ID
        bot.spontaneous = SpontaneousLog(Path(self._tmp.name) / "spontaneous_messages.json", per_day=1)
        bot.presence.status = self.after
        bot._pending, bot._preparing, bot._waiters = {}, {}, {}
        bot._last_main_message = None
        bot.history.lock.return_value = asyncio.Lock()
        bot.history.get.return_value = []
        bot.history.add_exchange = mock.AsyncMock()
        bot.history.set_reply_ids = mock.AsyncMock()
        bot.presence_note.return_value = "[ton statut Discord : tu écoutes « Idol » de YOASOBI]"
        bot.memory.notes_for.return_value = "[fiches]"
        bot.claude.ask = mock.AsyncMock(return_value=mock.Mock(text="L'épisode 4 de Frieren, quelle claque.",
                                                                web_used=False))
        self.channel = mock.Mock(id=CHANNEL_ID, guild=None)
        self.channel.send = mock.AsyncMock(return_value=mock.Mock(id=message_id(NOW)))
        bot.get_channel.return_value = self.channel
        self.channel_messages((message_id(NOW - timedelta(hours=5)), False))  # un membre a écrit il y a 5 h

    def tearDown(self):
        self._tmp.cleanup()

    def channel_messages(self, *messages: tuple, author: int | None = None) -> None:
        """Derniers messages du salon, du plus récent au plus ancien : (identifiant, écrit par un bot), ou (identifiant,
        écrit par un bot, type de message Discord) pour un message automatique. Chacun a son auteur, sauf author : le
        même pour tous."""
        found = [mock.Mock(id=i, author=mock.Mock(id=author or 1000 + n, bot=is_bot), type=kind[0] if kind else
                           discord.MessageType.default) for n, (i, is_bot, *kind) in enumerate(messages)]

        async def history(limit):
            for message in found[:limit]:
                yield message
        self.channel.history = history

    async def speak_up(self, before=ANIME_EP4):
        await ChatBot.speak_up(self.bot, before, self.after)

    async def test_speaks_after_the_last_episode(self):
        await self.speak_up()
        self.channel.send.assert_awaited_once_with("L'épisode 4 de Frieren, quelle claque.")
        parts = [text for text, _ in self.bot.claude.ask.await_args.args[1]]
        self.assertIn("l'épisode 4 de l'anime « Frieren »", parts[-1])
        self.bot.history.add_exchange.assert_awaited_once()
        self.bot.memory.notes_for.assert_called_once_with([1000], spontaneous=True)  # fiche du membre qui a écrit il y a 5 h
        self.assertEqual(self.bot.claude.ask.await_args.kwargs["member_notes"], "[fiches]")
        # Personne ne lui a répondu : à la fin de l'anime suivant, il se tait.
        self.channel_messages((message_id(NOW), True), (message_id(NOW - timedelta(hours=5)), False))
        self.bot.spontaneous.per_day = 5
        await self.speak_up()
        self.assertEqual(self.channel.send.await_count, 1)

    async def test_cut_message_remembered_as_seen(self):
        self.channel.send = mock.AsyncMock(side_effect=[mock.Mock(id=message_id(NOW)), OSError("réseau coupé")])
        with self.assertLogs("chatbot.discord", "ERROR"), mock.patch("bot.code_files.split_message",
                                                                    lambda text: ["L'épisode 4", "quelle claque"]):
            await self.speak_up()
        self.assertEqual(self.bot.history.add_exchange.await_args.args[2], f"L'épisode 4 {UNSENT_MARKER}")
        self.assertEqual(self.bot.history.add_exchange.await_args.kwargs["reply_ids"], [message_id(NOW)])

    async def test_messages_of_bots_are_not_an_answer(self):
        # À 14 h, Rika parle seule de son anime. À 15 h, elle redémarre et poste « En ligne » ; un autre bot écrit
        # à 16 h. À 19 h, personne ne lui a répondu : elle ne reparle pas seule.
        own = message_id(NOW - timedelta(hours=5))
        self.bot.spontaneous.per_day = 5
        self.bot.spontaneous.record(own, NOW - timedelta(hours=5))
        self.channel_messages(
            (message_id(NOW - timedelta(hours=3)), True),  # autre bot
            (message_id(NOW - timedelta(hours=4)), True),  # « En ligne »
            (own, True),
            (message_id(NOW - timedelta(hours=8)), False),  # dernier message d'un membre
        )
        await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()

    async def test_discord_notices_are_not_an_answer(self):
        # Rika parle seule il y a 5 h, puis un membre épingle un message et un autre rejoint le serveur : Discord
        # l'annonce dans le salon, mais personne ne lui a répondu. Elle ne reparle pas seule.
        own = message_id(NOW - timedelta(hours=5))
        self.bot.spontaneous.per_day = 5
        self.bot.spontaneous.record(own, NOW - timedelta(hours=5))
        self.channel_messages(
            (message_id(NOW - timedelta(hours=3)), False, discord.MessageType.new_member),
            (message_id(NOW - timedelta(hours=4)), False, discord.MessageType.pins_add),
            (own, True),
            (message_id(NOW - timedelta(hours=8)), False),
        )
        await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()

    async def test_replies_count(self):
        # Une réponse (« Répondre » de Discord) est bien un message de membre.
        own = message_id(NOW - timedelta(hours=5))
        self.bot.spontaneous.per_day = 5
        self.bot.spontaneous.record(own, NOW - timedelta(hours=5))
        self.channel_messages((message_id(NOW - timedelta(hours=4)), False, discord.MessageType.reply), (own, True))
        await self.speak_up()
        self.channel.send.assert_awaited_once()

    async def test_messages_of_bots_do_not_break_the_calm(self):
        # Un membre a écrit il y a 5 h ; un autre bot écrit depuis toutes les heures : le salon reste calme.
        self.channel_messages(
            (message_id(NOW - timedelta(minutes=10)), True),
            (message_id(NOW - timedelta(hours=1)), True),
            (message_id(NOW - timedelta(hours=5)), False),
        )
        await self.speak_up()
        self.channel.send.assert_awaited_once()

    async def test_notes_of_recent_members_once_each(self):
        self.channel_messages((message_id(NOW - timedelta(hours=4)), False), (message_id(NOW - timedelta(hours=5)), True),
                              (message_id(NOW - timedelta(hours=6)), False), author=7)
        await self.speak_up()
        self.bot.memory.notes_for.assert_called_once_with([7], spontaneous=True)  # sans les bots, et une seule fois chacun

    async def test_quiet_when_discord_does_not_answer(self):
        async def history(limit):
            raise OSError("réseau coupé")
            yield
        self.channel.history = history
        with self.assertLogs("chatbot.discord", "WARNING"):
            await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()

    async def test_silence_not_sent(self):
        self.bot.claude.ask.return_value = mock.Mock(text="RIEN", web_used=False)
        await self.speak_up()
        self.channel.send.assert_not_awaited()
        self.bot.history.add_exchange.assert_not_awaited()
        self.assertEqual(self.bot.spontaneous.sent, [])  # ne compte pas dans la limite du jour

    async def test_quiet_when_the_channel_is_busy(self):
        self.channel_messages((message_id(NOW - timedelta(minutes=30)), False))
        await self.speak_up()
        self.bot._pending[CHANNEL_ID] = [mock.Mock()]
        self.channel_messages((message_id(NOW - timedelta(hours=5)), False))
        await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()

    async def test_quiet_when_nothing_was_finished(self):
        # Épisode 3 fini, l'épisode 4 commence : la séance continue.
        self.after = self.bot.presence.status = ANIME_EP4
        await self.speak_up(before=Status(Kind.ANIME, title="Frieren", episode=3))
        # Fin d'une playlist de musique.
        self.after = self.bot.presence.status = Status(Kind.ONLINE)
        await self.speak_up(before=MUSIC)
        self.bot.claude.ask.assert_not_awaited()

    async def test_not_sent_when_a_member_writes_meanwhile(self):
        # Un membre écrit pendant que Claude prépare le message spontané : il n'est pas envoyé, Rika répond au membre.
        for waiting in ("_pending", "_preparing"):
            with self.subTest(waiting=waiting):
                async def ask(*args, **kwargs):
                    getattr(self.bot, waiting)[CHANNEL_ID] = {1}
                    return mock.Mock(text="L'épisode 4 de Frieren, quelle claque.", web_used=False)
                self.bot.claude.ask.side_effect = ask
                await self.speak_up()
                self.channel.send.assert_not_awaited()
                self.bot.history.add_exchange.assert_not_awaited()
                self.assertEqual(self.bot.spontaneous.sent, [])
                getattr(self.bot, waiting).clear()

    async def test_not_sent_when_a_member_is_being_registered(self):
        # Avec la mémoire, un membre qui écrit est d'abord enregistré (son nom, le message qu'il cite…), puis seulement
        # mis en attente de réponse. Claude finit le message spontané pendant cet enregistrement : il n'est pas envoyé.
        bot = self.bot
        bot.user = mock.Mock()
        bot.home_guild_id.return_value = 5
        bot.handle_main_channel = mock.AsyncMock()
        registering, registered = asyncio.Event(), asyncio.Event()

        async def register(message):
            registering.set()
            await registered.wait()
        bot.register_members = register
        message = mock.Mock(webhook_id=None, author=mock.Mock(bot=False), type=discord.MessageType.default,
                            channel=self.channel, mentions=[], created_at=NOW, guild=mock.Mock(id=5))
        arrival = None

        async def ask(*args, **kwargs):
            nonlocal arrival
            arrival = asyncio.create_task(ChatBot.on_message(bot, message))
            await registering.wait()
            return mock.Mock(text="L'épisode 4 de Frieren, quelle claque.", web_used=False)
        bot.claude.ask.side_effect = ask
        await self.speak_up()
        self.channel.send.assert_not_awaited()
        registered.set()
        await arrival
        bot.handle_main_channel.assert_awaited_once_with(message)

    async def test_quiet_after_a_skip(self):
        # Un administrateur passe le statut avec /skip en plein anime : Rika ne l'a pas fini, elle n'en parle pas.
        self.bot.speak_up = lambda before, after: ChatBot.speak_up(self.bot, before, after)
        await ChatBot.on_status_change(self.bot, ANIME_EP4, self.after, True)
        self.bot.claude.ask.assert_not_awaited()
        await ChatBot.on_status_change(self.bot, ANIME_EP4, self.after, False)  # fin normale de l'anime
        self.bot.claude.ask.assert_awaited_once()

    async def test_not_every_time(self):
        with mock.patch("bot.discord_bot.random.random", lambda: 0.5):
            await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()

    async def test_disabled(self):
        self.bot.spontaneous = None
        await self.speak_up()
        self.bot.claude.ask.assert_not_awaited()
