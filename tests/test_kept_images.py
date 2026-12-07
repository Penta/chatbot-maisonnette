"""Tests des dernières images du salon, que Claude revoit aux messages suivants.
Lancer depuis la racine du projet : python -m unittest"""

import asyncio
import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bot.attachments import HeldFiles
from bot.discord_bot import ChatBot, PendingMessage, Posted
from bot.history import (CACHE_LIFETIME, IMAGE_MARKER, KEPT_IMAGES, KEPT_IMAGES_LIFETIME, KEPT_IMAGES_MAX_BYTES,
                         WEB_MARKER, ConversationHistory, KeptImages, images_marker)
from bot.media import PDF_MEDIA_TYPE, ImageData, user_content

CHANNEL = 10
DATE = "07/12/2026 18:00"


def picture(data: bytes = b"png") -> ImageData:
    return ImageData("image/png", data)


def line(message_id: int, content: str = "regarde", images: int = 0, **extra) -> dict:
    marker = {"attachments": [images_marker(images)]} if images else {}
    return {"id": message_id, "date": DATE, "author": "Bob", "content": content, **marker, **extra}


class KeptImagesTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "history.json"
        self.history = self.load()
        self.now = 1000.0
        self.history.clock = lambda: self.now
        self.history.get(CHANNEL)

    def load(self, max_length: int = 100) -> ConversationHistory:
        return ConversationHistory(self.path, max_length)

    async def image(self, message_id: int, *pictures: ImageData, note: str = "",
                    sources: dict[int, frozenset[str]] | None = None, **extra) -> None:
        self.now += 10
        pictures = list(pictures) or [picture(f"image {message_id}".encode())]
        await self.history.add_exchange(CHANNEL, [line(message_id, images=len(pictures), **extra)], "Joli !",
                                        images={message_id: KeptImages(pictures, note, sources or {})})

    def shown(self, history: ConversationHistory | None = None) -> list[int]:
        """Nombre d'images montrées à Claude dans chaque message de l'utilisateur."""
        return [0 if isinstance(m["content"], str) else sum(block["type"] == "image" for block in m["content"])
                for m in (history or self.history).get(CHANNEL) if m["role"] == "user"]

    async def test_image_still_seen_without_its_marker(self):
        await self.image(1)
        await self.history.add_exchange(CHANNEL, [line(2, "et à gauche ?")], "Un chat.")
        self.assertEqual(self.shown(), [1, 0])
        self.assertNotIn(IMAGE_MARKER, str(self.history.get(CHANNEL)))

    async def test_all_kept_while_the_cache_lives(self):
        # En chasser une à chaque nouvelle image ferait réécrire en cache, au prix fort, toutes celles qui restent.
        for message_id in range(1, KEPT_IMAGES + 1):
            before = self.history.get(CHANNEL)
            await self.image(message_id)
            self.assertEqual(self.history.get(CHANNEL)[:len(before)], before)
        self.assertEqual(self.shown(), [1] * KEPT_IMAGES)

    async def test_too_many_leave_together(self):
        for message_id in range(1, KEPT_IMAGES + 2):
            await self.image(message_id)
        self.assertEqual(self.shown(), [0] * KEPT_IMAGES + [1])
        self.assertIn(IMAGE_MARKER, self.history.get(CHANNEL)[0]["content"])

    async def test_only_the_last_ones_after_a_pause(self):
        # Le cache est vidé : les anciennes images seraient repayées. Celles du dernier échange, même envoyées en
        # plusieurs messages groupés, restent : Bob peut encore en parler après quelques minutes de silence.
        await self.image(1)
        self.now += 10
        await self.history.add_exchange(CHANNEL, [line(2, images=1), line(3, images=1)], "Jolies !",
                                        images={2: KeptImages([picture()], ""), 3: KeptImages([picture()], "")})
        await self.history.add_exchange(CHANNEL, [line(4)], "Oui")
        self.assertEqual(self.shown(), [1, 2, 0])
        self.now += CACHE_LIFETIME + 1
        self.assertEqual(self.shown(), [0, 2, 0])

    async def test_only_the_last_ones_after_a_cut(self):
        # Mémoire coupée en pleine discussion (au-delà de 3 × 4 messages) : le cache est réécrit là aussi.
        self.history.max_length, self.history.limit = 4, 12
        for message_id in range(1, 7):
            await self.image(message_id)
        self.assertEqual(self.shown(), [1] * 6)
        await self.image(7)
        self.assertEqual(self.shown(), [0, 1])

    async def test_large_group_keeps_its_last_messages(self):
        count = KEPT_IMAGES + 5
        await self.history.add_exchange(CHANNEL, [line(i, images=1) for i in range(1, count + 1)], "Oh là !",
                                        images={i: KeptImages([picture()], "") for i in range(1, count + 1)})
        self.assertEqual(self.shown(), [KEPT_IMAGES])
        self.assertEqual(min(self.history._images[str(CHANNEL)]), 6)

    async def test_weight_limited_but_last_always_kept(self):
        await self.image(1)
        await self.image(2, picture(bytes(KEPT_IMAGES_MAX_BYTES + 1)))
        self.assertEqual(self.shown(), [0, 1])

    async def test_old_image_dropped_after_a_pause_only(self):
        await self.image(1)
        for _ in range(int(KEPT_IMAGES_LIFETIME / 200) + 2):  # discussion sans pause : la retirer viderait le cache
            self.now += 200
            self.assertEqual(self.shown(), [1])
        self.now += CACHE_LIFETIME + 1
        self.assertEqual(self.shown(), [0])

    async def test_recent_image_survives_a_pause(self):
        # Rika était en « Ne pas déranger », ou Bob est allé manger : il peut encore en parler.
        await self.image(1)
        self.now += 30 * 60
        self.assertEqual(self.shown(), [1])

    async def test_forgotten_with_its_message(self):
        await self.image(1)
        await self.image(2)
        await self.history.delete(CHANNEL, {1})
        self.assertEqual(self.shown(), [0, 1])
        await self.history.reset(CHANNEL)
        await self.history.add_exchange(CHANNEL, [line(3)], "Oui")
        self.assertEqual(self.shown(), [0])
        self.assertFalse(any(self.history._images.values()))

    async def test_forgotten_when_removed_from_its_message(self):
        # Bob enlève sa photo sans supprimer le message : Rika ne doit plus la voir. Corriger une faute ne change rien.
        await self.image(1, sources={1: frozenset({"50", "51"})})
        self.assertTrue(await self.history.edit(CHANNEL, 1, "regarde !", {"50", "51"}))
        self.assertEqual(self.shown(), [1])
        self.assertTrue(await self.history.edit(CHANNEL, 1, "regarde !", {"50"}))
        self.assertEqual(self.shown(), [0])
        self.assertIn(IMAGE_MARKER, self.history.get(CHANNEL)[0]["content"])

    async def test_cited_image_forgotten_when_removed(self):
        # Bob répond à la photo d'Alice, puis Alice l'enlève : elle était gardée avec le message de Bob.
        await self.image(2, sources={1: frozenset({"50"})})
        self.assertTrue(await self.history.edit(CHANNEL, 2, "trop beau !", set()))  # Bob corrige son propre message
        self.assertEqual(self.shown(), [1])
        self.assertTrue(await self.history.edit(CHANNEL, 1, "", set()))
        self.assertEqual(self.shown(), [0])

    async def test_failed_answer_does_not_drive_out_the_last_images(self):
        # Réponse refusée par Discord : son échange est oublié, image comprise. Les images d'avant redeviennent les
        # dernières, et survivent à une pause.
        await self.image(1)
        self.now += 10
        reply = await self.history.add_exchange(CHANNEL, [line(2, images=1)], "Jamais lu",
                                                images={2: KeptImages([picture()], "")})
        await self.history.forget_exchange(CHANNEL, reply)
        self.now += CACHE_LIFETIME + 1
        self.assertEqual(self.shown(), [1])

    async def test_cited_image_forgotten_with_the_cited_message(self):
        # Bob répond à la photo d'Alice : c'est la photo d'Alice qui est gardée avec le message de Bob.
        await self.image(2, reply_to=1, reply="en réponse à Alice")
        await self.history.delete(CHANNEL, {1})
        self.assertEqual(self.shown(), [0])

    async def test_forgotten_when_cut_from_memory(self):
        self.history = self.load(max_length=2)
        await self.image(1)
        await self.history.add_exchange(CHANNEL, [line(2)], "Oui")
        self.assertEqual(self.shown(), [0])
        self.assertFalse(any(self.history._images.values()))

    async def test_never_on_disk(self):
        await self.image(1)
        restarted = self.load()
        self.assertEqual(self.shown(restarted), [0])
        self.assertIn(IMAGE_MARKER, restarted.get(CHANNEL)[0]["content"])

    async def test_gif_explanation_and_other_markers_kept(self):
        note = "\n[GIF « Non » envoyé avec le sélecteur de Discord : …]"
        await self.history.add_exchange(
            CHANNEL, [line(1, attachments=["[GIF « Non » : plus conservé]", "[vidéo « a.mp4 »]"])], "Haha", web_used=True,
            images={1: KeptImages([picture()], note)})
        self.assertEqual(self.history.get(CHANNEL)[0]["content"][-1]["text"],
                         f"{DATE}, Bob a écrit : regarde{note} [vidéo « a.mp4 »] {WEB_MARKER}")


@mock.patch("bot.discord_bot.typing", lambda channel: contextlib.nullcontext())
@mock.patch("bot.discord_bot.emoji_names", lambda guild: [])
class MainChannelTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.bot = bot = mock.Mock(_pending={}, _preparing={}, _deleted=set(), _edited={})
        bot.still_there = lambda images: ChatBot.still_there(bot, images)
        bot.history = ConversationHistory(Path(folder.name) / "history.json", 20)
        bot.held_files = HeldFiles()
        bot.presence_note.return_value = "[ton statut Discord : en ligne]"
        bot.member_notes = mock.AsyncMock(return_value="")
        bot.send_answer = mock.AsyncMock(return_value=Posted([100]))
        bot.claude.ask = mock.AsyncMock(return_value=SimpleNamespace(text="Joli !", web_used=False))

    async def send(self, *messages: PendingMessage) -> tuple[list[dict], list]:
        """Rika répond à ces messages ; renvoie l'historique et les nouveaux messages envoyés à Claude."""
        self.bot._pending[CHANNEL] = list(messages)
        await asyncio.wait_for(ChatBot.answer_main_channel(self.bot, mock.Mock(id=CHANNEL)), 5)
        return self.bot.claude.ask.await_args.args

    @staticmethod
    def pending(message_id: int, content: str, images: list[ImageData] = (), **extra) -> PendingMessage:
        return PendingMessage(mock.Mock(id=message_id), line(message_id, content, len(images)), "", list(images), **extra)

    async def test_next_message_repeats_the_image_as_first_sent(self):
        # Bloc pour bloc : l'image, déjà en cache, est relue à petit prix au lieu d'être payée de nouveau.
        _, parts = await self.send(self.pending(1, "salut"), self.pending(2, "regarde", [picture()]))
        first = user_content(parts)
        history, _ = await self.send(self.pending(3, "et à gauche ?"))
        self.assertEqual(history[0], {"role": "user", "content": first})

    async def test_image_removed_before_the_answer_not_kept(self):
        # Photo ou lien enlevé pendant que le message se prépare ou attend (il peut aussi venir du message cité, ici 9) :
        # Rika l'a déjà reçu, mais ne le revoit pas ensuite.
        link = "https://klipy.com/gifs/non"
        for source, files, text, kept in ((1, {50}, "regarde !", True), (1, set(), "regarde !", False),
                                          (9, {50}, "", True), (9, set(), "", False),
                                          (1, set(), f"tiens {link}", True), (1, set(), "tiens", False)):
            with self.subTest(source=source, files=files, text=text):
                await self.bot.history.reset(CHANNEL)
                media = link if text.startswith("tiens") else "50"
                pending = self.pending(1, "regarde", [picture()], sources={source: frozenset({media})})
                self.bot.message_body.return_value = text
                edited = mock.Mock(id=source, message_snapshots=[], content=text,
                                   attachments=[SimpleNamespace(id=i) for i in files])
                await ChatBot.on_raw_message_edit(self.bot, mock.Mock(channel_id=CHANNEL, message=edited))
                await self.send(pending)
                history, _ = await self.send(self.pending(2, "alors ?"))
                self.assertEqual(not isinstance(history[0]["content"], str), kept)

    async def test_cited_message_deleted_before_the_answer(self):
        # Bob répond à la photo d'Alice (message 9), qui la supprime pendant que Rika écrit.
        pending = self.pending(1, "regarde", [picture()], sources={9: frozenset({"50"})})
        self.bot._deleted.add(9)
        await self.send(pending)
        history, _ = await self.send(self.pending(2, "alors ?"))
        self.assertIsInstance(history[0]["content"], str)

    async def test_source_of_a_cited_image(self):
        # L'image vient du message d'Alice : c'est lui qui compte si elle la retire, pas celui de Bob.
        bot = mock.Mock()
        bot.read_forward = mock.AsyncMock(return_value=(None, [], []))
        bot.read_gif = mock.AsyncMock(return_value=None)
        bot.read_reply = mock.AsyncMock(return_value=("en réponse à Alice", [picture()], []))
        cited = mock.Mock(id=9, attachments=[SimpleNamespace(id=50)], embeds=[])
        message = mock.Mock(id=1, attachments=[SimpleNamespace(id=60, size=10, filename="a.png",
                                                               content_type="image/png")], stickers=[])
        message.author.display_name = message.author.name = "Bob"
        message.reference.resolved = cited
        for own, sources in (([], {9: {"50"}}), ([picture()], {1: {"60"}})):
            bot.read_attachments = mock.AsyncMock(return_value=(own, [], []))
            self.assertEqual((await ChatBot.read_main_message(bot, message, "trop beau")).sources, sources)

    async def test_pdf_not_kept(self):
        pdf = ImageData(PDF_MEDIA_TYPE, b"pdf", name="doc.pdf", pages=10)
        await self.send(self.pending(1, "lis ça", [pdf]))
        history, _ = await self.send(self.pending(2, "merci"))
        self.assertIsInstance(history[0]["content"], str)


if __name__ == "__main__":
    unittest.main()
