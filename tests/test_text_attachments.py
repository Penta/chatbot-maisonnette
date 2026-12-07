"""Tests des fichiers texte joints : plusieurs par message, 100 Ko au total.
Lancer depuis la racine du projet : python -m unittest"""

import unittest
from types import SimpleNamespace
from unittest import mock

from bot.attachments import AttachmentReader
from bot.discord_bot import ChatBot
from bot.text_files import TextFileError


def text_file(name: str, content: str, size: int | None = None) -> SimpleNamespace:
    data = content.encode("utf-8")
    return SimpleNamespace(id=1, filename=name, content_type="text/plain", size=len(data) if size is None else size,
                           read=mock.AsyncMock(return_value=data))


class SeveralTextFilesTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.reader = AttachmentReader(SimpleNamespace(max_image_size=10_000_000, pdf_max_pages=10))

    async def test_whole_site_read(self):
        # Penta renvoie index.html, style.css et script.js d'un coup : les trois sont lus, dans l'ordre.
        files = [text_file("index.html", "<p>page</p>"), text_file("style.css", "p{}"), text_file("script.js", "go()")]
        images, texts, _ = await self.reader.read(files)
        self.assertEqual(images, [])
        self.assertEqual(texts, [("index.html", "<p>page</p>"), ("style.css", "p{}"), ("script.js", "go()")])

    async def test_total_over_the_limit_refused_before_download(self):
        # Deux fichiers de 60 Ko : chacun passe seul, mais pas ensemble. Rien n'est téléchargé.
        files = [text_file("a.txt", "a", size=60_000), text_file("b.txt", "b", size=60_000)]
        with self.assertRaises(TextFileError) as caught:
            await self.reader.read(files)
        self.assertIn("100 Ko au total", caught.exception.user_message)
        for file in files:
            file.read.assert_not_awaited()

    async def test_single_file_over_the_limit(self):
        with self.assertRaises(TextFileError) as caught:
            await self.reader.read([text_file("gros.txt", "x", size=100_001)])
        self.assertEqual(caught.exception.user_message, "Ce fichier texte est trop long (maximum 100 Ko).")

    async def test_no_attachment(self):
        self.assertEqual(await self.reader.read([]), ([], [], []))


class MainChannelTest(unittest.IsolatedAsyncioTestCase):
    async def test_each_file_given_to_claude_and_named_in_memory(self):
        bot = mock.Mock()
        bot.read_forward = mock.AsyncMock(return_value=(None, [], []))
        bot.read_attachments = mock.AsyncMock(return_value=([], [("index.html", "<p>page</p>"), ("style.css", "p{}")], []))
        bot.read_gif = mock.AsyncMock(return_value=None)
        bot.read_reply = mock.AsyncMock(return_value=(None, [], []))
        bot.timestamp.return_value = "10/11/2026 18:00"
        bot.message_body.return_value = "corrige le menu"
        message = mock.Mock(attachments=[text_file("index.html", "<p>page</p>"), text_file("style.css", "p{}")],
                            stickers=[])
        message.author.display_name = message.author.name = "Penta"
        pending = await ChatBot.read_main_message(bot, message, "corrige le menu")
        self.assertIn("<p>page</p>", pending.extra)
        self.assertIn("p{}", pending.extra)
        self.assertEqual(len(pending.line["attachments"]), 2)
        self.assertIn("index.html", pending.line["attachments"][0])
        self.assertIn("style.css", pending.line["attachments"][1])


class ForwardedFilesTest(unittest.IsolatedAsyncioTestCase):
    """Penta transfère dans le salon de Rika un message qui porte notes.txt : elle lit le fichier."""

    def setUp(self):
        self.bot = bot = mock.Mock()
        bot.attachments = AttachmentReader(SimpleNamespace(max_image_size=10_000_000, pdf_max_pages=10))
        bot.timestamp.return_value = "10/11/2026 17:00"
        bot.describe_quoted = ChatBot.describe_quoted
        bot.clean_mentions = mock.AsyncMock(side_effect=lambda text, guild: text)
        bot.read_forward = lambda message: ChatBot.read_forward(bot, message)
        bot.read_attachments = mock.AsyncMock(return_value=([], [], []))
        bot.read_gif = mock.AsyncMock(return_value=None)
        bot.read_reply = mock.AsyncMock(return_value=(None, [], []))

    async def read(self, *files):
        snapshot = SimpleNamespace(content="", attachments=list(files), stickers=[], embeds=[])
        message = mock.Mock(attachments=[], stickers=[], message_snapshots=[snapshot])
        message.author.display_name = message.author.name = "Penta"
        return await ChatBot.read_main_message(self.bot, message, "")

    async def test_given_to_claude_but_not_kept_in_memory(self):
        pending = await self.read(text_file("notes.txt", "acheter du pain"))
        self.assertIn("[Contenu du fichier « notes.txt » du message transféré :]\nacheter du pain", pending.extra)
        self.assertIn("fichier texte « notes.txt »", pending.line["forward"])
        self.assertNotIn("acheter du pain", str(pending.line))

    async def test_too_long_file_named(self):
        big = text_file("gros.txt", "x", size=100_001)
        pending = await self.read(big)
        self.assertIn("[fichier texte « gros.txt » : trop long", pending.line["forward"])
        big.read.assert_not_awaited()


class CitedFilesTest(unittest.IsolatedAsyncioTestCase):
    """Penta clique sur « Répondre » sous le message de Rika qui porte index.html : elle relit le fichier."""

    def setUp(self):
        self.bot = bot = mock.Mock()
        bot.attachments = AttachmentReader(SimpleNamespace(max_image_size=10_000_000, pdf_max_pages=10))
        bot.timestamp.return_value = "10/11/2026 17:00"
        bot.describe_quoted = ChatBot.describe_quoted
        self.page = text_file("index.html", "<p>page</p>")
        self.cited = mock.Mock(clean_content="Tiens, ta page !", attachments=[self.page], stickers=[], embeds=[],
                               message_snapshots=[])
        self.cited.author = bot.user
        bot.fetch_cited = mock.AsyncMock(return_value=self.cited)

    async def test_cited_file_read(self):
        message = mock.Mock(attachments=[])
        reply, images, texts = await ChatBot.read_reply(self.bot, message, want_images=True)
        self.assertEqual(texts, [("index.html", "<p>page</p>")])
        self.assertEqual(reply, "en réponse à ton message du 10/11/2026 17:00 : « Tiens, ta page ! » "
                                "[fichier texte « index.html » : tu le lis avec ce message seulement, son contenu "
                                "n'est pas conservé en mémoire]")
        # Cette description reste dans la mémoire : relue trois messages plus tard, elle ne doit pas laisser croire
        # que Rika a encore le fichier sous les yeux (elle le réécrirait de mémoire au lieu de le redemander).
        self.assertNotIn("est joint", reply)

    async def test_cited_file_shares_the_limit(self):
        # Penta joint déjà 80 Ko de fichiers : les 30 Ko du fichier cité ne tiennent plus, il n'est pas téléchargé.
        self.page.size = 30_000
        reply, _, texts = await ChatBot.read_reply(self.bot, mock.Mock(), want_images=True, text_budget=20_000)
        self.assertEqual(texts, [])
        self.assertIn("[fichier texte « index.html » : trop long pour être relu avec ce message]", reply)
        self.page.read.assert_not_awaited()

    async def test_cited_forward_read(self):
        # Alice transfère un message qui porte notes.txt, Penta y répond : un transfert n'a ni texte ni fichier à
        # lui, Rika doit lire le message d'origine (sinon elle voyait « (message vide) »).
        snapshot = SimpleNamespace(content="RDV <@1> samedi", attachments=[text_file("notes.txt", "à faire")],
                                   stickers=[], embeds=[])
        forward = mock.Mock(clean_content="", attachments=[], stickers=[], message_snapshots=[snapshot])
        forward.author.display_name = forward.author.name = "Alice"
        self.bot.fetch_cited.return_value = forward
        self.bot.clean_mentions = mock.AsyncMock(side_effect=lambda text, guild: text.replace("<@1>", "@Paulo"))
        reply, _, texts = await ChatBot.read_reply(self.bot, mock.Mock(), want_images=True)
        self.assertEqual(texts, [("notes.txt", "à faire")])
        self.assertTrue(reply.startswith("en réponse au message transféré par Alice du 10/11/2026 17:00 : "
                                         "« RDV @Paulo samedi » [fichier texte « notes.txt »"), reply)

    async def test_long_cited_forward_kept_whole(self):
        # « @Rika résume ça » en réponse à un long article transféré : c'est lui qu'elle doit lire, en entier. Un
        # message ordinaire, lui, reste une citation, coupée à QUOTE_MAX_LENGTH.
        article = "Le studio détaille la suite du jeu. " * 100 + "Sortie le 12 mars."
        snapshot = SimpleNamespace(content=article, attachments=[], stickers=[], embeds=[])
        forward = mock.Mock(clean_content="", attachments=[], stickers=[], message_snapshots=[snapshot])
        self.bot.fetch_cited.return_value = forward
        self.bot.clean_mentions = mock.AsyncMock(side_effect=lambda text, guild: text)
        reply, _, _ = await ChatBot.read_reply(self.bot, mock.Mock(), want_images=True)
        self.assertIn(f"« {article} »", reply)
        self.cited.clean_content = article
        self.bot.fetch_cited.return_value = self.cited
        reply, _, _ = await ChatBot.read_reply(self.bot, mock.Mock(), want_images=True)
        self.assertNotIn("12 mars", reply)

    async def test_cited_photo_still_mentioned_next_to_the_file(self):
        # Lucas envoie sa propre photo en citant un message qui contient une photo et notes.txt : la photo citée
        # n'est pas transmise (celle de Lucas passe avant), mais Rika doit encore savoir qu'elle existe.
        photo = mock.Mock(filename="photo.jpg", content_type="image/jpeg", size=1000)
        notes = text_file("notes.txt", "à faire")
        self.cited.attachments = [photo, notes]
        reply, images, _ = await ChatBot.read_reply(self.bot, mock.Mock(), want_images=False)
        self.assertEqual(images, [])
        self.assertIn("[pièce jointe]", reply)
        self.assertIn("notes.txt", reply)

    async def test_given_to_claude_but_not_kept_in_memory(self):
        bot = mock.Mock()
        bot.read_forward = mock.AsyncMock(return_value=(None, [], []))
        bot.read_attachments = mock.AsyncMock(return_value=([], [], []))
        bot.read_gif = mock.AsyncMock(return_value=None)
        bot.read_reply = mock.AsyncMock(return_value=("en réponse à ton message : [fichier texte « index.html »]", [],
                                                      [("index.html", "<p>page</p>")]))
        bot.timestamp.return_value = "10/11/2026 18:00"
        bot.message_body.return_value = "mets le menu en bleu"
        message = mock.Mock(attachments=[], stickers=[])
        message.author.display_name = message.author.name = "Penta"
        pending = await ChatBot.read_main_message(bot, message, "mets le menu en bleu")
        self.assertIn("[Contenu du fichier « index.html » du message cité :]\n<p>page</p>", pending.extra)
        self.assertNotIn("<p>page</p>", str(pending.line))  # la mémoire ne garde que le nom


class MentionTest(unittest.IsolatedAsyncioTestCase):
    async def test_every_text_file_of_a_mention_read(self):
        bot = mock.Mock()
        bot.settings.pdf_max_pages = 10
        bot.attachments = AttachmentReader(SimpleNamespace(max_image_size=10_000_000, pdf_max_pages=10))
        bot.read_gif = mock.AsyncMock(return_value=None)
        bot.read_reply = mock.AsyncMock(return_value=(None, [], []))
        bot.timestamp.return_value = "10/11/2026 18:00"
        message = mock.Mock(attachments=[text_file("index.html", "<p>page</p>"), text_file("style.css", "p{}")],
                            clean_content="@Rika regarde", guild=None)
        message.author.display_name = message.author.name = "Penta"
        bot.user.name = "Rika"
        prompt, images = await ChatBot.mention_part(bot, message)
        self.assertIn("<p>page</p>", prompt)
        self.assertIn("p{}", prompt)


if __name__ == "__main__":
    unittest.main()
