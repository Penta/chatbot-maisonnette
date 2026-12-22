"""Tests de la préparation des pièces jointes (images, PDF, fichiers texte). Lancer depuis la racine du projet : python -m unittest"""

import asyncio
import codecs
import io
import math
import random
import struct
import threading
import time
import unittest
import zlib
from types import SimpleNamespace
from unittest import mock

import aiohttp
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfWriter

from bot import attachments, gifs, images, pdf_files
from bot.attachments import AttachmentReader
from bot.images import MAX_DIMENSION, MAX_PATCHES, MAX_PIXELS, ImageError, _target_size, prepare_image
from bot.media import ImageData, user_content
from bot.pdf_files import PdfError, prepare_pdf
from bot.text_files import TextFileError, decode_text_file


def encode(img: Image.Image, fmt: str, **options) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def noise(size: tuple[int, int], mode: str = "RGB") -> Image.Image:
    """Image de bruit (toujours le même) : presque impossible à compresser."""
    channels = len(mode)
    return Image.frombytes(mode, size, random.Random(0).randbytes(size[0] * size[1] * channels))


def opened(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def png_header(width: int, height: int) -> bytes:
    """PNG qui annonce ses dimensions mais ne contient aucun pixel."""
    def chunk(kind: bytes, content: bytes) -> bytes:
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", b""))


class PrepareImageTest(unittest.TestCase):
    def test_small_jpeg_and_png_sent_as_is(self):
        for fmt, media_type in (("JPEG", "image/jpeg"), ("PNG", "image/png"),
                                ("GIF", "image/gif"), ("WEBP", "image/webp")):
            with self.subTest(fmt):
                data = encode(Image.new("RGB", (200, 100), "red"), fmt)
                result = prepare_image(data)
                self.assertEqual(result.media_type, media_type)
                self.assertIs(result.data, data)

    def test_exactly_max_dimension_sent_as_is(self):
        data = encode(Image.new("RGB", (MAX_DIMENSION, 100), "red"), "PNG")
        self.assertIs(prepare_image(data).data, data)

    def test_sharp_as_claude_sees_it(self):
        # Tailles données par la documentation de l'API : une capture d'écran courante part telle quelle, une image plus
        # grande est réduite à ce que Claude en verrait, pas plus.
        for size, expected in (((1920, 1080), (1920, 1080)), ((2560, 1440), (2560, 1440)),
                               ((3840, 2160), (2576, 1449)), ((1080, 2400), (1080, 2400))):
            with self.subTest(size=size):
                data = encode(Image.new("RGB", size, "red"), "PNG")
                result = prepare_image(data)
                self.assertEqual(opened(result.data).size, expected)
                self.assertEqual(result.data is data, size == expected)
        # Deux limites : le grand côté, et le nombre de carrés de 28 pixels (4:3, carré).
        for size in ((4000, 3000), (3000, 4000), (4100, 4100), (9000, 40), (1, 9000), (2576, 2576)):
            width, height = target = _target_size(*size)
            with self.subTest(size=size, target=target):
                self.assertLessEqual(max(target), MAX_DIMENSION)
                patches = math.ceil(width / 28) * math.ceil(height / 28)
                self.assertLessEqual(patches, MAX_PATCHES)
                self.assertTrue(max(target) == MAX_DIMENSION or patches > 0.97 * MAX_PATCHES)

    def test_large_png_reduced(self):
        result = prepare_image(encode(Image.new("RGB", (2 * MAX_DIMENSION, 1000), "blue"), "PNG"))
        self.assertEqual(result.media_type, "image/png")  # sans perte : le texte des captures reste net
        self.assertEqual(opened(result.data).size, (MAX_DIMENSION, 500))

    def test_large_jpeg_reduced(self):
        result = prepare_image(encode(Image.new("RGB", (1000, 2 * MAX_DIMENSION), "green"), "JPEG"))
        self.assertEqual(result.media_type, "image/jpeg")
        self.assertEqual(opened(result.data).size, (500, MAX_DIMENSION))

    def test_unsupported_formats_converted(self):
        for fmt in ("BMP", "TIFF"):
            with self.subTest(fmt):
                result = prepare_image(encode(Image.new("RGB", (200, 100), "red"), fmt))
                self.assertEqual(result.media_type, "image/png")
                img = opened(result.data)
                self.assertEqual((img.format, img.size), ("PNG", (200, 100)))

    def test_high_bit_depth_grey_rescaled(self):
        # Gris 16 bits (scan, radio, astronomie) : ramené sur 8 bits, pas écrêté en blanc.
        cases = (("PNG", Image.new("I;16", (2000, 1000), 20000), 78),   # 20000/65535 ≈ 78/255
                 ("TIFF", Image.new("I", (200, 100), 20000), 78),       # entiers dans la plage 16 bits
                 ("TIFF", Image.new("F", (200, 100), 0.5), 128),        # flottants entre 0 et 1
                 ("TIFF", Image.new("F", (200, 100), 100.0), 100))      # déjà dans la plage 8 bits
        for fmt, img, expected in cases:
            with self.subTest(fmt=fmt, mode=img.mode, value=img.getpixel((0, 0))):
                result = opened(prepare_image(encode(img, fmt)).data)
                self.assertEqual(result.convert("L").getpixel((0, 0)), expected)

    def test_float_holes_ignored(self):
        # Carte d'altitude (120 à 850 m) dont un tiers est un trou : le trou devient noir, sans écraser
        # l'échelle du reste, étalée de la plus basse à la plus haute altitude (pas lue comme du 16 bits).
        for hole in (-3.4e38, float("inf"), float("-inf"), float("nan")):
            with self.subTest(hole=hole):
                img = Image.new("F", (3000, 100), 485.0)
                img.paste(850.0, (1000, 0, 1500, 100))
                img.paste(120.0, (2500, 0, 3000, 100))
                img.paste(hole, (0, 0, 1000, 100))
                result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
                self.assertEqual(result.getpixel((0, 0)), 0)
                # À quelques niveaux près : la réduction dépasse un peu 850 et 120 au bord des zones.
                for x, expected in ((1240, 255), (2010, 128), (2999, 0)):
                    self.assertAlmostEqual(result.getpixel((x * result.width // 3000, 0)), expected, delta=12)

    def test_float_only_holes_black(self):
        img = Image.new("F", (200, 100), float("nan"))
        img.paste(float("inf"), (100, 0, 200, 100))
        result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
        self.assertEqual(result.getextrema(), (0, 0))

    def test_huge_float_values_not_holes(self):
        # Densités de colonne en astronomie : de vraies mesures de 1e21 à 5e21, pas des trous à noircir.
        img = Image.new("F", (300, 100), 1e21)
        img.paste(3e21, (100, 0, 200, 100))
        img.paste(5e21, (200, 0, 300, 100))
        result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
        for x, expected in ((50, 0), (150, 128), (250, 255)):
            self.assertAlmostEqual(result.getpixel((x, 0)), expected, delta=2)

    def test_float_hole_trace_not_a_measure(self):
        # Réduits tels quels, les trous laisseraient autour d'eux des traces de toutes tailles (jusqu'à
        # quelques dizaines), prises pour des mesures : les gris du reste seraient écrasés.
        cases = []
        band = Image.new("F", (5003, 60), 0.5)  # fine bande de trous
        band.paste(3.4e38, (33, 10, 800, 18))
        cases.append((band, (0.64, 0.8), 128))
        tiny = Image.new("F", (12057, 81), 0.5)  # un seul trou de 1×3 pixels
        tiny.paste(-3.4028234663852886e38, (511, 40, 512, 43))
        cases.append((tiny, (0.64, 0.3), 128))
        # Scène satellite inclinée, entourée de « sans donnée » : bords en escalier.
        w, h, angle = 1794, 2854, math.radians(6)
        corners = [(w / 2 + dx * math.cos(angle) - dy * math.sin(angle),
                    h / 2 + dx * math.sin(angle) + dy * math.cos(angle))
                   for dx, dy in ((-0.3 * w, -0.4 * h), (0.3 * w, -0.4 * h), (0.3 * w, 0.4 * h), (-0.3 * w, 0.4 * h))]
        inside = Image.new("L", (w, h), 0)
        ImageDraw.Draw(inside).polygon(corners, fill=255)
        tilted = Image.new("F", (w, h), -3.4028234663852886e38)
        tilted.paste(100.0, mask=inside)
        cases.append((tilted, (0.5, 0.5), 100))
        for img, (x, y), expected in cases:  # x et y : part de la largeur et de la hauteur
            with self.subTest(size=img.size):
                result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
                self.assertEqual(result.getpixel((int(x * result.width), int(y * result.height))), expected)

    def test_scattered_float_holes_keep_the_data(self):
        # Carte d'altitude : mer uniforme à 0 sans trou, terre (0 à 1020 m du haut en bas) parsemée de 5 %
        # de pixels sans donnée. Presque toute la terre est près d'un trou : elle garde ses gris, au lieu
        # d'être ramenée à la seule valeur de la mer.
        w, h = 3200, 2000
        img = Image.linear_gradient("L").resize((w, h)).convert("F").point(lambda v: v * 4)
        img.paste(0.0, (0, 0, 800, h))
        pixels, rng = img.load(), random.Random(0)
        for _ in range(w * h // 20):
            pixels[rng.randrange(800, w), rng.randrange(h)] = float("nan")
        result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
        # À quelques niveaux près : les trous, bouchés par la plus petite mesure, assombrissent un peu.
        for y, expected in ((0.25, 64), (0.5, 128), (0.75, 191)):
            self.assertAlmostEqual(result.getpixel((result.width * 2 // 3, int(y * result.height))), expected, delta=15)

    def test_value_next_to_float_hole_kept(self):
        # Image non réduite : une vraie mesure collée à un trou (un point à 5000 sur un fond à 1000) n'est
        # pas écrêtée, et reste le blanc de l'échelle.
        img = Image.new("F", (100, 100), 1000.0)
        img.paste(float("nan"), (40, 40, 60, 60))
        img.paste(5000.0, (60, 48, 62, 52))
        result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
        self.assertEqual(result.getpixel((61, 50)), 255)
        self.assertEqual(result.getpixel((10, 10)), 0)

    def test_climate_fill_value_is_a_hole(self):
        # Données climatiques : 1e20 pile est la valeur « manquante » standard, un trou, alors que les autres
        # valeurs géantes restent des mesures (voir test_huge_float_values_not_holes).
        img = Image.new("F", (300, 100), 1e20)  # océan
        img.paste(250.0, (100, 0, 200, 100))  # températures en kelvins
        img.paste(300.0, (200, 0, 300, 100))
        result = opened(prepare_image(encode(img, "TIFF")).data).convert("L")
        for x, expected in ((50, 0), (150, 0), (250, 255)):
            self.assertEqual(result.getpixel((x, 0)), expected)

    def test_uniform_out_of_range_grey(self):
        # Image uniforme hors des plages connues : rien à voir, mais un gris moyen plutôt qu'un noir de trou.
        # Aussi pour de très grandes valeurs, où ajouter 1 ne change plus rien.
        with_holes = Image.new("F", (200, 100), 1e19)
        with_holes.paste(float("nan"), (0, 0, 100, 100))
        for img in (Image.new("I", (200, 100), 100000), Image.new("F", (200, 100), -5.0),
                    Image.new("F", (200, 100), 1e19), Image.new("F", (200, 100), -1e19), with_holes):
            with self.subTest(mode=img.mode, value=img.getpixel((199, 0))):
                result = opened(prepare_image(encode(img, "TIFF")).data)
                self.assertEqual(result.convert("L").getpixel((199, 0)), 128)

    def test_transparency_kept(self):
        result = prepare_image(encode(Image.new("RGBA", (3000, 100), (255, 0, 0, 0)), "PNG"))
        self.assertEqual(result.media_type, "image/png")
        self.assertEqual(opened(result.data).mode, "RGBA")

    def test_heavy_png_becomes_jpeg(self):
        # Limite de l'API abaissée : le PNG la dépasse, le JPEG (avec perte) passe en dessous.
        img = noise((300, 300))
        png, jpeg = encode(img, "PNG", optimize=True), encode(img, "JPEG", quality=45, optimize=True)
        self.assertLess(len(jpeg), len(png))
        with mock.patch.object(images, "API_MAX_BYTES", (len(png) + len(jpeg)) // 2):
            result = prepare_image(encode(img, "PNG"))
        self.assertEqual(result.media_type, "image/jpeg")
        self.assertLessEqual(len(result.data), (len(png) + len(jpeg)) // 2)

    def test_heavy_transparent_png_on_white(self):
        img = noise((300, 300), "RGBA")
        with mock.patch.object(images, "API_MAX_BYTES", len(encode(img, "PNG", optimize=True)) // 2):
            result = prepare_image(encode(img, "PNG"))
        self.assertEqual(result.media_type, "image/jpeg")
        self.assertEqual(opened(result.data).mode, "RGB")

    def test_too_heavy_even_compressed(self):
        with mock.patch.object(images, "API_MAX_BYTES", 1000), self.assertRaises(ImageError) as ctx:
            prepare_image(encode(noise((300, 300)), "PNG"))
        self.assertIn("compresser suffisamment", ctx.exception.user_message)

    def test_not_an_image(self):
        for data in (b"", b"bonjour, ceci n'est pas une image", encode(Image.new("RGB", (50, 50)), "PNG")[:40]):
            with self.subTest(data=data[:10]), self.assertRaises(ImageError) as ctx:
                prepare_image(data)
            self.assertIn("Je n'arrive pas à lire cette image", ctx.exception.user_message)

    def test_too_many_pixels_refused_before_decoding(self):
        # En-tête seul, sans pixels : refusée d'après l'en-tête, sinon le décodage échouerait.
        with self.assertRaises(ImageError) as ctx:
            prepare_image(png_header(MAX_PIXELS // 1000 + 1, 1000))
        self.assertIn("beaucoup trop grande", ctx.exception.user_message)
        with self.assertRaises(ImageError) as ctx:  # juste à la limite : décodage tenté
            prepare_image(png_header(MAX_PIXELS // 1000, 1000))
        self.assertIn("Je n'arrive pas à lire", ctx.exception.user_message)

    def test_pillow_limit_also_refused(self):
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000), self.assertRaises(ImageError) as ctx:
            prepare_image(encode(Image.new("RGB", (100, 100)), "PNG"))
        self.assertIn("beaucoup trop grande", ctx.exception.user_message)

    def test_baseline_jpeg_allowed_more_pixels(self):
        # Seuils abaissés pour ne pas fabriquer une vraie image géante.
        img = Image.new("RGB", (2 * MAX_DIMENSION, 1000), "green")
        with mock.patch.object(images, "MAX_PIXELS", 1000):
            self.assertEqual(opened(prepare_image(encode(img, "JPEG")).data).size, (MAX_DIMENSION, 500))
            with self.assertRaises(ImageError) as ctx:  # progressif : gardé en entier au décodage
                prepare_image(encode(img, "JPEG", progressive=True))
            self.assertIn("beaucoup trop grande", ctx.exception.user_message)
        with mock.patch.object(images, "MAX_JPEG_PIXELS", 1000), self.assertRaises(ImageError):
            prepare_image(encode(img, "JPEG"))

    def test_large_webp_refused(self):
        # 4100 × 4100, fixe ou animé : le décodeur WebP prendrait plus de 300 Mo, contre 100 pour un PNG.
        img = Image.new("RGB", (4100, 4100), "green")
        animated = encode(img, "WEBP", save_all=True, append_images=[Image.new("RGB", img.size, "red")])
        for data in (encode(img, "WEBP"), animated):
            with self.assertRaises(ImageError) as ctx:
                attachments.prepare_attached_image(data)
            self.assertIn("beaucoup trop grande", ctx.exception.user_message)
        self.assertEqual(opened(prepare_image(encode(img, "PNG")).data).size, _target_size(4100, 4100))

    def test_transparent_and_palette_images_shrunk_by_strips(self):
        # Jamais une copie entière d'une grande image (400 Mo pour un PNG transparent de 40 millions de pixels), et
        # le même résultat que d'un seul coup, sans trace entre les bandes.
        gradient = Image.linear_gradient("L").resize((3300, 2500))
        across = gradient.transpose(Image.Transpose.FLIP_LEFT_RIGHT).rotate(90, expand=True).resize(gradient.size)
        rgba = Image.merge("RGBA", (gradient, across, gradient, across))
        palette = rgba.convert("RGB").quantize(32)
        palette.info["transparency"] = 3
        images_by_mode = {"RGBA": rgba, "LA": rgba.convert("LA"), "P": palette, "1": gradient.convert("1"),
                          "panorama": rgba.resize((9000, 40))}
        for name, img in images_by_mode.items():
            with self.subTest(name):
                mode = {"P": "RGBA", "1": "RGB"}.get(img.mode, img.mode)
                copied = []
                crop = Image.Image.crop
                with mock.patch.object(images, "_STRIP_PIXELS", 200_000), \
                        mock.patch.object(Image.Image, "crop", lambda i, box: copied.append(box) or crop(i, box)):
                    small = images._shrink_by_strips(img, _target_size(*img.size))
                self.assertGreater(len(copied), 1)
                whole = img.convert(mode).resize(small.size, Image.Resampling.LANCZOS)
                white = Image.new("RGBA", small.size, "white")  # la couleur d'un pixel transparent ne se voit pas
                self.assertEqual((small.mode, small.size), (mode, _target_size(*img.size)))
                difference = ImageChops.difference(*(Image.alpha_composite(white, i.convert("RGBA"))
                                                     for i in (small, whole)))
                self.assertLessEqual(max(high for _, high in difference.getextrema()), 2)

    def test_transparent_image_keeps_its_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # à tourner d'un quart de tour
        for fmt in ("PNG", "TIFF"):
            with self.subTest(fmt):
                data = encode(Image.new("RGBA", (2 * MAX_DIMENSION, 1000), (255, 0, 0, 128)), fmt, exif=exif)
                self.assertEqual(opened(prepare_image(data).data).size, (500, MAX_DIMENSION))

    def test_jpeg_decoded_small(self):
        # Panorama : réduit au décodage d'après son grand côté, pas son petit.
        decoded_sizes = []
        thumbnail = Image.Image.thumbnail

        def spy(img, *args, **kwargs):
            decoded_sizes.append(img.size)
            return thumbnail(img, *args, **kwargs)

        with mock.patch.object(Image.Image, "thumbnail", autospec=True, side_effect=spy):
            result = prepare_image(encode(Image.new("RGB", (4 * MAX_DIMENSION, 1000), "green"), "JPEG"))
        self.assertEqual(decoded_sizes, [(MAX_DIMENSION, 250)])
        self.assertEqual(opened(result.data).size, (MAX_DIMENSION, 250))

    def test_exif_orientation_applied(self):
        img = Image.new("RGB", (2 * MAX_DIMENSION, 1000), "green")
        exif = img.getexif()
        exif[0x0112] = 6  # photo prise téléphone tourné : à pivoter d'un quart de tour
        result = prepare_image(encode(img, "JPEG", exif=exif))
        self.assertEqual(opened(result.data).size, (500, MAX_DIMENSION))


class ImagesAtOnceTest(unittest.IsolatedAsyncioTestCase):
    async def test_images_prepared_one_at_a_time(self):
        running = peak = 0
        lock = threading.Lock()

        def slow_prepare(data: bytes) -> ImageData:
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.05)
            with lock:
                running -= 1
            return ImageData("image/png", data)

        reader, files = self.reader_and_files(4)
        with mock.patch.object(attachments, "prepare_image", slow_prepare):
            results = await asyncio.gather(reader.download_images(files[:2]),
                                           reader.quoted_images(files[2:], "cité"))
        self.assertEqual(peak, attachments.MAX_IMAGES_AT_ONCE)  # tous messages confondus
        self.assertEqual([r.data for batch in results for r in batch], [b"\0", b"\1", b"\2", b"\3"])

    async def test_slot_kept_until_cancelled_image_is_decoded(self):
        # Annuler l'attente n'arrête pas le thread : sa place reste prise jusqu'à ce qu'il finisse.
        started = []
        release = threading.Event()

        def blocking_prepare(data: bytes) -> ImageData:
            started.append(data)
            release.wait(5)
            return ImageData("image/png", data)

        reader, files = self.reader_and_files(2)
        with mock.patch.object(attachments, "prepare_image", blocking_prepare):
            try:
                first = asyncio.create_task(reader.download_image(files[0]))
                while not started:
                    await asyncio.sleep(0.01)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(reader.download_image(files[1]))
                await asyncio.sleep(0.1)
                self.assertEqual(started, [b"\0"])  # la première décode encore : la deuxième attend
            finally:
                release.set()
            self.assertEqual((await second).data, b"\1")

    @staticmethod
    def reader_and_files(count: int) -> tuple[AttachmentReader, list[SimpleNamespace]]:
        reader = AttachmentReader(SimpleNamespace(max_image_size=10_000_000))
        files = [SimpleNamespace(filename=f"{i}.png", content_type="image/png", size=10,
                                 read=mock.AsyncMock(return_value=bytes([i])))
                 for i in range(count)]
        return reader, files


class DownloadFailureTest(unittest.IsolatedAsyncioTestCase):
    """Une coupure réseau ou un délai dépassé pendant le téléchargement prévient le membre au lieu de tout faire échouer."""

    def setUp(self):
        self.reader = AttachmentReader(SimpleNamespace(max_image_size=10_000_000, pdf_max_pages=10))

    @staticmethod
    def file(name: str, read) -> SimpleNamespace:
        return SimpleNamespace(filename=name, content_type=None, size=10, read=read)

    def broken(self, name: str) -> SimpleNamespace:
        return self.file(name, mock.AsyncMock(side_effect=aiohttp.ClientConnectionError("connexion réinitialisée")))

    async def test_connection_error_asks_to_retry(self):
        for name, error in (("photo.png", ImageError), ("doc.pdf", PdfError), ("notes.txt", TextFileError)):
            with self.subTest(name), self.assertLogs("chatbot.discord", "ERROR"):
                with self.assertRaises(error) as caught:
                    await self.reader.read([self.broken(name)])
                self.assertIn("réessaie", caught.exception.user_message)

    async def test_quoted_image_unreadable_is_ignored(self):
        good = self.file("ok.png", mock.AsyncMock(return_value=b"ok"))
        with mock.patch.object(attachments, "prepare_image", lambda data: ImageData("image/png", data)), \
                self.assertLogs("chatbot.discord", "WARNING"):
            result = await self.reader.quoted_images([self.broken("ko.png"), good], "cité")
        self.assertEqual([r.data for r in result], [b"ok"])

    async def test_download_timeout(self):
        async def never_ends():
            await asyncio.sleep(10)

        with mock.patch.object(attachments, "DOWNLOAD_TIMEOUT", 0.01), self.assertLogs("chatbot.discord", "ERROR"):
            with self.assertRaises(ImageError):
                await self.reader.download_image(self.file("lente.png", never_ends))


def animated(count: int, fmt: str) -> bytes:
    """Animation de count images de couleurs différentes."""
    frames = [Image.new("RGB", (100, 100), (i * 12, 0, 255 - i * 12)) for i in range(count)]
    return encode(frames[0], fmt, save_all=True, append_images=frames[1:], duration=100, loop=0)


class AnimatedAttachmentTest(unittest.IsolatedAsyncioTestCase):
    """GIF ou WebP animé joint au message : Claude voit le déroulé de l'animation, pas seulement sa première image
    (l'API ne lit que celle-là), et sait qu'il regarde une animation."""

    def setUp(self):
        self.reader = AttachmentReader(SimpleNamespace(max_image_size=10_000_000))

    @staticmethod
    def file(name: str, data: bytes) -> SimpleNamespace:
        return SimpleNamespace(filename=name, content_type=None, size=len(data), read=mock.AsyncMock(return_value=data))

    async def test_animation_becomes_grid(self):
        for fmt in ("GIF", "WEBP"):
            with self.subTest(fmt):
                image = await self.reader.download_image(self.file(f"meme.{fmt.lower()}", animated(20, fmt)))
                self.assertEqual((image.animated, image.frames), (True, 6))
                self.assertEqual(image.media_type, "image/jpeg")
                self.assertGreater(opened(image.data).width, 100)  # plusieurs images côte à côte

    async def test_quoted_animation_becomes_grid(self):
        images = await self.reader.quoted_images([self.file("meme.gif", animated(20, "GIF"))], "cité")
        self.assertEqual(images[0].frames, 6)

    async def test_still_gif_unchanged(self):
        data = encode(Image.new("RGB", (100, 100), "red"), "GIF")
        image = await self.reader.download_image(self.file("fixe.gif", data))
        self.assertEqual((image.animated, image.frames, image.media_type, image.data), (False, 1, "image/gif", data))

    async def test_multi_image_files_are_not_animations(self):
        # Photo de téléphone en MPO (image HDR ou de profondeur en plus), TIFF de plusieurs pages : plusieurs images,
        # mais pas une animation. La photo reste entière, au lieu d'une grille de vignettes.
        photo = Image.new("RGB", (2000, 1500), "red")
        for fmt, extra, options in (("MPO", Image.new("RGB", (500, 375), "blue"), {}),
                                    ("TIFF", photo, {"compression": "tiff_deflate"})):
            with self.subTest(fmt):
                data = encode(photo, fmt, save_all=True, append_images=[extra], **options)
                image = await self.reader.download_image(self.file(f"photo.{fmt.lower()}", data))
                self.assertEqual((image.animated, image.frames), (False, 1))
                self.assertEqual(opened(image.data).size, photo.size)

    async def test_broken_animation_shows_first_image(self):
        # Animation illisible au-delà de sa première image : mieux vaut celle-ci que rien, et Claude le sait.
        with mock.patch.object(attachments, "prepare_gif", side_effect=ImageError("GIF illisible.")):
            image = await self.reader.download_image(self.file("abime.gif", animated(5, "GIF")))
        self.assertEqual((image.animated, image.frames, image.media_type), (True, 1, "image/gif"))

    async def test_too_long_animation_shows_first_image(self):
        with mock.patch.object(gifs, "GIF_MAX_TOTAL_PIXELS", 100 * 100 * 10):
            image = await self.reader.download_image(self.file("long.gif", animated(20, "GIF")))
        self.assertEqual((image.animated, image.frames), (True, 1))

    async def test_unreadable_file_keeps_image_message(self):
        with self.assertRaises(ImageError) as caught:
            await self.reader.download_image(self.file("photo.gif", b"pas une image"))
        self.assertIn("Je n'arrive pas à lire cette image", caught.exception.user_message)

    def test_claude_told_it_is_an_animation(self):
        grid = ImageData("image/jpeg", b"grille", animated=True, frames=6)
        first = ImageData("image/gif", b"gif", animated=True)
        for pictures, label, said in (([grid], "Image jointe", "6 moments"),
                                      ([ImageData("image/png", b"png"), grid], "Image 2", "6 moments"),
                                      ([first], "Image jointe", "seule sa première image")):
            with self.subTest(label=label, said=said):
                content = user_content([("Regarde ça", pictures)])
                texts = [block["text"] for block in content if block["type"] == "text"]
                self.assertTrue(any(t.startswith(label) and said in t for t in texts), texts)

    def test_still_image_not_described(self):
        content = user_content([("Regarde ça", [ImageData("image/png", b"png")])])
        self.assertEqual([block["type"] for block in content], ["image", "text"])


def pdf(pages: int, password: str | None = None, owner_password: str | None = None,
        algorithm: str | None = None) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    if password is not None:
        writer.encrypt(user_password=password, owner_password=owner_password or "propriétaire", algorithm=algorithm)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class PreparePdfTest(unittest.TestCase):
    def test_valid_pdf(self):
        data = pdf(3)
        result = prepare_pdf("cours.pdf", data, max_pages=3)
        self.assertTrue(result.is_pdf)
        self.assertEqual(result.name, "cours.pdf")
        self.assertIs(result.data, data)
        self.assertEqual(result.pages, 3)  # compte dans le budget de la requête (voir media.fit_in_request)

    def test_too_many_pages(self):
        with self.assertRaises(PdfError) as ctx:
            prepare_pdf("cours.pdf", pdf(4), max_pages=3)
        self.assertEqual(ctx.exception.user_message,
                         "Ce PDF a 4 pages : je n'en lis que 3 au maximum. Envoie-moi seulement les pages utiles.")

    def test_no_page(self):
        with self.assertRaises(PdfError) as ctx:
            prepare_pdf("vide.pdf", pdf(0), max_pages=3)
        self.assertIn("aucune page", ctx.exception.user_message)

    def test_password(self):
        with self.assertRaises(PdfError) as ctx:
            prepare_pdf("secret.pdf", pdf(1, password="secret"), max_pages=3)
        self.assertIn("mot de passe", ctx.exception.user_message)

    def test_owner_password_only(self):
        # Chiffré sans mot de passe d'ouverture (seulement des droits limités) : lisible.
        self.assertTrue(prepare_pdf("protégé.pdf", pdf(1, password=""), max_pages=3).is_pdf)

    def test_owner_password_only_aes(self):
        # Chiffrement AES-256 (Acrobat, LibreOffice récents) : pypdf a besoin de la bibliothèque cryptography.
        data = pdf(2, password="", owner_password="propriétaire", algorithm="AES-256")
        self.assertEqual(prepare_pdf("protégé.pdf", data, max_pages=3).pages, 2)

    def test_missing_decryption_library(self):
        # Sans bibliothèque de déchiffrement, pypdf refuse le PDF : le dire clairement, et le signaler à l'administrateur.
        error = pdf_files.DependencyError("cryptography>=3.1 is required for AES algorithm")
        with mock.patch.object(pdf_files, "PdfReader", side_effect=error), \
                self.assertLogs("chatbot.pdf", "WARNING") as logs, self.assertRaises(PdfError) as ctx:
            prepare_pdf("protégé.pdf", b"%PDF", max_pages=3)
        self.assertIn("protégé", ctx.exception.user_message)
        self.assertIn("cryptography", logs.output[0])

    def test_missing_other_library(self):
        # Une autre bibliothèque manquante (brotli : compression rare) ne fait pas croire à un PDF protégé.
        error = pdf_files.DependencyError("brotli is required for BrotliDecode. Install it with: pip install pypdf[brotli]")
        with mock.patch.object(pdf_files, "PdfReader", side_effect=error), \
                self.assertLogs("chatbot.pdf", "WARNING") as logs, self.assertRaises(PdfError) as ctx:
            prepare_pdf("compressé.pdf", b"%PDF", max_pages=3)
        self.assertNotIn("protégé", ctx.exception.user_message)
        self.assertIn("brotli", logs.output[0])

    def test_not_a_pdf(self):
        for data in (b"", b"bonjour, ceci n'est pas un PDF", encode(Image.new("RGB", (50, 50)), "PNG")):
            with self.subTest(data=data[:10]), self.assertLogs("chatbot.pdf", "INFO"), \
                    self.assertRaises(PdfError) as ctx:
                prepare_pdf("faux.pdf", data, max_pages=3)
            self.assertEqual(ctx.exception.user_message, "Je n'arrive pas à lire ce PDF.")


class DecodeTextFileTest(unittest.TestCase):
    def test_utf8(self):
        self.assertEqual(decode_text_file("Été à Noël 😀".encode("utf-8")), "Été à Noël 😀")

    def test_utf8_with_bom(self):
        self.assertEqual(decode_text_file(codecs.BOM_UTF8 + "Été".encode("utf-8")), "Été")

    def test_windows_1252(self):
        # « ANSI » du Bloc-notes : pas de l'UTF-8 valide, lu en Windows-1252.
        self.assertEqual(decode_text_file("Été, 5 € œuvre".encode("cp1252")), "Été, 5 € œuvre")

    def test_bytes_undefined_in_windows_1252(self):
        self.assertEqual(decode_text_file(b"caf\xe9 \x81"), "café �")

    def test_utf8_with_one_invalid_byte(self):
        # Un octet isolé ne fait plus relire tout le fichier en Windows-1252 (« CafÃ© »).
        data = "Café, élève, à bientôt".encode("utf-8") + b"\xff"
        self.assertEqual(decode_text_file(data), "Café, élève, à bientôtÿ")

    def test_windows_1252_with_bytes_that_look_like_utf8(self):
        # « é », espace insécable et « » » font E9 A0 BB : de l'UTF-8 valide par hasard (« 頻 »).
        for text in ("C’est l’été », dit-il", "Rendez-vous à « midi »", "ÉTÉ’"):
            with self.subTest(text):
                self.assertEqual(decode_text_file(text.encode("cp1252")), text)

    def test_utf8_and_windows_1252_lines(self):
        # Fichier surtout en UTF-8 auquel un vieux logiciel a ajouté une ligne en Windows-1252.
        data = "Ligne en UTF-8 : élève, déjà vu\n".encode("utf-8") + "Ligne en ANSI : été".encode("cp1252")
        self.assertEqual(decode_text_file(data), "Ligne en UTF-8 : élève, déjà vu\nLigne en ANSI : été")

    def test_utf8_with_bom_and_invalid_bytes(self):
        # Le BOM UTF-8 dit que le fichier est en UTF-8 : il n'est jamais relu en entier en Windows-1252.
        data = codecs.BOM_UTF8 + "Été".encode("utf-8") + b" \xe9\xe9"
        self.assertEqual(decode_text_file(data), "Été éé")

    def test_utf8_with_real_replacement_characters(self):
        # Les « � » déjà présents (journal abîmé auparavant) ne comptent pas comme des octets invalides.
        data = ("Café élève déjà " + "�" * 5 + " fin ").encode("utf-8") + b"\xe9"
        self.assertEqual(decode_text_file(data), "Café élève déjà " + "�" * 5 + " fin é")

    def test_utf8_cut_in_the_middle_of_a_character(self):
        # Seul le caractère coupé est abîmé, le reste du texte garde ses accents.
        data = "Café ".encode("utf-8") + "é".encode("utf-8")[:1] + " à bientôt".encode("utf-8")
        self.assertEqual(decode_text_file(data), "Café Ã à bientôt")

    def test_utf16_with_bom(self):
        for encoding in ("utf-16-le", "utf-16-be"):
            with self.subTest(encoding):
                bom = codecs.BOM_UTF16_LE if encoding == "utf-16-le" else codecs.BOM_UTF16_BE
                self.assertEqual(decode_text_file(bom + "Été".encode(encoding)), "Été")

    def test_broken_utf16(self):
        with self.assertRaises(TextFileError) as ctx:
            decode_text_file(codecs.BOM_UTF16_LE + b"a\x00b")  # nombre impair d'octets
        self.assertIn("pas du texte lisible", ctx.exception.user_message)

    def test_line_endings_and_spaces(self):
        self.assertEqual(decode_text_file(b"\r\n  ligne 1\r\nligne 2\r\n\r\n"), "ligne 1\nligne 2")

    def test_empty(self):
        for data in (b"", b"  \r\n\t ", codecs.BOM_UTF8):
            with self.subTest(data=data), self.assertRaises(TextFileError) as ctx:
                decode_text_file(data)
            self.assertIn("vide", ctx.exception.user_message)

    def test_binary(self):
        for data in (bytes(range(256)), encode(Image.new("RGB", (50, 50)), "PNG"), "texte".encode("utf-16-le")):
            with self.subTest(data=data[:10]), self.assertRaises(TextFileError) as ctx:
                decode_text_file(data)
            self.assertIn("pas du texte lisible", ctx.exception.user_message)


if __name__ == "__main__":
    unittest.main()
