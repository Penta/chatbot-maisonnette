"""Tests du statut Discord (nuit, durées, reprise après un redémarrage). Lancer depuis la racine du projet : python -m unittest"""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

from bot.anime_history import AnimeHistory
from bot.presence import Kind, PresenceManager, Status, format_duration
from bot.presence_sources import DEEZER_TRACKS_URL, Anime, PresenceSources, SourceError, Track

UTC = timezone.utc
PARIS = ZoneInfo("Europe/Paris")
# Tous les types de statut activés (la nuit n'est jamais tirée au sort : pas de poids).
WEIGHTS = {kind.value: 1 for kind in Kind if kind is not Kind.NIGHT}
T0 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)  # mardi 3 novembre 2026, 10 h à Paris


def frozen_at(moment: datetime):
    """Fige l'heure vue par bot/presence.py (datetime.now) à moment, quelle que soit l'heure du PC."""
    class Frozen(datetime):
        @classmethod
        def now(cls, tz):  # sans fuseau, l'heure dépendrait du PC : le module en donne toujours un
            return moment.astimezone(tz)
    return mock.patch("bot.presence.datetime", Frozen)


def make_manager(folder: Path, night=None, weights=None) -> PresenceManager:
    settings = SimpleNamespace(
        presence_weights=WEIGHTS if weights is None else weights,
        history_file=folder / "conversation_history.json",
        deezer_playlists=(),
        presence_night=night, presence_speed=1.0, timezone=PARIS,
    )
    return PresenceManager(SimpleNamespace(), SimpleNamespace(), settings)


def paris(*args) -> datetime:
    return datetime(*args, tzinfo=PARIS)


class IsNightTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def is_night(self, night, hour: int, minute: int = 0) -> bool:
        return make_manager(Path(self._tmp.name), night=night).is_night(paris(2026, 11, 3, hour, minute))

    def test_no_night(self):
        for hour in range(24):
            self.assertFalse(self.is_night(None, hour))

    def test_night_within_the_day(self):
        self.assertFalse(self.is_night((1, 7), 0, 59))
        self.assertTrue(self.is_night((1, 7), 1))  # heure de début : déjà la nuit
        self.assertTrue(self.is_night((1, 7), 4))
        self.assertTrue(self.is_night((1, 7), 6, 59))
        self.assertFalse(self.is_night((1, 7), 7))  # heure de fin : déjà le jour
        self.assertFalse(self.is_night((1, 7), 12))

    def test_night_across_midnight(self):
        self.assertFalse(self.is_night((23, 6), 22, 59))
        self.assertTrue(self.is_night((23, 6), 23))
        self.assertTrue(self.is_night((23, 6), 0))
        self.assertTrue(self.is_night((23, 6), 5, 59))
        self.assertFalse(self.is_night((23, 6), 6))
        self.assertFalse(self.is_night((23, 6), 12))


class NextHourTest(unittest.TestCase):
    def test_later_the_same_day(self):
        result = PresenceManager.next_hour(paris(2026, 11, 3, 10, 0), 14)
        self.assertEqual(result, datetime(2026, 11, 3, 13, 0, tzinfo=UTC))
        self.assertIs(result.tzinfo, UTC)

    def test_hour_already_passed(self):
        result = PresenceManager.next_hour(paris(2026, 11, 3, 10, 0), 6)
        self.assertEqual(result, datetime(2026, 11, 4, 5, 0, tzinfo=UTC))
        self.assertIs(result.tzinfo, UTC)

    def test_exact_hour_is_the_next_day(self):
        self.assertEqual(PresenceManager.next_hour(paris(2026, 11, 3, 6, 0), 6),
                         datetime(2026, 11, 4, 5, 0, tzinfo=UTC))

    def test_just_before_the_hour(self):
        self.assertEqual(PresenceManager.next_hour(paris(2026, 11, 3, 5, 59, 59), 6),
                         datetime(2026, 11, 3, 5, 0, tzinfo=UTC))

    def test_spring_forward(self):
        # Nuit du 28 au 29 mars 2026 : 2 h devient 3 h, 6 h du matin est à 4 h UTC (et non 5 h).
        self.assertEqual(PresenceManager.next_hour(paris(2026, 3, 28, 12, 0), 6),
                         datetime(2026, 3, 29, 4, 0, tzinfo=UTC))
        self.assertEqual(PresenceManager.next_hour(paris(2026, 3, 29, 1, 30), 6),
                         datetime(2026, 3, 29, 4, 0, tzinfo=UTC))

    def test_fall_back(self):
        # Nuit du 24 au 25 octobre 2026 : 3 h redevient 2 h, 6 h du matin est à 5 h UTC (et non 4 h).
        self.assertEqual(PresenceManager.next_hour(paris(2026, 10, 24, 12, 0), 6),
                         datetime(2026, 10, 25, 5, 0, tzinfo=UTC))
        self.assertEqual(PresenceManager.next_hour(paris(2026, 10, 25, 1, 0), 6),
                         datetime(2026, 10, 25, 5, 0, tzinfo=UTC))


class FormatDurationTest(unittest.TestCase):
    def test_less_than_a_minute(self):
        self.assertEqual(format_duration(0), "1 min")
        self.assertEqual(format_duration(20), "1 min")

    def test_minutes(self):
        self.assertEqual(format_duration(60), "1 min")
        self.assertEqual(format_duration(25 * 60), "25 min")
        self.assertEqual(format_duration(59 * 60), "59 min")

    def test_whole_hours(self):
        self.assertEqual(format_duration(3600), "1 h")
        self.assertEqual(format_duration(2 * 3600), "2 h")

    def test_hours_and_minutes(self):
        self.assertEqual(format_duration(3600 + 5 * 60), "1 h 05")
        self.assertEqual(format_duration(2 * 3600 + 30 * 60), "2 h 30")


class StatusDictTest(unittest.TestCase):
    def assert_round_trip(self, status: Status) -> None:
        data = json.loads(json.dumps(status.to_dict()))  # tel qu'écrit dans presence_state.json
        self.assertEqual(Status.from_dict(data), status)

    def test_every_kind(self):
        for kind in Kind:
            with self.subTest(kind=kind):
                self.assert_round_trip(Status(kind))
                self.assert_round_trip(Status(kind, title="Un titre"))

    def test_anime_episode(self):
        self.assert_round_trip(Status(Kind.ANIME, title="Frieren", episode=7))
        self.assert_round_trip(Status(Kind.ANIME, title="Frieren", episode=7, episodes=28))
        self.assert_round_trip(Status(Kind.ANIME, title="Saison en cours", episode=6, episodes=6, airing=True))
        self.assert_round_trip(Status(Kind.ANIME, title="Saison 2", episode=1, episodes=12, follows=True, sequel=True))

    def test_music_track(self):
        self.assert_round_trip(Status(Kind.MUSIC, track=Track("Clair de lune", "Debussy", 300)))

    def test_game_details(self):
        self.assert_round_trip(Status(Kind.GAME, title="Celeste", details="Un jeu de plateforme."))

    def test_empty_fields_left_out(self):
        self.assertEqual(Status(Kind.ONLINE).to_dict(), {"kind": "en_ligne"})


class DescribeAnimeTest(unittest.TestCase):
    """Rika sait où elle en est de la série : elle la regarde dans l'ordre depuis le premier épisode."""

    def describe(self, episode: int | None, episodes: int | None = 28, airing: bool = False) -> str:
        return Status(Kind.ANIME, title="Frieren", episode=episode, episodes=episodes, airing=airing).describe()

    def test_previous_episodes_seen(self):
        self.assertEqual(self.describe(8), "tu regardes l'épisode 8 sur 28 de l'anime « Frieren » "
                                           "(tu as déjà vu les 7 précédents)")
        self.assertIn("(tu commences la série)", self.describe(1))
        self.assertIn("(tu as déjà vu le premier)", self.describe(2))
        self.assertIn("tu regardes l'épisode 5 de l'anime", self.describe(5, episodes=None))  # total inconnu

    def test_next_season(self):
        status = Status(Kind.ANIME, title="Shingeki no Kyojin Season 2", episode=1, episodes=12, follows=True)
        self.assertIn("(tu commences cette saison, après avoir vu la précédente)", status.describe())
        status = Status(Kind.ANIME, title="Shingeki no Kyojin Season 2", episode=5, episodes=12, follows=True)
        self.assertIn("(tu as déjà vu les 4 précédents de cette saison)", status.describe())

    def test_movie_between_seasons(self):
        status = Status(Kind.ANIME, title="Kimetsu no Yaiba: Mugen Ressha-hen", follows=True, sequel=True)
        self.assertEqual(status.describe(), "tu regardes le film « Kimetsu no Yaiba: Mugen Ressha-hen », la suite de ce "
                                            "que tu as déjà vu")

    def test_last_episode(self):
        self.assertIn("(tu as déjà vu les 27 précédents, et c'est le dernier)", self.describe(28))
        self.assertIn("et c'est le dernier sorti pour l'instant", self.describe(6, episodes=6, airing=True))

    def test_movie(self):
        self.assertEqual(Status(Kind.ANIME, title="Kimi no Na wa.").describe(), "tu regardes l'anime « Kimi no Na wa. »")

    def test_last_of_the_series_said_once(self):
        with tempfile.TemporaryDirectory() as folder:
            manager = make_manager(Path(folder))
        manager.status_end = T0 + timedelta(minutes=24)
        with frozen_at(T0):
            manager.status = Status(Kind.ANIME, title="Frieren", episode=28, episodes=28)
            self.assertNotIn("que tu comptes regarder", manager.prompt_note())
            manager.status = Status(Kind.ANIME, title="Frieren", episode=12, episodes=28)
            self.assertIn("(le dernier épisode que tu comptes regarder)", manager.prompt_note())


class GameDetailsTest(unittest.IsolatedAsyncioTestCase):
    async def details(self, **fields):
        info = {"type": "game", "name": "Celeste", **fields}
        response = {"42": {"success": True, "data": info}}
        with mock.patch("bot.presence_sources.get_json", mock.AsyncMock(return_value=response)):
            return await PresenceSources.game_details(42)

    async def test_unreleased_game_rejected(self):
        self.assertIsNone(await self.details(release_date={"coming_soon": True, "date": "2027"}))

    async def test_released_game_kept(self):
        game = await self.details(release_date={"coming_soon": False, "date": "25 janv. 2018"})
        self.assertEqual(game.name, "Celeste")

    async def test_missing_release_date_counts_as_released(self):
        self.assertEqual((await self.details()).name, "Celeste")

    async def test_unexpected_response_is_a_source_error(self):
        # Steam répond parfois « null » (vérifié sur un identifiant invalide) : pas une fiche, mais pas un plantage.
        for response in (None, [], {"42": "erreur"}, {"42": {"success": True, "data": {"type": "game", "name": "Celeste",
                                                           "release_date": "2018"}}}):
            with self.subTest(response=response), \
                    mock.patch("bot.presence_sources.get_json", mock.AsyncMock(return_value=response)):
                with self.assertRaises(SourceError):
                    await PresenceSources.game_details(42)


class FetchAnimeTest(unittest.IsolatedAsyncioTestCase):
    """Seuls les épisodes déjà diffusés sont proposés, même quand AniList connaît le total prévu."""

    async def fetch(self, **fields) -> list:
        media = {"title": {"romaji": "Frieren"}, "duration": 24, **fields}
        response = {"data": {"Page": {"media": [media]}}}
        with mock.patch("bot.presence_sources.get_json", mock.AsyncMock(return_value=response)):
            return await PresenceSources.fetch_anime(None)

    async def test_finished_anime_keeps_all_its_episodes(self):
        anime = await self.fetch(status="FINISHED", episodes=28)
        self.assertEqual([a.episodes for a in anime], [28])

    async def test_airing_anime_marked_as_such(self):
        # Son dernier épisode sorti n'est pas la fin : Rika attend la suite.
        self.assertEqual([a.airing for a in await self.fetch(status="FINISHED", episodes=28)], [False])
        anime = await self.fetch(status="RELEASING", episodes=12, nextAiringEpisode={"episode": 7})
        self.assertEqual([a.airing for a in anime], [True])

    async def test_anilist_id_kept(self):
        # Pour retrouver la série sur AniList une fois sortie du top.
        self.assertEqual([a.anilist_id for a in await self.fetch(id=154587, status="FINISHED", episodes=28)], [154587])

    @staticmethod
    def related(relation: str, anilist_id: int, form: str, year: int | None, month: int | None = None) -> dict:
        """Lien d'AniList vers un autre anime (dates relevées sur AniList pour les exemples)."""
        return {"relationType": relation, "node": {"id": anilist_id, "format": form,
                                                   "startDate": {"year": year, "month": month, "day": None}}}

    async def season(self, form: str, year: int, month: int, *edges: dict):
        [anime] = await self.fetch(format=form, status="FINISHED", episodes=12, startDate={"year": year, "month": month},
                                   relations={"edges": list(edges)})
        return anime.follows, anime.next_season

    async def test_seasons_linked(self):
        # Shingeki no Kyojin Season 2 (2017) : suite de la saison 1 (2013), suivie de la Season 3 (2018).
        self.assertEqual(await self.season("TV", 2017, 4, self.related("PREQUEL", 16498, "TV", 2013, 4),
                                           self.related("SEQUEL", 99147, "TV", 2018, 7)), (True, 99147))

    async def test_prequel_released_later_is_not_a_season_before(self):
        # Jujutsu Kaisen (2020) a pour « précédent » le film Jujutsu Kaisen 0 (2021), One Piece (1999) un spin-off
        # en ONA (2024) : ce sont des premières saisons, qu'on peut commencer.
        self.assertEqual(await self.season("TV", 2020, 10, self.related("PREQUEL", 131573, "MOVIE", 2021, 12),
                                           self.related("SEQUEL", 145064, "TV", 2023, 7)), (False, 145064))
        self.assertEqual(await self.season("TV", 1999, 10, self.related("PREQUEL", 1, "ONA", 2024, 1)), (False, None))

    async def test_ovas_and_specials_are_not_seasons(self):
        # Histoires annexes, même sorties avant (l'OVA de Shingeki no Kyojin, un épisode spécial).
        for form in ("OVA", "SPECIAL"):
            with self.subTest(form=form):
                self.assertEqual(await self.season("TV", 2015, 1, self.related("PREQUEL", 1, form, 2014, 12),
                                                   self.related("SEQUEL", 2, form, 2016, 1)), (False, None))

    async def test_movie_between_seasons(self):
        # Kimetsu no Yaiba : saison 1 (2019), puis le film Mugen Ressha-hen (2020) plutôt que sa version TV (2021),
        # qui raconte la même chose ; le film mène à Yuukaku-hen (2021), qui le suit.
        self.assertEqual(await self.season("TV", 2019, 4, self.related("SEQUEL", 112151, "MOVIE", 2020, 10),
                                           self.related("SEQUEL", 129874, "TV", 2021, 10)), (False, 112151))
        self.assertEqual(await self.season("MOVIE", 2020, 10, self.related("PREQUEL", 101922, "TV", 2019, 4),
                                           self.related("SEQUEL", 142329, "TV", 2021, 12)), (True, 142329))
        self.assertEqual(await self.season("TV", 2021, 12, self.related("PREQUEL", 112151, "MOVIE", 2020, 10)),
                         (True, None))

    async def test_missing_dates(self):
        # Sans date : un précédent compte s'il s'agit d'une série, pas d'un film ; une suite datée passe d'abord.
        self.assertEqual(await self.season("TV", 2020, 1, self.related("PREQUEL", 1, "TV", None)), (True, None))
        self.assertEqual(await self.season("TV", 2020, 1, self.related("PREQUEL", 1, "MOVIE", None)), (False, None))
        self.assertEqual(await self.season("TV", 2020, 1, self.related("SEQUEL", 2, "TV", None),
                                           self.related("SEQUEL", 3, "TV", 2022, 1)), (False, 3))

    async def test_ona_seasons_linked_together(self):
        relations = {"edges": [{"relationType": "PREQUEL", "node": {"id": 1, "format": "ONA"}}]}
        [anime] = await self.fetch(format="ONA", status="FINISHED", episodes=12, relations=relations)
        self.assertTrue(anime.follows)

    async def test_series_checked_by_id(self):
        # Une requête par lot de 50 ; une série en pause sans date du prochain épisode n'est pas renvoyée.
        pages = [{"data": {"Page": {"media": [
                     {"id": 1, "title": {"romaji": "Finie"}, "status": "FINISHED", "episodes": 12, "duration": 24},
                     {"id": 2, "title": {"romaji": "En pause"}, "status": "HIATUS", "episodes": 24, "duration": 24}]}}},
                 {"data": {"Page": {"media": []}}}]
        get_json = mock.AsyncMock(side_effect=pages)
        with mock.patch("bot.presence_sources.get_json", get_json):
            anime = await PresenceSources.fetch_anime_by_ids(list(range(1, 61)))
        self.assertEqual(anime, [Anime("Finie", 12, 24, anilist_id=1)])
        batches = [call.kwargs["json"]["variables"]["ids"] for call in get_json.await_args_list]
        self.assertEqual(batches, [list(range(1, 51)), list(range(51, 61))])
        self.assertIn("id_in: $ids", get_json.await_args.kwargs["json"]["query"])

    async def test_airing_anime_counts_aired_episodes_even_with_known_total(self):
        anime = await self.fetch(status="RELEASING", episodes=12, nextAiringEpisode={"episode": 7})
        self.assertEqual([a.episodes for a in anime], [6])

    async def test_airing_anime_without_known_total(self):
        anime = await self.fetch(status="RELEASING", episodes=None, nextAiringEpisode={"episode": 7})
        self.assertEqual([a.episodes for a in anime], [6])

    async def test_unreleased_anime_left_out(self):
        self.assertEqual(await self.fetch(status="NOT_YET_RELEASED", episodes=12), [])
        self.assertEqual(await self.fetch(status="NOT_YET_RELEASED", episodes=12,
                                          nextAiringEpisode={"episode": 1}), [])

    async def test_movie_recognised_by_its_format(self):
        anime = await self.fetch(status="FINISHED", format="MOVIE", episodes=1)
        self.assertEqual([a.movie for a in anime], [True])
        anime = await self.fetch(status="FINISHED", format="MOVIE", episodes=3)  # film en trois parties
        self.assertEqual([a.movie for a in anime], [True])
        anime = await self.fetch(status="FINISHED", format="SPECIAL", episodes=1)  # épisode spécial unique
        self.assertEqual([a.movie for a in anime], [True])
        anime = await self.fetch(status="RELEASING", format="TV", episodes=12, nextAiringEpisode={"episode": 2})
        self.assertEqual([(a.episodes, a.movie) for a in anime], [(1, False)])

    async def test_airing_anime_with_unknown_aired_count_left_out(self):
        # En pause ou date du prochain épisode inconnue : impossible de savoir lesquels sont sortis.
        self.assertEqual(await self.fetch(status="RELEASING", episodes=12), [])
        self.assertEqual(await self.fetch(status="HIATUS", episodes=24), [])


class DrawAnimeTest(unittest.IsolatedAsyncioTestCase):
    """Un film s'affiche sans numéro d'épisode ; une série qui n'a qu'un épisode sorti garde le sien."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = make_manager(Path(self._tmp.name), weights={Kind.ANIME.value: 1})

    def tearDown(self):
        self._tmp.cleanup()

    async def draw(self, anime: Anime) -> list:
        self.manager.sources.anime = [anime]
        return [status for status, _ in await self.manager.draw()]

    async def test_movie_has_no_episode_number(self):
        self.assertEqual(await self.draw(Anime("Kimi no Na wa.", 1, 106, movie=True)),
                         [Status(Kind.ANIME, title="Kimi no Na wa.")])

    async def test_movie_in_several_parts_lasts_all_its_parts(self):
        self.manager.sources.anime = [Anime("Byousoku 5 Centimeter", 3, 21, movie=True)]
        program = await self.manager.draw()
        self.assertEqual(program, [(Status(Kind.ANIME, title="Byousoku 5 Centimeter"), 3 * 21 * 60)])

    async def test_summary_marks_the_current_episode(self):
        # Outil « mes_animes » : l'épisode du statut en cours y figure.
        self.manager.status = (await self.draw(Anime("Frieren", 28, 24)))[0]
        self.assertIn("Frieren : commencée (28 épisodes), aucun vu en entier ; en ce moment, tu regardes l'épisode 1",
                      self.manager.anime_summary().content)

    async def test_series_with_one_aired_episode_keeps_its_number(self):
        self.assertEqual(await self.draw(Anime("Nouvelle saison", 1, 24, airing=True)),
                         [Status(Kind.ANIME, title="Nouvelle saison", episode=1, episodes=1, airing=True)])


class SourcesCacheTest(unittest.TestCase):
    def test_old_cache_without_movie_field(self):
        # Fichier écrit avant que le format soit lu : un seul épisode y voulait dire « film ».
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "presence_sources.json"
            cache.write_text(json.dumps({"anime": [{"title": "Film", "episodes": 1, "duration": 100},
                                                   {"title": "Série", "episodes": 12, "duration": 24}]}),
                             encoding="utf-8")
            sources = PresenceSources(cache, ())
            sources.load_cache()
        self.assertEqual(sources.anime, [Anime("Film", 1, 100, movie=True), Anime("Série", 12, 24)])

    def test_damaged_anime_entry_ignored_with_a_warning(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "presence_sources.json"
            cache.write_text(json.dumps({"anime": ["Frieren"]}), encoding="utf-8")
            sources = PresenceSources(cache, ())
            with self.assertLogs("chatbot.presence", "WARNING"):
                sources.load_cache()
        self.assertEqual(sources.anime, [])

    def test_old_list_of_the_whole_steam_store_ignored(self):
        # Avant : toute la boutique Steam, sous « games ». Ces jeux inconnus ne doivent pas revenir.
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "presence_sources.json"
            cache.write_text(json.dumps({"games": [10, 20]}), encoding="utf-8")
            sources = PresenceSources(cache, ())
            sources.load_cache()
            self.assertEqual(sources.games, [])
            sources.games = [730, 570]
            sources.save_cache()
            sources = PresenceSources(cache, ())
            sources.load_cache()
        self.assertEqual(sources.games, [730, 570])


def steam_page(*appids: int) -> dict:
    """Page de la recherche Steam, telle que la boutique la renvoie : l'identifiant est dans l'adresse de l'image."""
    return {"desc": "", "items": [
        {"name": f"Jeu {appid}", "logo": f"https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/"
                                         f"{appid}/abc123/capsule_sm_120.jpg?t=1794333658"} for appid in appids]}


class SteamTopGamesTest(unittest.IsolatedAsyncioTestCase):
    """Les jeux du statut viennent des meilleures ventes de Steam en France, pas de toute la boutique."""

    async def fetch(self, pages: list[dict]) -> tuple[list[int], list[dict]]:
        calls = []

        async def fake_get_json(session, method, url, **kwargs):
            calls.append(kwargs["params"])
            return pages[len(calls) - 1]
        with mock.patch("bot.presence_sources.get_json", fake_get_json):
            return await PresenceSources.fetch_games(None), calls

    async def test_top_500_french_best_sellers(self):
        pages = [steam_page(*range(start + 1, start + 101)) for start in range(0, 700, 100)]
        games, calls = await self.fetch(pages)
        self.assertEqual(games, list(range(1, 501)))
        self.assertEqual(len(calls), 5)  # rien de demandé au-delà du 500e
        self.assertEqual({(c["filter"], c["cc"], c["category1"]) for c in calls}, {("topsellers", "fr", "998")})
        self.assertEqual([c["start"] for c in calls], ["0", "100", "200", "300", "400"])

    async def test_game_moved_between_two_pages_counted_once(self):
        games, _ = await self.fetch([steam_page(*range(1, 101)), steam_page(100, 200)])
        self.assertEqual(games, [*range(1, 101), 200])  # page incomplète : fin du classement

    async def test_unexpected_answer_is_an_error(self):
        # Erreur : la liste précédente est gardée (voir refresh).
        with self.assertRaises(SourceError):
            await self.fetch([{"success": 2}])


class MusicTest(unittest.IsolatedAsyncioTestCase):
    """Une playlist Deezer illisible n'empêche pas de lire les autres."""

    async def run_fetch(self, answers: dict) -> list[Track]:
        urls = {DEEZER_TRACKS_URL.format(p): a for p, a in answers.items()}

        async def fake_get_json(session, method, url, **kwargs):
            answer = urls[url]
            if isinstance(answer, Exception):
                raise answer
            return answer
        sources = PresenceSources(Path("inutilise.json"), deezer_playlists=tuple(answers))
        with mock.patch("bot.presence_sources.get_json", fake_get_json):
            return await sources.fetch_music(None)

    async def test_missing_playlist_is_skipped(self):
        track = {"id": 7, "title": "Titre", "artist": {"name": "Artiste"}, "duration": 200}
        answers = {1: {"data": [track]}, 2: {"error": {"message": "no data"}}, 3: SourceError("réponse HTTP 500")}
        with self.assertLogs("chatbot.presence", "WARNING") as logs:
            tracks = await self.run_fetch(answers)
        self.assertEqual(tracks, [Track("Titre", "Artiste", 200)])
        self.assertTrue(any("playlist 2" in line for line in logs.output))  # l'administrateur sait laquelle corriger
        self.assertTrue(any("playlist 3" in line for line in logs.output))

    async def test_malformed_playlist_is_skipped(self):
        track = {"id": 7, "title": "Titre", "artist": {"name": "Artiste"}, "duration": 200}
        malformed = {"data": [{"id": 8, "title": "Autre", "artist": None}]}
        with self.assertLogs("chatbot.presence", "WARNING"):
            tracks = await self.run_fetch({1: {"data": [track]}, 2: malformed, 3: [], 4: {"data": "page vide"}})
        self.assertEqual(tracks, [Track("Titre", "Artiste", 200)])

    async def test_all_playlists_failing_is_an_error(self):
        # Erreur : la liste précédente est gardée (voir refresh), qui l'écrit une seule fois dans le journal.
        # Pas de « Vérifier DEEZER_PLAYLISTS » : c'est Deezer qui est en panne, pas les numéros.
        with self.assertNoLogs("chatbot.presence", "WARNING"), self.assertRaises(SourceError):
            await self.run_fetch({1: {"error": {"message": "no data"}}, 2: SourceError("TimeoutError")})


class CheckAnimeTest(unittest.IsolatedAsyncioTestCase):
    """Chaque jour, les séries en diffusion sorties du top 500 sont vérifiées sur AniList."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = make_manager(Path(self._tmp.name))
        self.aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=101)
        self.manager.anime_history.start(self.aired)
        self.manager.anime_history.watched(self.aired.title, 6)

    def tearDown(self):
        self._tmp.cleanup()

    async def test_new_episodes_found(self):
        fetch = mock.AsyncMock(return_value=[Anime("Saison en cours", 8, 24, airing=True, anilist_id=101)])
        with mock.patch.object(PresenceSources, "fetch_anime_by_ids", fetch):
            await self.manager.check_anime()
        fetch.assert_awaited_once_with([101])
        self.assertEqual(self.manager.anime_history.in_progress([])[0].episodes, 8)

    async def test_anilist_down_changes_nothing(self):
        fetch = mock.AsyncMock(side_effect=SourceError("réponse HTTP 500"))
        with mock.patch.object(PresenceSources, "fetch_anime_by_ids", fetch), \
                self.assertLogs("chatbot.presence", "WARNING"):
            await self.manager.check_anime()
        self.assertEqual(self.manager.anime_history.series["Saison en cours"]["episodes"], 6)

    async def test_unexpected_answer_does_not_stop_the_status(self):
        fetch = mock.AsyncMock(side_effect=TypeError)
        with mock.patch.object(PresenceSources, "fetch_anime_by_ids", fetch), \
                self.assertLogs("chatbot.presence", "ERROR"):
            await self.manager.check_anime()  # ne lève rien : au démarrage, le statut doit continuer

    async def test_next_season_out_of_the_top_fetched(self):
        # Saison 1 finie, saison 2 hors du top : récupérée lors de la vérification quotidienne, puis en cours.
        first = Anime("Saison 1", 12, 24, anilist_id=201, next_season=202)
        self.manager.anime_history.start(first)
        self.manager.anime_history.watched(first.title, 12)
        second = Anime("Saison 2", 12, 24, anilist_id=202, follows=True)
        fetch = mock.AsyncMock(return_value=[Anime("Saison en cours", 6, 24, airing=True, anilist_id=101), second])
        with mock.patch.object(PresenceSources, "fetch_anime_by_ids", fetch), self.assertLogs("chatbot.presence", "INFO"):
            await self.manager.check_anime()
        fetch.assert_awaited_once_with([101, 202])
        self.assertIn(second, self.manager.anime_history.in_progress([]))

    async def test_next_season_in_the_top_linked_at_draw(self):
        first = Anime("Saison 1", 1, 24, anilist_id=201, next_season=202)
        self.manager.anime_history.start(first)
        self.manager.anime_history.watched(first.title, 1)
        second = Anime("Saison 2", 12, 24, anilist_id=202, follows=True)
        self.manager.sources.anime = [first, second]
        self.manager.weights = {Kind.ANIME: 1}
        with mock.patch("bot.anime_history.random.random", return_value=0.0), \
                mock.patch("bot.anime_history.random.choice", side_effect=lambda items: items[-1]):
            program = await self.manager.draw()
        self.assertEqual(program[0][0], Status(Kind.ANIME, title="Saison 2", episode=1, episodes=12, follows=True))

    async def test_nothing_to_check_no_request(self):
        self.manager.sources.anime = [self.aired]  # encore dans le top : ses infos y sont à jour
        fetch = mock.AsyncMock()
        with mock.patch.object(PresenceSources, "fetch_anime_by_ids", fetch):
            await self.manager.check_anime()
        fetch.assert_not_awaited()


class RefreshTest(unittest.IsolatedAsyncioTestCase):
    """Une source qui répond de façon inattendue ne fait pas perdre les autres, ni planter le démarrage du statut."""

    async def test_unexpected_answer_keeps_other_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = PresenceSources(Path(tmp) / "presence_sources.json", deezer_playlists=(1,))
            sources.music = [Track("Ancien titre", "Artiste", 180)]

            anime = [Anime("Frieren", 28, 24)]
            with mock.patch.object(PresenceSources, "fetch_music", mock.AsyncMock(side_effect=TypeError)), \
                    mock.patch.object(PresenceSources, "fetch_anime", mock.AsyncMock(return_value=anime)), \
                    mock.patch.object(PresenceSources, "fetch_games", mock.AsyncMock(return_value=[10, 20])), \
                    self.assertLogs("chatbot.presence", "ERROR"):
                await sources.refresh()
            self.assertEqual(sources.anime, anime)
            self.assertEqual(sources.music, [Track("Ancien titre", "Artiste", 180)])  # liste précédente gardée
            self.assertEqual(sources.games, [10, 20])
            self.assertTrue(sources.cache_file.exists())


class RestoreTest(unittest.IsolatedAsyncioTestCase):
    """presence_state.json relu au démarrage : le statut reprend là où il en serait."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.state_file = self.folder / "presence_state.json"

    def tearDown(self):
        self._tmp.cleanup()

    def save(self, status: Status, minutes: float, program=(), saved_at=T0, **options) -> None:
        """Enregistre status (pour minutes à partir de saved_at, puis program) comme le ferait le bot."""
        manager = make_manager(self.folder, **options)
        manager.status = status
        manager.step_end = saved_at + timedelta(minutes=minutes)
        manager.program = [(step, seconds) for step, seconds in program]
        manager.status_end = manager.step_end + timedelta(seconds=sum(seconds for _, seconds in program))
        with frozen_at(saved_at):
            manager.save()

    def restore(self, now: datetime, **options) -> PresenceManager:
        manager = make_manager(self.folder, **options)
        with frozen_at(now):
            manager.restore()
        return manager

    def assert_fresh_start(self, manager: PresenceManager) -> None:
        """Rien de repris : la boucle tirera un nouveau statut à sa première étape."""
        self.assertEqual(manager.status, Status(Kind.ONLINE))
        self.assertEqual(manager.program, [])
        self.assertEqual(manager.step_end, datetime.min.replace(tzinfo=UTC))
        self.assertIsNone(manager.status_end)

    def episodes(self, *numbers: int) -> list:
        return [(Status(Kind.ANIME, title="Frieren", episode=n), 24 * 60) for n in numbers]

    def test_anime_moves_on_by_the_episodes_missed(self):
        # Épisode 3 jusqu'à +10 min, puis 4 (+34), 5 (+58) et 6 (+82) : à +40, c'est l'épisode 5.
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5, 6))
        manager = self.restore(T0 + timedelta(minutes=40))
        self.assertEqual(manager.status, Status(Kind.ANIME, title="Frieren", episode=5))
        self.assertEqual(manager.program, self.episodes(6))
        self.assertEqual(manager.step_end, T0 + timedelta(minutes=58))
        self.assertEqual(manager.status_end, T0 + timedelta(minutes=82))

    def test_episodes_finished_during_the_restart_count_as_seen(self):
        history = AnimeHistory(self.folder / "anime_history.json")
        history.start(Anime("Frieren", 28, 24))
        history.watched("Frieren", 2)
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5, 6))
        self.restore(T0 + timedelta(minutes=40))  # épisodes 3 et 4 finis pendant l'arrêt, 5 en cours
        self.assertEqual(AnimeHistory(self.folder / "anime_history.json").seen("Frieren"), 4)

    def test_short_restart_keeps_the_current_step(self):
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5))
        manager = self.restore(T0 + timedelta(minutes=5))
        self.assertEqual(manager.status.episode, 3)
        self.assertEqual(manager.program, self.episodes(4, 5))
        self.assertEqual(manager.step_end, T0 + timedelta(minutes=10))

    def test_game_details_restored(self):
        game = Status(Kind.GAME, title="Celeste", details="Un jeu de plateforme.")
        self.save(game, 60)
        self.assertEqual(self.restore(T0 + timedelta(minutes=30)).status, game)

    def test_file_written_by_the_bot(self):
        # Format du fichier tel qu'enregistré en production (musique : un morceau par étape).
        track = {"title": "Clair de lune", "artist": "Debussy", "duration": 300}
        self.state_file.write_text(json.dumps({
            "saved_at": "2026-11-03T09:00:00+00:00",
            "status": {"kind": "musique", "track": track},
            "step_end": "2026-11-03T09:02:00+00:00",
            "status_end": "2026-11-03T09:12:00+00:00",
            "program": [[{"kind": "musique", "track": {**track, "title": "Rêverie"}}, 300.0],
                        [{"kind": "musique", "track": {**track, "title": "Arabesque"}}, 300.0]],
            "recent_custom": ["Je range ma chambre"],
            "recent_kinds": ["pensee", "musique"],
        }), encoding="utf-8")
        manager = self.restore(T0 + timedelta(minutes=4))
        self.assertEqual(manager.status, Status(Kind.MUSIC, track=Track("Rêverie", "Debussy", 300)))
        self.assertEqual([step.track.title for step, _ in manager.program], ["Arabesque"])
        self.assertEqual(manager.step_end, T0 + timedelta(minutes=7))
        self.assertEqual(list(manager.recent_custom), ["Je range ma chambre"])
        self.assertEqual(list(manager.recent_kinds), [Kind.THOUGHT, Kind.MUSIC])

    def test_finished_during_the_restart(self):
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5))
        self.assert_fresh_start(self.restore(T0 + timedelta(hours=2)))

    def test_finished_exactly_at_restart(self):
        self.save(self.episodes(3)[0][0], 10, self.episodes(4))
        self.assert_fresh_start(self.restore(T0 + timedelta(minutes=34)))

    def test_recent_lists_kept_even_when_the_status_is_over(self):
        manager = make_manager(self.folder)
        manager.status = Status(Kind.THOUGHT, title="Je range ma chambre")
        manager.step_end = T0 + timedelta(minutes=10)
        manager.recent_custom.append("Je range ma chambre")
        manager.recent_kinds.extend([Kind.MUSIC, Kind.THOUGHT])
        with frozen_at(T0):
            manager.save()
        restored = self.restore(T0 + timedelta(hours=1))
        self.assert_fresh_start(restored)
        self.assertEqual(list(restored.recent_custom), ["Je range ma chambre"])
        self.assertEqual(list(restored.recent_kinds), [Kind.MUSIC, Kind.THOUGHT])

    def test_cut_by_the_night(self):
        # Partie commencée à 1 h (Paris) pour 6 h : la nuit de 2 h à 6 h l'a interrompue.
        saved_at = paris(2026, 11, 3, 1, 0).astimezone(UTC)
        game = Status(Kind.GAME, title="Celeste")
        self.save(game, 6 * 60, saved_at=saved_at, night=(2, 6))
        self.assert_fresh_start(self.restore(paris(2026, 11, 3, 6, 10), night=(2, 6)))
        # Sans nuit, ou redémarré avant 2 h, la partie continue.
        self.assertEqual(self.restore(paris(2026, 11, 3, 6, 10), night=None).status, game)
        self.assertEqual(self.restore(paris(2026, 11, 3, 1, 30), night=(2, 6)).status, game)

    def test_night_saved(self):
        self.save(Status(Kind.NIGHT), 60)
        self.assert_fresh_start(self.restore(T0 + timedelta(minutes=10)))

    def test_kind_disabled_since(self):
        self.save(Status(Kind.GAME, title="Celeste"), 60)
        self.assert_fresh_start(self.restore(T0 + timedelta(minutes=10), weights={**WEIGHTS, "jeu": 0}))
        without_games = {name: weight for name, weight in WEIGHTS.items() if name != "jeu"}
        self.assert_fresh_start(self.restore(T0 + timedelta(minutes=10), weights=without_games))

    def test_missing_file(self):
        with self.assertNoLogs("chatbot.presence", "WARNING"):
            manager = self.restore(T0)
        self.assert_fresh_start(manager)

    def test_unreadable_file(self):
        self.save(Status(Kind.GAME, title="Celeste"), 60)
        valid = json.loads(self.state_file.read_text(encoding="utf-8"))
        contents = {
            "vide": "",
            "tronqué": json.dumps(valid)[:-15],
            "liste": "[]",
            "sans statut": json.dumps({**valid, "status": None}),
            "type inconnu": json.dumps({**valid, "status": {"kind": "volant"}}),
            "morceau incomplet": json.dumps({**valid, "status": {"kind": "musique", "track": {"title": "x"}}}),
            "date illisible": json.dumps({**valid, "step_end": "demain"}),
            "date en nombre": json.dumps({**valid, "saved_at": 12}),
            "durée illisible": json.dumps({**valid, "program": [[{"kind": "jeu"}, "longtemps"]]}),
            "programme mal formé": json.dumps({**valid, "program": 5}),
            "statuts récents mal formés": json.dumps({**valid, "recent_custom": 5}),
        }
        for name, text in contents.items():
            with self.subTest(name):
                self.state_file.write_text(text, encoding="utf-8")
                with self.assertLogs("chatbot.presence", "WARNING"):
                    manager = self.restore(T0 + timedelta(minutes=10))
                self.assertEqual(manager.status, Status(Kind.ONLINE))
                self.assertEqual(manager.program, [])

    def test_date_without_timezone(self):
        self.save(Status(Kind.GAME, title="Celeste"), 60)
        valid = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.state_file.write_text(json.dumps({**valid, "step_end": "2026-11-03T10:00:00"}), encoding="utf-8")
        with self.assertLogs("chatbot.presence", "WARNING"):
            manager = self.restore(T0 + timedelta(minutes=10))
        self.assertEqual(manager.status, Status(Kind.ONLINE))

    async def step(self, manager: PresenceManager, now: datetime) -> tuple[mock.AsyncMock, mock.AsyncMock]:
        """Une étape de la boucle, sans tirage au sort ni Discord : renvoie (draw, set_status)."""
        draw = mock.AsyncMock(return_value=[(Status(Kind.ONLINE), 600)])
        set_status = mock.AsyncMock()
        with mock.patch.object(manager, "draw", draw), mock.patch.object(manager, "set_status", set_status), \
                frozen_at(now):
            await manager._step()
        return draw, set_status

    async def test_loop_goes_on_with_the_restored_program(self):
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5))
        manager = self.restore(T0 + timedelta(minutes=20))  # épisode 4 jusqu'à +34
        draw, set_status = await self.step(manager, T0 + timedelta(minutes=20))
        draw.assert_not_called()
        set_status.assert_not_called()
        draw, set_status = await self.step(manager, T0 + timedelta(minutes=35))
        draw.assert_not_called()
        set_status.assert_awaited_once_with(Status(Kind.ANIME, title="Frieren", episode=5), False)

    async def test_episode_seen_only_when_it_ends(self):
        # Compté à la fin de l'épisode, pas avant ; abandonné avec /skip, il sera repris.
        AnimeHistory(self.folder / "anime_history.json").start(Anime("Frieren", 28, 24))
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5))
        manager = self.restore(T0 + timedelta(minutes=5))
        await self.step(manager, T0 + timedelta(minutes=5))
        self.assertEqual(manager.anime_history.seen("Frieren"), 0)
        await self.step(manager, T0 + timedelta(minutes=11))
        self.assertEqual(manager.anime_history.seen("Frieren"), 3)
        self.assertEqual(manager.anime_history.series["Frieren"]["last"], "2026-11-03")  # jour à Paris
        manager.bot = mock.Mock()
        draw = mock.AsyncMock(return_value=[(Status(Kind.ONLINE), 600)])
        with mock.patch.object(manager, "draw", draw), mock.patch.object(manager, "apply", mock.AsyncMock()), \
                mock.patch.object(manager, "save"), frozen_at(T0 + timedelta(minutes=20)):
            await manager.skip()  # pendant l'épisode 4
        self.assertEqual(manager.anime_history.seen("Frieren"), 3)

    async def test_loop_draws_after_a_finished_status(self):
        self.save(self.episodes(3)[0][0], 10)
        manager = self.restore(T0 + timedelta(hours=1))
        draw, set_status = await self.step(manager, T0 + timedelta(hours=1))
        draw.assert_awaited_once()
        set_status.assert_awaited_once_with(Status(Kind.ONLINE), False)  # fin normale, pas un /skip

    async def test_skip_marks_the_status_as_abandoned(self):
        # /skip pendant l'épisode 4 d'un programme qui va jusqu'au 5 : l'anime n'est pas fini, il est abandonné.
        self.save(self.episodes(3)[0][0], 10, self.episodes(4, 5))
        manager = self.restore(T0 + timedelta(minutes=20))
        draw = mock.AsyncMock(return_value=[(Status(Kind.ONLINE), 600)])
        manager.bot = mock.Mock()
        with mock.patch.object(manager, "draw", draw), mock.patch.object(manager, "apply", mock.AsyncMock()),                 mock.patch.object(manager, "save"), frozen_at(T0 + timedelta(minutes=20)):
            await manager.skip()
        manager.bot.dispatch.assert_called_once_with(
            "status_change", Status(Kind.ANIME, title="Frieren", episode=4), Status(Kind.ONLINE), True)


if __name__ == "__main__":
    unittest.main()
