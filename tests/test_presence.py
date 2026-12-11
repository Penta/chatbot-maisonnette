"""Tests du statut Discord (nuit, durées, reprise après un redémarrage). Lancer depuis la racine du projet : python -m unittest"""

import contextlib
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
from bot.presence_sources import (DEEZER_TRACKS_URL, MAX_UNIVERSE_REQUESTS, Anime, Pace, PresenceSources,
                                  SourceError, Track, Universe)

UTC = timezone.utc
PARIS = ZoneInfo("Europe/Paris")
# Tous les types de statut activés (la nuit n'est jamais tirée au sort : pas de poids).
WEIGHTS = {kind.value: 1 for kind in Kind if kind is not Kind.NIGHT}
T0 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)  # mardi 3 novembre 2026, 10 h à Paris


_no_pace = mock.patch("bot.presence_sources.ANILIST_PACE", Pace(0))


def setUpModule():
    # Requêtes AniList sans attente dans les tests (voir PaceTest pour l'espacement lui-même).
    _no_pace.start()


def tearDownModule():
    _no_pace.stop()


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
    # Claude, pour le tri des univers (voir MainStoryTest) : sans réponse par défaut, tout est gardé.
    claude = SimpleNamespace(main_story=mock.AsyncMock(return_value=None))
    return PresenceManager(SimpleNamespace(), claude, settings)


def universe(*candidates: Anime, linked=frozenset()) -> Universe:
    """Univers tel que PresenceSources.fetch_universe le rend, sans clip."""
    return Universe(list(candidates), [], set(linked), {a.anilist_id: f"- {a.anilist_id} : {a.title}" for a in candidates})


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
        self.assertIn("(tu commences cette saison, après avoir vu ce qui la précède)", status.describe())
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


def media(anilist_id: int, title: str, form: str, year: int, *edges: tuple[str, int], status: str = "FINISHED",
          episodes: int = 12) -> dict:
    """Anime tel qu'AniList le décrit, avec ses liens (relation, identifiant)."""
    return {"id": anilist_id, "title": {"romaji": title}, "format": form, "status": status, "episodes": episodes,
            "duration": 24, "startDate": {"year": year, "month": 1, "day": 1},
            "relations": {"edges": [{"relationType": relation, "node": {"id": other}} for relation, other in edges]}}


class UniverseTest(unittest.IsolatedAsyncioTestCase):
    """Univers d'un anime sur AniList : tout ce qui se suit, dans l'ordre de sortie, décrit pour le tri de Claude."""

    async def universe(self, start: int, *graph: dict, kept=frozenset(), skipped=frozenset()):
        """(titres des étapes possibles, titres des clips, étapes connues reliées) ; self.lines : lignes pour Claude,
        self.requests : identifiants demandés."""
        by_id = {m["id"]: m for m in graph}
        self.requests = []

        async def fetch_media(_session, ids):
            self.requests.append(list(ids))
            return [by_id[i] for i in ids if i in by_id]
        with mock.patch.object(PresenceSources, "fetch_media", fetch_media):
            found = await PresenceSources.fetch_universe(start, set(kept), set(skipped))
        self.lines = found.lines
        return [a.title for a in found.candidates], [a.title for a in found.clips], found.linked

    async def test_starts_from_any_step_in_release_order(self):
        # Shingeki no Kyojin, tiré par sa saison 3 : l'univers commence par la saison 1. Une requête par niveau.
        steps, clips, _ = await self.universe(
            3, media(1, "S1", "TV", 2013, ("SEQUEL", 2)), media(2, "S2", "TV", 2017, ("PREQUEL", 1), ("SEQUEL", 3)),
            media(3, "S3", "TV", 2018, ("PREQUEL", 2)))
        self.assertEqual((steps, clips), (["S1", "S2", "S3"], []))
        self.assertEqual(self.requests, [[3], [2], [1]])

    async def test_every_possible_step_described_with_its_links(self):
        # Kimetsu no Yaiba (liens réels d'AniList) : le film et sa version TV sont tous deux proposés à Claude, avec
        # le lien qui dit qu'ils racontent la même chose. C'est lui qui écarte le doublon (voir MainStoryTest).
        steps, _, _ = await self.universe(
            101922,
            media(101922, "Kimetsu no Yaiba", "TV", 2019, ("SEQUEL", 112151), ("SEQUEL", 129874), ("SOURCE", 87216),
                  episodes=26),
            media(112151, "Mugen Ressha-hen", "MOVIE", 2020, ("PREQUEL", 101922), ("ALTERNATIVE", 129874),
                  ("SEQUEL", 142329), episodes=1),
            media(129874, "Mugen Ressha-hen (TV)", "TV", 2021, ("PREQUEL", 101922), ("ALTERNATIVE", 112151),
                  ("SEQUEL", 142329), episodes=7),
            media(142329, "Yuukaku-hen", "TV", 2022, ("PREQUEL", 112151), ("PREQUEL", 129874), episodes=11))
        self.assertEqual(steps, ["Kimetsu no Yaiba", "Mugen Ressha-hen", "Mugen Ressha-hen (TV)", "Yuukaku-hen"])
        self.assertEqual(self.lines[112151], "- 112151 : Mugen Ressha-hen (MOVIE, 2020-01, film) ; liens : "
                                             "PREQUEL 101922, ALTERNATIVE 129874, SEQUEL 142329")
        # Le manga (SOURCE), absent de la liste, n'est pas cité.
        self.assertEqual(self.lines[101922], "- 101922 : Kimetsu no Yaiba (TV, 2019-01, 26 épisodes) ; liens : "
                                             "SEQUEL 112151, SEQUEL 129874")

    async def test_ova_on_the_main_story_listed(self):
        # Zoku Owarimonogatari : une OVA reliée comme suite est une étape possible, à son tour de sortie.
        steps, clips, _ = await self.universe(
            2, media(1, "S1", "TV", 2018, ("SEQUEL", 5)), media(5, "OVA", "OVA", 2019, ("PREQUEL", 1), ("SEQUEL", 2)),
            media(2, "S2", "TV", 2021, ("PREQUEL", 5)))
        self.assertEqual((steps, clips), (["S1", "OVA", "S2"], []))

    async def test_special_ending_listed(self):
        # Shingeki no Kyojin : sa fin, The Final Season - Kanketsu-hen, est un épisode spécial relié comme suite.
        steps, _, _ = await self.universe(
            1, media(1, "The Final Season Part 2", "TV", 2022, ("SEQUEL", 2)),
            media(2, "Kanketsu-hen", "SPECIAL", 2023, ("PREQUEL", 1), episodes=2))
        self.assertEqual(steps, ["The Final Season Part 2", "Kanketsu-hen"])
        self.assertEqual(self.lines[2], "- 2 : Kanketsu-hen (SPECIAL, 2023-01, 2 épisodes) ; liens : PREQUEL 1")

    async def test_anime_without_format_yet_is_a_possible_step(self):
        # Une suite sortie avant qu'AniList ne renseigne son format (vide pour bien des suites annoncées) : une étape
        # possible, pas un clip écarté pour toujours.
        steps, clips, _ = await self.universe(
            1, media(1, "S1", "TV", 2020, ("SEQUEL", 2)), media(2, "S2", None, 2026, ("PREQUEL", 1)))
        self.assertEqual((steps, clips), (["S1", "S2"], []))
        self.assertTrue(self.lines[2].startswith("- 2 : S2 (format inconnu, 2026-01, 12 épisodes)"))

    async def test_music_video_links_seasons_without_being_a_step(self):
        # Un clip musical relie parfois deux saisons sans être regardé. Écarté d'office : retenu comme tel, la
        # vérification quotidienne ne le prend pas chaque jour pour une suite inconnue.
        steps, clips, _ = await self.universe(
            2, media(1, "S1", "TV", 2018, ("SEQUEL", 5)),
            media(5, "Clip", "MUSIC", 2019, ("PREQUEL", 1), ("SEQUEL", 2), episodes=1),
            media(2, "S2", "TV", 2021, ("PREQUEL", 5)))
        self.assertEqual((steps, clips), (["S1", "S2"], ["Clip"]))

    async def test_prequel_released_later_listed_at_its_release(self):
        # Jujutsu Kaisen 0 (2021) raconte l'avant de la saison 1 (2020) : regardé à son tour de sortie.
        steps, _, _ = await self.universe(
            1, media(1, "JJK", "TV", 2020, ("PREQUEL", 2), ("SEQUEL", 3)),
            media(2, "JJK 0", "MOVIE", 2021, ("SEQUEL", 1), episodes=1), media(3, "JJK 2", "TV", 2023, ("PREQUEL", 1)))
        self.assertEqual(steps, ["JJK", "JJK 0", "JJK 2"])

    async def test_spin_offs_and_side_stories_not_followed(self):
        steps, _, _ = await self.universe(
            1, media(1, "Conan", "TV", 1996, ("SIDE_STORY", 2), ("SPIN_OFF", 3), ("SUMMARY", 4)))
        self.assertEqual(steps, ["Conan"])
        self.assertEqual(self.requests, [[1]])

    async def test_unreleased_step_left_out(self):
        steps, _, _ = await self.universe(
            1, media(1, "S1", "TV", 2020, ("SEQUEL", 2)), media(2, "S2", "TV", 2027, ("PREQUEL", 1),
                                                              status="NOT_YET_RELEASED"))
        self.assertEqual(steps, ["S1"])

    async def test_known_animes_not_fetched_again(self):
        # Une saison 4 sortie depuis : l'univers connu n'est pas relu, elle s'y rattache par la saison 3. Ses liens
        # vers ce qui est déjà trié restent dans sa ligne : Claude en connaît la liste (voir MainStoryTest).
        steps, _, linked = await self.universe(4, media(4, "S4", "TV", 2026, ("PREQUEL", 3), ("PREQUEL", 9)),
                                               kept={3}, skipped={9})
        self.assertEqual((steps, linked), (["S4"], {3, 9}))
        self.assertEqual(self.requests, [[4]])
        self.assertTrue(self.lines[4].endswith("liens : PREQUEL 3, PREQUEL 9"))

    async def test_request_limit(self):
        chain = [media(i, f"S{i}", "TV", 2000 + i, ("PREQUEL", i - 1)) for i in range(1, 30)]
        await self.universe(29, *chain)
        self.assertEqual(len(self.requests), MAX_UNIVERSE_REQUESTS)

    async def test_skipped_neighbour_links_the_universe(self):
        # Une suite reliée seulement à un récap écarté : rattachée à son univers par lui.
        steps, _, linked = await self.universe(4, media(4, "S2", "TV", 2026, ("PREQUEL", 9)), kept={3}, skipped={9})
        self.assertEqual((steps, linked), (["S2"], {9}))
        self.assertEqual(self.requests, [[4]])

    async def test_written_works_not_followed(self):
        # Sa suite en manga n'est pas un anime : jamais demandée à AniList.
        m = media(1, "S1", "TV", 2020)
        m["relations"]["edges"].append({"relationType": "SEQUEL", "node": {"id": 50, "format": "MANGA"}})
        steps, _, _ = await self.universe(1, m)
        self.assertEqual((steps, self.requests), (["S1"], [[1]]))

    async def test_links_of_followed_animes(self):
        graph = [media(1, "S1", "TV", 2020, ("SEQUEL", 2), ("ALTERNATIVE", 7), ("SIDE_STORY", 8))]

        async def fetch_media(_session, ids):
            return graph
        with mock.patch.object(PresenceSources, "fetch_media", fetch_media):
            self.assertEqual(await PresenceSources.fetch_links([1]), {2})


class MainStoryTest(unittest.IsolatedAsyncioTestCase):
    """Claude garde l'histoire principale d'un univers ; AniList ne dit pas ce qui est un résumé ou un remontage."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = make_manager(Path(self._tmp.name))
        self.history = self.manager.anime_history
        # Gundam : la série, un film de montage tiré d'elle, puis Z Gundam.
        self.gundam = [Anime("Gundam", 43, 24, anilist_id=80, released=(1979, 4, 7)),
                       Anime("Gundam I", 1, 137, movie=True, anilist_id=81, released=(1981, 3, 14)),
                       Anime("Z Gundam", 50, 24, anilist_id=85, released=(1985, 3, 2))]

    def tearDown(self):
        self._tmp.cleanup()

    async def add(self, found: Universe, answer) -> str | None:
        self.manager.claude.main_story = mock.AsyncMock(return_value=answer)
        with mock.patch.object(PresenceSources, "fetch_universe", mock.AsyncMock(return_value=found)):
            return await self.manager.add_universe(found.candidates[0].anilist_id if found.candidates else 1)

    async def test_claude_drops_recaps_and_remakes(self):
        with self.assertLogs("chatbot.presence", "INFO") as logs:
            key = await self.add(universe(*self.gundam), [80, 85])
        self.assertEqual(self.history.universes(), {key: ["Gundam", "Z Gundam"]})
        self.assertTrue(self.history.series["Gundam I"]["skip"])  # retenu : plus jamais tiré
        self.assertIn("écarté(s) par Claude (résumés, remontages…) : Gundam I", "\n".join(logs.output))
        lines, known = self.manager.claude.main_story.await_args.args
        self.assertEqual(lines, ["- 80 : Gundam", "- 81 : Gundam I", "- 85 : Z Gundam"])
        self.assertEqual(known, [])

    async def test_identifier_outside_the_list_ignored(self):
        key = await self.add(universe(*self.gundam), [80, 85, 999])
        self.assertEqual(self.history.universes()[key], ["Gundam", "Z Gundam"])

    async def test_claude_unavailable_keeps_everything_in_release_order(self):
        key = await self.add(universe(*self.gundam), None)
        self.assertEqual(self.history.universes()[key], ["Gundam", "Gundam I", "Z Gundam"])

    async def test_everything_dropped_from_a_new_universe_is_a_wrong_answer(self):
        with self.assertLogs("chatbot.presence", "WARNING"):
            key = await self.add(universe(*self.gundam), [])
        self.assertEqual(self.history.universes()[key], ["Gundam", "Gundam I", "Z Gundam"])

    async def test_single_new_anime_not_sorted(self):
        await self.add(universe(self.gundam[0]), [])
        self.manager.claude.main_story.assert_not_awaited()
        self.assertEqual(self.history.universes(), {"Gundam": ["Gundam"]})

    async def test_growing_universe_sorted_with_what_is_known(self):
        # Un nouveau film de montage relié à un univers connu : Claude sait ce qui est déjà gardé ou écarté, et
        # peut l'écarter même s'il est seul.
        self.history.add_universe([self.gundam[0], self.gundam[2]], [self.gundam[1]])
        recap = Anime("Gundam: Cucuruz Doan", 1, 110, movie=True, anilist_id=90, released=(2022, 6, 3))
        await self.add(universe(recap, linked={80}), [])
        _, known = self.manager.claude.main_story.await_args.args
        self.assertEqual(known, ["- 80 : Gundam (1979) : gardé", "- 81 : Gundam I (1981) : écarté",
                                 "- 85 : Z Gundam (1985) : gardé"])
        self.assertTrue(self.history.series[recap.title]["skip"])
        self.assertEqual(self.history.universes()["Gundam"], ["Gundam", "Z Gundam"])

    async def test_renamed_step_not_added_again(self):
        # AniList a changé le titre d'une étape déjà vue : le top la donne sous son nouveau titre, mais c'est le même
        # anime (même identifiant). Ni nouvel appel à Claude, ni seconde étape à revoir depuis l'épisode 1.
        self.history.add_universe(self.gundam[:1])
        self.history.watched("Gundam", 43)
        renamed = Anime("Mobile Suit Gundam", 43, 24, anilist_id=80, released=(1979, 4, 7))
        key = await self.add(universe(renamed, linked={80}), [80])
        self.manager.claude.main_story.assert_not_awaited()
        self.assertEqual(self.history.universes(), {key: ["Gundam"]})

    async def test_step_drawn_alone_not_sorted_again(self):
        # Tiré seul quand AniList ne répondait pas, puis décrit : il est déjà regardé, Claude le sait.
        self.history.add_universe([self.gundam[2]], discovered=False)
        with self.assertLogs("chatbot.presence", "INFO") as logs:
            await self.add(universe(self.gundam[2], self.gundam[0], self.gundam[1]), [80])
        lines, known = self.manager.claude.main_story.await_args.args
        self.assertEqual(lines, ["- 80 : Gundam", "- 81 : Gundam I"])
        self.assertEqual(known, ["- 85 : Z Gundam (1985) : gardé"])
        self.assertNotIn("Z Gundam", " ".join(line for line in logs.output if "écarté" in line))
        self.assertEqual(self.history.universes()["Z Gundam"], ["Gundam", "Z Gundam"])


class PaceTest(unittest.IsolatedAsyncioTestCase):
    async def test_requests_spaced(self):
        # Trois requêtes demandées en même temps : la première part tout de suite, les suivantes à leur tour. Plus de
        # 30 d'affilée par minute, AniList refuserait la suite (la vérification quotidienne s'arrêtait là).
        pace = Pace(2.1)
        sleep = mock.AsyncMock()
        with mock.patch("bot.presence_sources.time.monotonic", return_value=100.0), \
                mock.patch("bot.presence_sources.asyncio.sleep", sleep):
            for _ in range(3):
                await pace.wait()
        self.assertEqual([round(call.args[0], 6) for call in sleep.await_args_list], [2.1, 4.2])

    async def test_no_wait_after_a_pause(self):
        pace = Pace(2.1)
        sleep = mock.AsyncMock()
        with mock.patch("bot.presence_sources.asyncio.sleep", sleep), \
                mock.patch("bot.presence_sources.time.monotonic", side_effect=[100.0, 200.0]):
            await pace.wait()
            await pace.wait()
        sleep.assert_not_awaited()


class DrawAnimeTest(unittest.IsolatedAsyncioTestCase):
    """Un film s'affiche sans numéro d'épisode ; une série qui n'a qu'un épisode sorti garde le sien."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = make_manager(Path(self._tmp.name), weights={Kind.ANIME.value: 1})

    def tearDown(self):
        self._tmp.cleanup()

    async def draw(self, *anime: Anime) -> list:
        self.manager.sources.anime = list(anime)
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

    async def test_new_universe_starts_at_its_first_step(self):
        # Tiré par sa saison 3 : découvert sur AniList, l'univers commence par la saison 1.
        seasons = [Anime(f"Saison {i}", 12, 24, anilist_id=i, released=(2010 + i, 1, 1)) for i in (1, 2, 3)]
        fetch = mock.AsyncMock(return_value=universe(*seasons))
        with mock.patch.object(PresenceSources, "fetch_universe", fetch):
            program = await self.draw(seasons[2])
        fetch.assert_awaited_once_with(3, set(), set())
        self.assertEqual(program[0], Status(Kind.ANIME, title="Saison 1", episode=1, episodes=12, sequel=True))
        self.assertEqual(self.manager.anime_history.position("Saison 3"), (2, 3))

    async def test_anilist_down_continues_a_universe_in_progress(self):
        frieren = Anime("Frieren", 28, 24, anilist_id=10)
        self.manager.anime_history.add_universe([frieren])
        self.manager.anime_history.watched("Frieren", 3)
        fetch = mock.AsyncMock(side_effect=SourceError("réponse HTTP 429"))
        with mock.patch.object(PresenceSources, "fetch_universe", fetch), \
                mock.patch("bot.anime_history.random.random", return_value=0.99), \
                self.assertLogs("chatbot.presence", "WARNING"):
            program = await self.draw(Anime("Saison 3", 12, 24, anilist_id=3), frieren)
        self.assertEqual((program[0].title, program[0].episode), ("Frieren", 4))
        self.assertNotIn("Saison 3", self.manager.anime_history.series)  # retiré plus tard, AniList joignable

    async def test_anilist_down_starts_it_alone_described_later(self):
        fetch = mock.AsyncMock(side_effect=SourceError("réponse HTTP 429"))
        with mock.patch.object(PresenceSources, "fetch_universe", fetch), \
                self.assertLogs("chatbot.presence", "WARNING"):
            program = await self.draw(Anime("Saison 3", 12, 24, anilist_id=3))
        self.assertEqual((program[0].title, program[0].episode), ("Saison 3", 1))
        self.assertEqual(self.manager.anime_history.to_discover(), [3])

    async def test_music_video_drawn_skipped_and_universe_started(self):
        # Un clip musical du top n'est pas une étape : son univers commence, et il n'est plus tiré.
        season = Anime("Saison 1", 12, 24, anilist_id=1, released=(2018, 1, 1))
        clip = Anime("Clip", 1, 4, anilist_id=5)
        fetch = mock.AsyncMock(return_value=Universe([season], [clip], set(), {1: "- 1 : Saison 1"}))
        with mock.patch.object(PresenceSources, "fetch_universe", fetch):
            program = await self.draw(clip)
        self.assertEqual(program[0].title, "Saison 1")
        self.assertTrue(self.manager.anime_history.series["Clip"]["skip"])

    async def test_drawn_anime_unreadable_on_anilist_not_skipped(self):
        # Saison 3 tirée du top, mais illisible sur AniList au moment de la découverte (diffusion qui vient de finir,
        # encore « en cours » sans prochain épisode) : l'univers commence par la saison 1, et la saison 3 n'est pas
        # écartée pour autant. Elle le restait sinon pour toujours, et Rika la sautait.
        seasons = [Anime(f"Saison {i}", 12, 24, anilist_id=i, released=(2010 + i, 1, 1)) for i in (1, 2, 3)]
        fetch = mock.AsyncMock(return_value=universe(*seasons[:2]))
        with mock.patch.object(PresenceSources, "fetch_universe", fetch):
            program = await self.draw(seasons[2])
        self.assertEqual(program[0].title, "Saison 1")
        self.assertNotIn("Saison 3", self.manager.anime_history.series)  # retrouvée plus tard par ses liens

    async def test_skipped_anime_never_started(self):
        # Trois tirages de suite tombent sur des récaps d'un univers déjà fini, que Claude écarte : le dernier n'est
        # pas lancé pour autant (un écarté n'avance jamais), un autre anime du top l'est : un nouveau, pas celui déjà vu
        # que le top donne sous un nouveau titre.
        finished = Anime("Fini", 12, 24, anilist_id=100, released=(2010, 1, 1))
        self.manager.anime_history.add_universe([finished])
        self.manager.anime_history.watched("Fini", 12)
        recaps = [Anime(f"Récap {i}", 1, 90, movie=True, anilist_id=i, released=(2020, i, 1)) for i in (1, 2, 3)]
        renamed = Anime("Fini, renommé", 12, 24, anilist_id=100, released=(2010, 1, 1))
        fresh = Anime("Frieren", 28, 24)

        async def fetch(anilist_id, kept, skipped):
            return universe(recaps[anilist_id - 1], linked={100})
        self.manager.claude.main_story = mock.AsyncMock(return_value=[])
        with mock.patch.object(PresenceSources, "fetch_universe", mock.AsyncMock(side_effect=fetch)), \
                mock.patch("bot.anime_history.random.choice", lambda seq: seq[0]), \
                self.assertLogs("chatbot.presence", "INFO"):
            program = await self.draw(*recaps, renamed, fresh)
        self.assertEqual((program[0].title, program[0].episode), ("Frieren", 1))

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
    """Chaque jour : séries en diffusion sorties du top, univers pas encore décrits, suites sorties depuis."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = make_manager(Path(self._tmp.name))
        self.history = self.manager.anime_history
        self.aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=101, released=(2026, 10, 1))
        self.history.add_universe([self.aired])
        for episode in range(1, 7):
            self.history.watched(self.aired.title, episode)

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def released(*animes: Anime) -> mock.AsyncMock:
        """fetch_anime_by_ids qui ne trouve que ces animes (les autres : pas encore sortis)."""
        return mock.AsyncMock(side_effect=lambda ids: [a for a in animes if a.anilist_id in ids])

    def patched(self, **fakes):
        """PresenceSources sans réseau : fetch_anime_by_ids, fetch_links, fetch_universe remplacés (vides par défaut)."""
        defaults = {"fetch_anime_by_ids": mock.AsyncMock(return_value=[]),
                    "fetch_links": mock.AsyncMock(return_value=set()),
                    "fetch_universe": mock.AsyncMock(return_value=universe())}
        self.fakes = {**defaults, **fakes}
        stack = contextlib.ExitStack()
        for name, fake in self.fakes.items():
            stack.enter_context(mock.patch.object(PresenceSources, name, fake))
        return stack

    async def test_new_episodes_found(self):
        more = Anime("Saison en cours", 8, 24, airing=True, anilist_id=101, released=(2026, 10, 1))
        with self.patched(fetch_anime_by_ids=mock.AsyncMock(return_value=[more])):
            await self.manager.check_anime()
        self.fakes["fetch_anime_by_ids"].assert_awaited_once_with([101])
        self.assertEqual(self.history.ongoing([]), [(more, 7)])

    async def test_sequel_released_since_joins_its_universe(self):
        sequel = Anime("Saison suivante", 12, 24, anilist_id=102, released=(2027, 1, 1))
        with self.patched(fetch_links=mock.AsyncMock(return_value={101, 102}),
                          fetch_anime_by_ids=self.released(sequel),
                          fetch_universe=mock.AsyncMock(return_value=universe(sequel, linked={101}))), \
                self.assertLogs("chatbot.presence", "INFO"):
            await self.manager.check_anime()
        self.fakes["fetch_links"].assert_awaited_once_with([101])
        self.fakes["fetch_universe"].assert_awaited_once_with(102, {101}, set())
        self.assertEqual(self.history.universes(), {"Saison en cours": ["Saison en cours", "Saison suivante"]})

    async def test_sequel_of_an_earlier_step_found(self):
        # Jujutsu Kaisen : la saison 2 est reliée à la saison 1, pas au film 0 sorti entre les deux. Toutes les étapes
        # sont revues, pas seulement la dernière.
        season, film = (Anime("JJK", 24, 24, anilist_id=1, released=(2020, 10, 3)),
                        Anime("JJK 0", 1, 105, movie=True, anilist_id=2, released=(2021, 12, 24)))
        self.history.add_universe([season, film])
        sequel = Anime("JJK 2", 23, 24, anilist_id=3, released=(2023, 7, 6))

        async def links(ids):
            return {3} if 1 in ids else set()
        with self.patched(fetch_links=mock.AsyncMock(side_effect=links), fetch_anime_by_ids=self.released(sequel),
                          fetch_universe=mock.AsyncMock(return_value=universe(sequel, linked={1}))), \
                self.assertLogs("chatbot.presence", "INFO"):
            await self.manager.check_anime()
        self.assertEqual(self.history.universes()["JJK"], ["JJK", "JJK 0", "JJK 2"])

    async def test_universe_added_once_for_several_new_links(self):
        # Deux nouveautés du même univers : la première l'ajoute en entier, la seconde n'est pas redemandée.
        new = [Anime(f"Nouveau {i}", 12, 24, anilist_id=i, released=(2027, i, 1)) for i in (201, 202)]
        with self.patched(fetch_links=mock.AsyncMock(return_value={201, 202}), fetch_anime_by_ids=self.released(*new),
                          fetch_universe=mock.AsyncMock(return_value=universe(*new, linked={101}))), \
                self.assertLogs("chatbot.presence", "INFO"):
            await self.manager.check_anime()
        self.fakes["fetch_universe"].assert_awaited_once()

    async def test_announced_sequels_not_discovered(self):
        # Suites annoncées, pas encore sorties : lues avec les autres en une requête, sans découvrir leur univers
        # (chacune coûtait sinon des requêtes chaque jour jusqu'à sa sortie).
        sequel = Anime("Saison suivante", 12, 24, anilist_id=102, released=(2027, 1, 1))
        with self.patched(fetch_links=mock.AsyncMock(return_value={102, 103, 104}),
                          fetch_anime_by_ids=self.released(sequel),
                          fetch_universe=mock.AsyncMock(return_value=universe(sequel, linked={101}))), \
                self.assertLogs("chatbot.presence", "INFO"):
            await self.manager.check_anime()
        self.fakes["fetch_anime_by_ids"].assert_awaited_with([102, 103, 104])
        self.fakes["fetch_universe"].assert_awaited_once_with(102, {101}, set())

    async def test_universe_undescribed_at_draw_discovered(self):
        # AniList injoignable au tirage de la saison 3 : l'univers est découvert, saisons d'avant comprises.
        seasons = [Anime(f"S{i}", 12, 24, anilist_id=i, released=(2010 + i, 1, 1)) for i in (1, 2, 3)]
        self.history.add_universe([seasons[2]], discovered=False)
        with self.patched(fetch_universe=mock.AsyncMock(return_value=universe(*seasons))):
            await self.manager.check_anime()
        self.assertEqual(self.history.next_step("S3", []), (seasons[0], 1))
        self.assertEqual(self.history.to_discover(), [])

    async def test_anilist_down_changes_nothing(self):
        with self.patched(fetch_links=mock.AsyncMock(side_effect=SourceError("réponse HTTP 500"))), \
                self.assertLogs("chatbot.presence", "WARNING"):
            await self.manager.check_anime()
        self.assertEqual(self.history.universes(), {"Saison en cours": ["Saison en cours"]})

    async def test_unexpected_answer_does_not_stop_the_status(self):
        with self.patched(fetch_links=mock.AsyncMock(side_effect=TypeError)), \
                self.assertLogs("chatbot.presence", "ERROR"):
            await self.manager.check_anime()  # ne lève rien : au démarrage, le statut doit continuer

    async def test_nothing_to_check_no_request(self):
        self.history.series.clear()
        with self.patched():
            await self.manager.check_anime()
        for fake in self.fakes.values():
            fake.assert_not_awaited()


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
        history.add_universe([Anime("Frieren", 28, 24)])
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
        AnimeHistory(self.folder / "anime_history.json").add_universe([Anime("Frieren", 28, 24)])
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
