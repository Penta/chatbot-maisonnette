"""Tests de l'historique des animes du statut Discord. Lancer depuis la racine du projet : python -m unittest"""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from bot.anime_history import LONG_SERIES, MAX_IN_PROGRESS, SHOWN_FINISHED, AnimeHistory
from bot.presence_sources import Anime

FRIEREN = Anime("Frieren", 28, 24, anilist_id=10, released=(2023, 9, 29))
DANDADAN = Anime("Dandadan", 12, 24, anilist_id=11, released=(2024, 10, 4))
ONE_PIECE = Anime("One Piece", 1100, 24, airing=True, anilist_id=21, released=(1999, 10, 20))
NARUTO = Anime("Naruto", 220, 23, anilist_id=20, released=(2002, 10, 3))
MOVIE = Anime("Kimi no Na wa.", 1, 106, movie=True, anilist_id=12, released=(2016, 8, 26))
# Un univers : saison 1, film entre deux saisons, saison 2 (Kimetsu no Yaiba).
SEASON_1 = Anime("Kimetsu no Yaiba", 26, 24, anilist_id=101922, released=(2019, 4, 6))
FILM = Anime("Kimetsu no Yaiba: Mugen Ressha-hen", 1, 117, movie=True, anilist_id=112151, released=(2020, 10, 16))
SEASON_2 = Anime("Kimetsu no Yaiba: Yuukaku-hen", 11, 24, anilist_id=142329, released=(2021, 12, 5))
KIMETSU = [SEASON_1, FILM, SEASON_2]


class HistoryTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "anime_history.json"
        self.history = AnimeHistory(self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def watch(self, anime: Anime, *episodes: int, day: date | None = None) -> None:
        """Ajoute l'anime seul (s'il n'est pas déjà dans un univers), puis ces épisodes vus."""
        if anime.title not in self.history.series:
            self.history.add_universe([anime])
        for episode in episodes:
            self.history.watched(anime.title, episode, day)

    def choose(self, sources: list[Anime], continue_roll: float = 0.0) -> tuple[Anime, int | None]:
        """continue_roll : tirage comparé à CONTINUE_CHANCE (0 : continuer un univers en cours, 1 : en commencer un)."""
        with mock.patch("bot.anime_history.random.random", return_value=continue_roll):
            return self.history.choose(sources)


class ChooseTest(HistoryTestCase):
    def test_new_universe_to_discover(self):
        # Un anime du top jamais vu : son univers est d'abord découvert sur AniList (voir PresenceManager).
        self.assertEqual(self.choose([FRIEREN]), (FRIEREN, None))

    def test_universe_starts_at_its_first_step(self):
        # Tirer la saison 2 fait commencer par la saison 1, puis le film, puis la saison 2.
        key = self.history.add_universe([SEASON_2, FILM, SEASON_1])
        self.assertEqual(self.history.next_step(key, []), (SEASON_1, 1))
        for episode in range(1, 27):
            self.history.watched(SEASON_1.title, episode)
        self.assertEqual(self.history.next_step(key, []), (FILM, 1))
        self.history.watched(FILM.title, None)
        self.assertEqual(self.history.next_step(key, []), (SEASON_2, 1))
        self.assertEqual(self.history.position(SEASON_2.title), (2, 3))
        self.assertEqual(self.history.position(FRIEREN.title), (0, 1))  # inconnu : une série seule

    def test_universe_in_progress_goes_on_at_the_next_episode(self):
        self.watch(FRIEREN, *range(1, 8))
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.0), (FRIEREN, 8))

    def test_sometimes_starts_another_universe(self):
        self.watch(FRIEREN, 1, 2)
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.99), (DANDADAN, None))

    def test_finished_universe_not_watched_again(self):
        self.watch(DANDADAN, *range(1, 13))
        self.assertEqual(self.choose([DANDADAN, FRIEREN], continue_roll=0.0), (FRIEREN, None))

    def test_renamed_anime_is_not_a_new_one(self):
        # Vu en entier, puis renommé sur AniList : le top le donne sous un autre titre, avec le même identifiant.
        self.watch(FRIEREN, *range(1, 29))
        renamed = Anime("Sousou no Frieren", 28, 24, anilist_id=10, released=(2023, 9, 29))
        no_id = Anime("Sans identifiant", 12, 24)
        self.assertEqual(self.history.unknown([renamed, FRIEREN, no_id, DANDADAN]), [no_id, DANDADAN])
        with mock.patch("bot.anime_history.random.choice", lambda seq: seq[0]):
            self.assertEqual(self.choose([renamed, DANDADAN], continue_roll=0.99), (DANDADAN, None))

    def test_episode_cut_short_is_watched_again(self):
        # Tiré mais coupé (/skip, nuit) : l'épisode n'est pas compté, l'univers reprend au même.
        self.watch(FRIEREN)
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.0), (FRIEREN, 1))

    def test_no_new_universe_beyond_the_maximum(self):
        series = [Anime(f"Série {i}", 12, 24, anilist_id=100 + i) for i in range(MAX_IN_PROGRESS + 1)]
        for anime in series[:MAX_IN_PROGRESS]:
            self.watch(anime, 1)
        anime, first = self.choose(series, continue_roll=0.99)
        self.assertIn(anime, series[:MAX_IN_PROGRESS])
        self.assertEqual(first, 2)

    def test_one_long_universe_at_a_time(self):
        # One Piece en cours : pas de Naruto en même temps, mais une série courte reste possible.
        self.assertGreater(NARUTO.episodes, LONG_SERIES)
        self.watch(ONE_PIECE, 1, 2, 3)
        self.assertEqual(self.choose([ONE_PIECE, NARUTO], continue_roll=0.99), (ONE_PIECE, 4))
        self.assertEqual(self.choose([ONE_PIECE, NARUTO, FRIEREN], continue_roll=0.99), (FRIEREN, None))

    def test_short_seasons_do_not_make_a_long_universe(self):
        # Trois saisons de 26 épisodes (Shingeki no Kyojin) : 78 en tout, mais aucune série longue. Naruto reste
        # possible : compter tout l'univers bloquerait, tant que One Piece dure, chaque grande franchise.
        self.history.add_universe([Anime(f"Saison {i}", 26, 24, anilist_id=200 + i, released=(2010 + i, 1, 1))
                                   for i in range(3)])
        self.assertEqual(self.choose([NARUTO], continue_roll=0.99), (NARUTO, None))

    def test_airing_series_comes_back_with_new_episodes(self):
        aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=30)
        self.watch(aired, *range(1, 7))
        self.assertEqual(self.history.ongoing([aired]), [])  # à jour : il attend la suite
        self.assertEqual(self.choose([Anime("Saison en cours", 8, 24, airing=True, anilist_id=30)])[1], 7)

    def test_series_out_of_the_top_can_be_continued(self):
        self.watch(FRIEREN, 1, 2)
        self.assertEqual(self.choose([DANDADAN], continue_roll=0.0), (FRIEREN, 3))

    def test_movie_seen_once(self):
        self.watch(MOVIE)
        self.assertEqual(self.history.ongoing([MOVIE]), [(MOVIE, 1)])
        self.history.watched(MOVIE.title, None)
        self.assertEqual(self.history.ongoing([MOVIE]), [])

    def test_everything_seen_restarts_a_universe_from_its_start(self):
        self.history.add_universe(KIMETSU)
        for anime, last in ((SEASON_1, 26), (FILM, None), (SEASON_2, 11)):
            self.history.watched(anime.title, last)
        self.assertEqual(self.choose([SEASON_2]), (SEASON_1, 1))
        self.assertEqual(self.history.seen(SEASON_2.title), 0)

    def test_status_drawn_before_the_history_ignored(self):
        # Épisode 7 tiré au hasard par l'ancienne version : rien ne dit que les 6 premiers ont été vus.
        self.history.watched("Frieren", 7)
        self.assertEqual(self.history.series, {})


class UniverseTest(HistoryTestCase):
    def test_skipped_animes_are_not_steps_nor_drawn_again(self):
        # Version alternative écartée (la version TV du film), clip musical tiré du top : plus jamais tirés.
        recut = Anime("Kimetsu no Yaiba: Mugen Ressha-hen (TV)", 7, 24, anilist_id=129874, released=(2021, 10, 10))
        self.history.add_universe(KIMETSU, [recut])
        self.assertEqual(self.history.universes(), {SEASON_1.title: [s.title for s in KIMETSU]})
        self.assertEqual(self.choose([recut, FRIEREN], continue_roll=0.99), (FRIEREN, None))
        self.assertEqual(self.history.known_ids(), ({101922, 112151, 142329}, {129874}))
        self.history.watched(recut.title, 3)  # n'est pas une étape : ignoré
        self.assertEqual(self.history.seen(recut.title), 0)

    def test_universe_grows_with_a_new_step(self):
        # Suite sortie depuis : elle rejoint l'univers par l'étape connue à laquelle elle se rattache.
        key = self.history.add_universe([SEASON_1, FILM])
        season_3 = Anime("Kimetsu no Yaiba: Katanakaji no Sato-hen", 11, 24, anilist_id=145139, released=(2023, 4, 9))
        with self.assertLogs("chatbot.presence", "INFO"):
            self.assertEqual(self.history.add_universe([season_3], linked={112151}), key)
        self.assertEqual(self.history.universes()[key], [SEASON_1.title, FILM.title, season_3.title])

    def test_every_step_and_skipped_anime_followed(self):
        # Une suite peut se rattacher à n'importe quelle étape, ou à un récap écarté : tout est revu chaque jour.
        recut = Anime("Kimetsu no Yaiba: Mugen Ressha-hen (TV)", 7, 24, anilist_id=129874, released=(2021, 10, 10))
        self.history.add_universe(KIMETSU, [recut])
        self.watch(FRIEREN)
        self.history.add_universe([DANDADAN], discovered=False)  # pas encore décrit : vu par to_discover
        self.assertEqual(sorted(self.history.followed_ids()), [10, 101922, 112151, 129874, 142329])

    def test_sequel_of_a_skipped_anime_joins_its_universe(self):
        recut = Anime("Kimetsu no Yaiba: Mugen Ressha-hen (TV)", 7, 24, anilist_id=129874, released=(2021, 10, 10))
        key = self.history.add_universe([SEASON_1, FILM], [recut])
        self.assertEqual(self.history.add_universe([SEASON_2], linked={129874}), key)
        self.assertEqual(self.history.universes(), {key: [SEASON_1.title, FILM.title, SEASON_2.title]})

    def test_universes_found_to_be_one_are_merged(self):
        # Saison 2 commencée seule (AniList injoignable au tirage), alors que la saison 1 et le film sont déjà vus :
        # décrite plus tard, elle rejoint leur univers, écartés compris, sans perdre les épisodes vus.
        recut = Anime("Kimetsu no Yaiba: Mugen Ressha-hen (TV)", 7, 24, anilist_id=129874, released=(2021, 10, 10))
        key = self.history.add_universe([SEASON_1, FILM], [recut])
        self.watch(FRIEREN, 1)
        self.history.add_universe([SEASON_2], discovered=False)
        self.history.watched(SEASON_2.title, 3)
        self.assertEqual(self.history.add_universe([], linked={112151, 142329}), key)
        self.assertEqual(self.history.universes(), {key: [SEASON_1.title, FILM.title, SEASON_2.title],
                                                    FRIEREN.title: [FRIEREN.title]})
        self.assertEqual(self.history.series[recut.title]["universe"], key)
        self.assertEqual(self.history.seen(SEASON_2.title), 3)
        self.assertEqual(self.history.to_discover(), [])  # ne sera plus redemandé à AniList chaque jour

    def test_known_steps_kept_as_they_are(self):
        self.watch(SEASON_1, 1, 2)
        self.history.add_universe(KIMETSU)
        self.assertEqual(self.history.seen(SEASON_1.title), 2)
        self.assertEqual(len(self.history.universes()), 1)

    def test_universe_described_later_when_anilist_was_down(self):
        self.history.add_universe([SEASON_2], discovered=False)
        self.assertEqual(self.history.to_discover(), [142329])
        self.assertEqual(self.history.followed_ids(), [])
        self.history.add_universe(KIMETSU)  # découvert le lendemain : étapes d'avant comprises
        self.assertEqual(self.history.to_discover(), [])
        self.assertEqual(sorted(self.history.followed_ids()), [101922, 112151, 142329])
        self.assertEqual(self.history.next_step(SEASON_2.title, []), (SEASON_1, 1))

    def test_airing_series_out_of_the_top_checked(self):
        self.watch(Anime("Saison en cours", 6, 24, airing=True, anilist_id=101), *range(1, 7))
        self.watch(Anime("Autre saison", 12, 24, airing=True, anilist_id=102), 1)  # encore dans le top
        self.watch(Anime("Finie", 12, 24, anilist_id=103), 1)  # plus rien ne changera
        self.watch(Anime("Sans identifiant", 12, 24, airing=True), 1)
        self.assertEqual(self.history.to_check([Anime("Autre saison", 13, 24, airing=True, anilist_id=102)]), [101])

    def test_update_from_anilist(self):
        # La saison a continué puis s'est finie avec 12 épisodes : elle repasse en cours, sans « en attente ».
        self.watch(Anime("Saison en cours", 6, 24, airing=True, anilist_id=101), *range(1, 7))
        finished = Anime("Saison en cours", 12, 24, anilist_id=101)
        with self.assertLogs("chatbot.presence", "INFO"):
            self.history.update([finished])
        self.assertEqual(self.history.ongoing([]), [(finished, 7)])
        self.assertEqual(self.history.to_check([]), [])
        self.assertEqual(AnimeHistory(self.path).series["Saison en cours"]["episodes"], 12)

    def test_unchanged_series_not_rewritten(self):
        self.watch(FRIEREN, 1)
        with mock.patch.object(self.history, "save") as save:
            self.history.update([FRIEREN, Anime("Inconnue", 3, 24, anilist_id=999)])
            self.history.refresh(FRIEREN)
        save.assert_not_called()

    def test_day_of_the_last_episode_kept(self):
        self.watch(FRIEREN, 1, day=date(2026, 12, 9))
        self.assertEqual(AnimeHistory(self.path).series["Frieren"]["last"], "2026-12-09")
        self.history.refresh(Anime("Frieren", 28, 25, anilist_id=10, released=(2023, 9, 29)))
        self.assertEqual(self.history.series["Frieren"]["last"], "2026-12-09")
        self.assertEqual(self.history.series["Frieren"]["duration"], 25)

    def test_kept_after_restart(self):
        self.history.add_universe(KIMETSU)
        self.history.watched(SEASON_1.title, 2)
        history = AnimeHistory(self.path)
        self.assertEqual(history.universes(), self.history.universes())
        self.assertEqual(history.next_step(SEASON_1.title, []), (SEASON_1, 3))  # infos gardées, même hors du top

    def test_unreadable_file_set_aside(self):
        # Fichier abîmé : gardé sous un nom daté au lieu d'être écrasé au prochain épisode, pour pouvoir le réparer.
        for content in (b'{"Frieren": {"episodes": 28, "duration": 24, "seen": 3', b"[1, 2]", "[\"été\"]".encode("latin-1")):
            with self.subTest(content=content):
                self.path.write_bytes(content)
                with self.assertLogs("chatbot.presence", "ERROR") as logs:
                    history = AnimeHistory(self.path)
                self.assertEqual(history.series, {})
                history.add_universe([DANDADAN])
                (copy,) = self.path.parent.glob("anime_history.json.corrompu-*")
                self.assertEqual(copy.read_bytes(), content)
                self.assertIn(copy.name, logs.output[0])
                self.assertEqual(list(AnimeHistory(self.path).series), ["Dandadan"])
                copy.unlink()

    def test_damaged_entry_ignored(self):
        self.path.write_text(json.dumps({"Frieren": {"episodes": 28, "duration": 24, "seen": 3},
                                         "Abîmé": {"seen": "beaucoup"}}), encoding="utf-8")
        with self.assertLogs("chatbot.presence", "WARNING"):
            history = AnimeHistory(self.path)
        self.assertEqual(list(history.series), ["Frieren"])
        self.assertEqual(history.seen("Frieren"), 3)
        # Entrée d'avant les univers : une série seule, à faire décrire par AniList.
        self.assertEqual(history.universes(), {"Frieren": ["Frieren"]})


class SummaryTest(HistoryTestCase):
    """Outil « mes_animes » : « Tu en es où dans One Piece ? » trouve une vraie réponse."""

    def test_nothing_watched_yet(self):
        # Juste après le déploiement : elle ne doit ni en conclure qu'elle n'a jamais rien regardé, ni s'inventer une
        # progression pour combler le vide ; ses goûts en général restent libres.
        text = self.history.summary([]).content
        self.assertEqual(text, "Aucun anime suivi pour l'instant : ton suivi a commencé en décembre 2026. N'invente ni "
                               "série en cours ni numéro d'épisode ; tu peux parler de tes goûts en anime en général.")
        self.assertNotIn("n'y figure pas", text)

    def test_universes_by_state_most_recent_first(self):
        self.watch(ONE_PIECE, 142, day=date(2026, 12, 9))
        self.history.add_universe(KIMETSU)
        self.history.watched(SEASON_1.title, 26, date(2026, 11, 30))
        self.history.watched(FILM.title, None, date(2026, 12, 1))
        self.history.watched(SEASON_2.title, 4, date(2026, 12, 2))
        self.watch(NARUTO)  # commencé, premier épisode coupé
        self.watch(Anime("Saison en cours", 6, 24, airing=True, anilist_id=30), *range(1, 7), day=date(2026, 12, 5))
        self.watch(DANDADAN, *range(1, 13), day=date(2026, 11, 20))
        self.watch(MOVIE, day=date(2026, 11, 2))
        self.history.watched(MOVIE.title, None, date(2026, 11, 2))
        text = self.history.summary([ONE_PIECE], watching=("One Piece", 143)).content
        self.assertEqual(text.split("\n\n"), [
            "Tes vrais visionnages, suivis depuis décembre 2026. N'invente ni autre série en cours ni numéro d'épisode.",
            "Séries en cours :\n"
            "- One Piece : vu jusqu'à l'épisode 142 sur 1100, le 09/12/2026, en cours de diffusion ; "
            "en ce moment, tu regardes l'épisode 143\n"
            "- Kimetsu no Yaiba: Yuukaku-hen : vu jusqu'à l'épisode 4 sur 11, le 02/12/2026 — étape 3 sur 3 de "
            "« Kimetsu no Yaiba »\n"
            "- Naruto : commencée (220 épisodes), aucun vu en entier",
            "À jour, en attente de nouveaux épisodes (les 10 plus récentes au plus) :\n"
            "- Saison en cours : à jour, épisode 6 vu (le dernier sorti), le 05/12/2026",
            "Terminés (les 10 plus récents au plus) :\n"
            "- Dandadan : terminé, le 20/11/2026\n"
            "- Kimi no Na wa. (film) : vu, le 02/11/2026",
        ])

    def test_finished_universe_with_its_steps(self):
        self.history.add_universe(KIMETSU)
        self.history.watched(SEASON_1.title, 26, date(2026, 11, 30))
        self.history.watched(FILM.title, None, date(2026, 12, 1))
        self.history.watched(SEASON_2.title, 11, date(2026, 12, 3))
        self.assertIn("- Kimetsu no Yaiba : terminé (3 étapes), le 03/12/2026", self.history.summary([]).content)

    def test_next_step_to_start(self):
        self.history.add_universe(KIMETSU)
        self.history.watched(SEASON_1.title, 26)
        self.assertIn("- Kimetsu no Yaiba: Mugen Ressha-hen (film) : pas encore vu en entier — étape 2 sur 3",
                      self.history.summary([]).content)
        self.history.watched(FILM.title, None)
        self.assertIn("- Kimetsu no Yaiba: Yuukaku-hen : à commencer (11 épisodes) — étape 3 sur 3",
                      self.history.summary([]).content)

    def test_only_the_last_finished_universes(self):
        for i in range(SHOWN_FINISHED + 3):
            self.watch(Anime(f"Série {i:02d}", 1, 24, anilist_id=300 + i), 1, day=date(2026, 11, 1 + i))
        text = self.history.summary([]).content
        self.assertIn(f"Série {SHOWN_FINISHED + 2:02d}", text)  # la plus récente
        self.assertNotIn("Série 00", text)
        self.assertEqual(text.count(": terminé"), SHOWN_FINISHED)

    def test_only_the_last_caught_up_series(self):
        # Une série à jour sortie du top d'AniList y reste pour toujours : la liste est coupée elle aussi.
        for i in range(SHOWN_FINISHED + 3):
            self.watch(Anime(f"Saison {i:02d}", 1, 24, airing=True, anilist_id=400 + i), 1, day=date(2026, 11, 1 + i))
        text = self.history.summary([]).content
        self.assertIn(f"Saison {SHOWN_FINISHED + 2:02d}", text)
        self.assertNotIn("Saison 00", text)
        self.assertEqual(text.count(": à jour"), SHOWN_FINISHED)


if __name__ == "__main__":
    unittest.main()
