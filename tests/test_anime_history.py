"""Tests de l'historique des animes du statut Discord. Lancer depuis la racine du projet : python -m unittest"""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from bot.anime_history import LONG_SERIES, MAX_IN_PROGRESS, SHOWN_FINISHED, AnimeHistory
from bot.presence_sources import Anime

FRIEREN = Anime("Frieren", 28, 24)
DANDADAN = Anime("Dandadan", 12, 24)
ONE_PIECE = Anime("One Piece", 1100, 24, airing=True)
NARUTO = Anime("Naruto", 220, 23)
MOVIE = Anime("Kimi no Na wa.", 1, 106, movie=True)


class AnimeHistoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "anime_history.json"
        self.history = AnimeHistory(self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def choose(self, sources: list[Anime], continue_roll: float = 0.0) -> tuple[Anime, int]:
        """continue_roll : tirage comparé à CONTINUE_CHANCE (0 : continuer une série en cours, 1 : en commencer une)."""
        with mock.patch("bot.anime_history.random.random", return_value=continue_roll):
            anime, first = self.history.choose(sources)
        self.history.start(anime)
        return anime, first

    def watch(self, anime: Anime, *episodes: int) -> None:
        self.history.start(anime)
        for episode in episodes:
            self.history.watched(anime.title, episode)

    def test_new_series_starts_at_the_first_episode(self):
        self.assertEqual(self.choose([FRIEREN]), (FRIEREN, 1))

    def test_series_in_progress_goes_on_at_the_next_episode(self):
        self.watch(FRIEREN, 1, 2, 3, 4, 5, 6, 7)
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.0), (FRIEREN, 8))

    def test_sometimes_starts_another_series(self):
        self.watch(FRIEREN, 1, 2)
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.99), (DANDADAN, 1))

    def test_finished_series_not_watched_again(self):
        self.watch(DANDADAN, *range(1, 13))
        self.assertEqual(self.choose([DANDADAN, FRIEREN], continue_roll=0.0), (FRIEREN, 1))

    def test_episode_cut_short_is_watched_again(self):
        # Tiré mais coupé (/skip, nuit) : l'épisode n'est pas compté, la série reprend au même.
        self.history.start(FRIEREN)
        self.assertEqual(self.choose([FRIEREN, DANDADAN], continue_roll=0.0), (FRIEREN, 1))

    def test_no_new_series_beyond_the_maximum(self):
        series = [Anime(f"Série {i}", 12, 24) for i in range(MAX_IN_PROGRESS + 1)]
        for anime in series[:MAX_IN_PROGRESS]:
            self.watch(anime, 1)
        anime, first = self.choose(series, continue_roll=0.99)
        self.assertIn(anime, series[:MAX_IN_PROGRESS])
        self.assertEqual(first, 2)

    def test_one_long_series_at_a_time(self):
        # One Piece en cours : pas de Naruto en même temps, mais une série courte reste possible.
        self.assertGreater(NARUTO.episodes, LONG_SERIES)
        self.watch(ONE_PIECE, 1, 2, 3)
        self.assertEqual(self.choose([ONE_PIECE, NARUTO], continue_roll=0.99), (ONE_PIECE, 4))
        self.assertEqual(self.choose([ONE_PIECE, NARUTO, FRIEREN], continue_roll=0.99), (FRIEREN, 1))

    def test_airing_series_comes_back_with_new_episodes(self):
        aired = Anime("Saison en cours", 6, 24, airing=True)
        self.watch(aired, *range(1, 7))
        self.assertEqual(self.history.in_progress([aired]), [])  # à jour : elle attend la suite
        self.assertEqual(self.choose([Anime("Saison en cours", 8, 24, airing=True)], continue_roll=0.0)[1], 7)

    def test_series_out_of_the_top_can_be_continued(self):
        self.watch(FRIEREN, 1, 2)
        self.assertEqual(self.choose([DANDADAN], continue_roll=0.0), (FRIEREN, 3))

    def test_movie_seen_once(self):
        self.watch(MOVIE)
        self.assertEqual(self.history.in_progress([MOVIE]), [MOVIE])
        self.history.watched(MOVIE.title, None)
        self.assertEqual(self.history.in_progress([MOVIE]), [])

    def test_everything_seen_starts_one_again(self):
        self.watch(DANDADAN, *range(1, 13))
        self.assertEqual(self.choose([DANDADAN]), (DANDADAN, 1))
        self.assertEqual(self.history.seen(DANDADAN.title), 0)

    def test_everything_seen_restarts_a_first_season(self):
        # Même quand il revoit tout, une suite ne se commence pas seule.
        sequel = Anime("Dandadan Season 2", 12, 24, anilist_id=2, follows=True)
        self.watch(DANDADAN, *range(1, 13))
        self.watch(sequel, *range(1, 13))
        for _ in range(10):
            self.assertEqual(self.history.choose([DANDADAN, sequel])[0], DANDADAN)

    def test_status_drawn_before_the_history_ignored(self):
        # Épisode 7 tiré au hasard par l'ancienne version : rien ne dit que les 6 premiers ont été vus.
        self.history.watched("Frieren", 7)
        self.assertEqual(self.history.series, {})

    def test_kept_after_restart(self):
        self.watch(FRIEREN, 1, 2)
        history = AnimeHistory(self.path)
        self.assertEqual(history.seen("Frieren"), 2)
        self.assertEqual(history.in_progress([]), [FRIEREN])  # infos gardées, même hors du top

    def test_airing_series_out_of_the_top_checked(self):
        # À jour, sortie du top : seule source de nouvelles, la vérification quotidienne sur AniList.
        aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=101)
        self.watch(aired, *range(1, 7))
        self.watch(Anime("Autre saison", 12, 24, airing=True, anilist_id=102), 1)  # encore dans le top
        self.watch(Anime("Finie", 12, 24, anilist_id=103), 1)  # plus rien ne changera
        self.watch(Anime("Sans identifiant", 12, 24, airing=True), 1)  # tirée avant les identifiants
        self.assertEqual(self.history.to_check([Anime("Autre saison", 13, 24, airing=True, anilist_id=102)]), [101])

    def test_update_from_anilist(self):
        # La saison a continué puis s'est finie avec 12 épisodes : la série repasse en cours, sans « en attente ».
        aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=101)
        self.watch(aired, *range(1, 7))
        with self.assertLogs("chatbot.presence", "INFO"):
            self.history.update([Anime("Saison en cours", 12, 24, anilist_id=101)])
        self.assertEqual(self.history.in_progress([]), [Anime("Saison en cours", 12, 24, anilist_id=101)])
        self.assertEqual(self.history.to_check([]), [])  # diffusion finie : plus besoin de vérifier
        self.assertEqual(AnimeHistory(self.path).series["Saison en cours"]["episodes"], 12)  # enregistré
        self.assertEqual(self.choose([], continue_roll=0.0), (Anime("Saison en cours", 12, 24, anilist_id=101), 7))

    def test_unchanged_series_not_rewritten(self):
        aired = Anime("Saison en cours", 6, 24, airing=True, anilist_id=101)
        self.watch(aired, 1)
        with mock.patch.object(self.history, "save") as save:
            self.history.update([aired, Anime("Inconnue", 3, 24, anilist_id=999)])
        save.assert_not_called()

    def test_sequel_never_started_alone(self):
        season_3 = Anime("Shingeki no Kyojin Season 3", 22, 24, anilist_id=3, follows=True)
        self.assertEqual(self.choose([season_3, FRIEREN], continue_roll=0.99), (FRIEREN, 1))

    def test_next_season_chained_once_finished(self):
        first = Anime("Saison 1", 12, 24, anilist_id=1, next_season=2)
        second = Anime("Saison 2", 13, 24, anilist_id=2, follows=True, next_season=3)
        self.watch(first, *range(1, 12))
        self.assertEqual(self.history.next_seasons([]), {})  # pas finie : rien à enchaîner
        self.history.watched(first.title, 12)
        self.assertEqual(self.history.next_seasons([]), {2: "Saison 1"})
        with self.assertLogs("chatbot.presence", "INFO"):
            self.history.link_next_seasons([second, FRIEREN], [])
        self.assertEqual(self.history.in_progress([]), [second])
        self.assertEqual(self.history.next_seasons([]), {})  # déjà enchaînée
        self.assertIn("Saison 2 : saison suivante à commencer (13 épisodes)", self.history.summary([]).content)
        self.assertEqual(AnimeHistory(self.path).series["Saison 2"]["next"], 3)  # enregistré

    def test_sequel_announced_later_seen_in_the_top(self):
        # Saison finie sans suite connue ; la suite annoncée depuis apparaît dans les infos du top.
        self.watch(Anime("Saison 1", 12, 24, anilist_id=1), *range(1, 13))
        self.assertEqual(self.history.next_seasons([]), {})
        self.assertEqual(self.history.next_seasons([Anime("Saison 1", 12, 24, anilist_id=1, next_season=2)]),
                         {2: "Saison 1"})

    def test_movie_chained_between_seasons(self):
        # Kimetsu no Yaiba : saison 1, puis le film (vu en un seul statut), puis la saison suivante.
        first = Anime("Kimetsu no Yaiba", 26, 24, anilist_id=101922, next_season=112151)
        movie = Anime("Kimetsu no Yaiba: Mugen Ressha-hen", 1, 117, movie=True, anilist_id=112151, follows=True,
                      next_season=142329)
        self.watch(first, *range(1, 27))
        self.history.link_next_seasons([movie], [])
        self.assertEqual(self.history.in_progress([]), [movie])
        self.history.watched(movie.title, None)
        self.assertEqual(self.history.next_seasons([]), {142329: "Kimetsu no Yaiba: Mugen Ressha-hen"})

    def test_caught_up_airing_season_does_not_chain(self):
        # À jour d'une diffusion en cours : la saison n'est pas finie, sa suite attendra.
        self.watch(Anime("Saison en cours", 6, 24, airing=True, anilist_id=1, next_season=2), *range(1, 7))
        self.assertEqual(self.history.next_seasons([]), {})

    def test_day_of_the_last_episode_kept(self):
        self.watch(FRIEREN)
        self.history.watched("Frieren", 1, date(2026, 12, 9))
        self.assertEqual(AnimeHistory(self.path).series["Frieren"]["last"], "2026-12-09")
        self.history.start(FRIEREN)  # tiré de nouveau : le jour reste
        self.assertEqual(self.history.series["Frieren"]["last"], "2026-12-09")

    def test_damaged_file_or_entry_ignored(self):
        self.path.write_text("pas du json", encoding="utf-8")
        with self.assertLogs("chatbot.presence", "WARNING"):
            self.assertEqual(AnimeHistory(self.path).series, {})
        self.path.write_text(json.dumps({"Frieren": {"episodes": 28, "duration": 24, "seen": 3},
                                         "Abîmé": {"seen": "beaucoup"}}), encoding="utf-8")
        with self.assertLogs("chatbot.presence", "WARNING"):
            history = AnimeHistory(self.path)
        self.assertEqual(list(history.series), ["Frieren"])
        self.assertEqual(history.seen("Frieren"), 3)


class SummaryTest(unittest.TestCase):
    """Outil « mes_animes » : « Tu en es où dans One Piece ? » trouve une vraie réponse."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.history = AnimeHistory(Path(self._tmp.name) / "anime_history.json")

    def tearDown(self):
        self._tmp.cleanup()

    def watch(self, anime: Anime, last: int, day: date) -> None:
        self.history.start(anime)
        self.history.watched(anime.title, last, day)

    def test_nothing_watched_yet(self):
        # Juste après le déploiement : elle ne doit ni en conclure qu'elle n'a jamais rien regardé, ni s'inventer une
        # progression pour combler le vide ; ses goûts en général restent libres.
        text = self.history.summary([]).content
        self.assertEqual(text, "Aucun anime suivi pour l'instant : ton suivi a commencé en décembre 2026. N'invente ni "
                               "série en cours ni numéro d'épisode ; tu peux parler de tes goûts en anime en général.")
        self.assertNotIn("n'y figure pas", text)

    def test_series_by_state_most_recent_first(self):
        self.watch(ONE_PIECE, 142, date(2026, 12, 9))
        self.watch(FRIEREN, 7, date(2026, 12, 1))
        self.watch(DANDADAN, 12, date(2026, 11, 20))
        self.watch(Anime("Saison en cours", 6, 24, airing=True), 6, date(2026, 12, 5))
        self.history.start(MOVIE)
        self.history.watched(MOVIE.title, None, date(2026, 11, 2))
        self.history.start(NARUTO)  # commencé, premier épisode coupé
        text = self.history.summary([ONE_PIECE, FRIEREN], watching=("One Piece", 143)).content
        self.assertEqual(text.split("\n\n"), [
            "Tes vrais visionnages, suivis depuis décembre 2026. N'invente ni autre série en cours ni numéro d'épisode.",
            "Séries en cours :\n"
            "- One Piece : vu jusqu'à l'épisode 142 sur 1100, le 09/12/2026, en cours de diffusion ; "
            "en ce moment, tu regardes l'épisode 143\n"
            "- Frieren : vu jusqu'à l'épisode 7 sur 28, le 01/12/2026\n"
            "- Naruto : commencée (220 épisodes), aucun vu en entier",
            "À jour, en attente de nouveaux épisodes (les 10 plus récentes au plus) :\n"
            "- Saison en cours : à jour, épisode 6 vu (le dernier sorti), le 05/12/2026",
            "Terminés (les 10 plus récents au plus) :\n"
            "- Dandadan : terminée, 12 épisodes, le 20/11/2026\n"
            "- Kimi no Na wa. (film) : vu, le 02/11/2026",
        ])

    def test_only_the_last_finished_series(self):
        for i in range(SHOWN_FINISHED + 3):
            self.watch(Anime(f"Série {i:02d}", 1, 24), 1, date(2026, 11, 1 + i))
        text = self.history.summary([]).content
        self.assertIn(f"Série {SHOWN_FINISHED + 2:02d}", text)  # la plus récente
        self.assertNotIn("Série 00", text)
        self.assertEqual(text.count(": terminée"), SHOWN_FINISHED)

    def test_only_the_last_caught_up_series(self):
        # Une série à jour sortie du top d'AniList y reste pour toujours : la liste est coupée elle aussi.
        for i in range(SHOWN_FINISHED + 3):
            self.watch(Anime(f"Saison {i:02d}", 1, 24, airing=True), 1, date(2026, 11, 1 + i))
        text = self.history.summary([]).content
        self.assertIn(f"Saison {SHOWN_FINISHED + 2:02d}", text)
        self.assertNotIn("Saison 00", text)
        self.assertEqual(text.count(": à jour"), SHOWN_FINISHED)


if __name__ == "__main__":
    unittest.main()
