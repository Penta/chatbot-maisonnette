"""Animes regardés par le bot pour son statut Discord : où il en est de chaque série.

Comme un vrai spectateur, il suit quelques séries à la fois, chacune depuis l'épisode 1 et dans l'ordre (voir
choose) : le plus souvent il en continue une (CONTINUE_CHANCE), sinon il en commence une nouvelle, avec au plus
MAX_IN_PROGRESS séries en cours, dont une seule de plus de LONG_SERIES épisodes (sans quoi One Piece, Naruto et
Bleach occuperaient toutes les places pendant des années). Une série finie n'est plus tirée ; une série en cours de
diffusion revient quand de nouveaux épisodes sortent. Un épisode ne compte comme vu que s'il est allé jusqu'au bout
(voir PresenceManager._step) : après un /skip ou la nuit, il est repris.

Gardé dans anime_history.json, avec de quoi continuer une série sortie depuis du top d'AniList.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from .files import write_atomic
from .presence_sources import Anime

logger = logging.getLogger("chatbot.presence")

DEFAULT_EPISODES = 12  # épisodes disponibles quand AniList ne le précise pas
CONTINUE_CHANCE = 2 / 3  # chances de continuer une série en cours plutôt que d'en commencer une
MAX_IN_PROGRESS = 3  # séries en cours au plus : au-delà, il en finit une avant d'en commencer une autre
LONG_SERIES = 60  # épisodes au-delà desquels une série est longue : une seule en cours à la fois


def available(anime: Anime) -> int:
    """Épisodes que le bot peut regarder (un film compte pour un)."""
    return 1 if anime.movie else anime.episodes or DEFAULT_EPISODES


class AnimeHistory:
    def __init__(self, path: Path):
        self.path = path
        # Titre → infos de l'anime au dernier tirage et dernier épisode vu (« seen » : 0 si aucun encore).
        self.series: dict[str, dict] = self._load()

    def seen(self, title: str) -> int:
        """Dernier épisode vu jusqu'au bout (0 : aucun)."""
        entry = self.series.get(title)
        return entry["seen"] if entry else 0

    def in_progress(self, sources: list[Anime]) -> list[Anime]:
        """Séries commencées et pas finies, avec leurs infos à jour (liste d'AniList) quand elles y sont encore :
        un anime en cours de diffusion a peut-être de nouveaux épisodes."""
        current = {anime.title: anime for anime in sources}
        series = [current.get(title) or self._stored(title) for title in self.series]
        return [anime for anime in series if self.seen(anime.title) < available(anime)]

    def choose(self, sources: list[Anime]) -> tuple[Anime, int]:
        """Anime à regarder et premier épisode : une série en cours, à l'épisode suivant, ou une nouvelle, depuis le
        début. sources : le top d'AniList."""
        ongoing = self.in_progress(sources)
        new = [anime for anime in sources if anime.title not in self.series]
        if any(available(anime) > LONG_SERIES for anime in ongoing):
            new = [anime for anime in new if available(anime) <= LONG_SERIES]
        if ongoing and (len(ongoing) >= MAX_IN_PROGRESS or not new or random.random() < CONTINUE_CHANCE):
            anime = random.choice(ongoing)
            return anime, self.seen(anime.title) + 1
        if not new:  # tout le top a été vu : il revoit une série depuis le début
            new = list(sources)
        anime = random.choice(new)
        self.series.pop(anime.title, None)
        return anime, 1

    def start(self, anime: Anime) -> None:
        """Retient la série tirée, avec ses infos à jour : il pourra la continuer même sortie du top d'AniList."""
        self.series[anime.title] = {"episodes": anime.episodes, "duration": anime.duration, "movie": anime.movie,
                                    "airing": anime.airing, "seen": self.seen(anime.title)}
        self.save()

    def watched(self, title: str, episode: int | None) -> None:
        """Épisode vu jusqu'au bout (None : le film entier). Un anime tiré avant cet historique est ignoré : rien ne
        dit qu'il avait vu les épisodes d'avant."""
        entry = self.series.get(title)
        if entry is None:
            return
        entry["seen"] = max(entry["seen"], episode or 1)
        anime = self._stored(title)
        if entry["seen"] >= available(anime):
            logger.info("Anime : « %s » %s.", title, "à jour" if anime.airing else "terminé")
        self.save()

    def save(self) -> None:
        try:
            write_atomic(self.path, json.dumps(self.series, ensure_ascii=False, indent=2))
        except OSError as exc:
            logger.warning("Impossible d'écrire %s : %s", self.path, exc)

    def _stored(self, title: str) -> Anime:
        entry = self.series[title]
        return Anime(title, entry["episodes"], entry["duration"], entry["movie"], entry["airing"])

    def _load(self) -> dict[str, dict]:
        """Historique enregistré ; une entrée abîmée (fichier modifié à la main) est ignorée, avec un avertissement."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"le fichier contient un {type(data).__name__} au lieu d'un dictionnaire")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.warning("%s illisible, ignoré : %s", self.path, exc)
            return {}
        series = {}
        for title, entry in data.items():
            try:
                episodes = entry.get("episodes")
                series[title] = {"episodes": int(episodes) if episodes is not None else None,
                                 "duration": int(entry["duration"]), "movie": bool(entry.get("movie", False)),
                                 "airing": bool(entry.get("airing", False)), "seen": int(entry["seen"])}
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("%s : entrée « %s » illisible, ignorée (%s)", self.path, title, exc)
        return series
