"""Animes regardés par le bot pour son statut Discord : où il en est de chaque série.

Comme un vrai spectateur, il suit quelques séries à la fois, chacune depuis l'épisode 1 et dans l'ordre (voir
choose) : le plus souvent il en continue une (CONTINUE_CHANCE), sinon il en commence une nouvelle, avec au plus
MAX_IN_PROGRESS séries en cours, dont une seule de plus de LONG_SERIES épisodes (sans quoi One Piece, Naruto et
Bleach occuperaient toutes les places pendant des années). Une série finie n'est plus tirée ; une série en cours de
diffusion revient quand de nouveaux épisodes sortent. Un épisode ne compte comme vu que s'il est allé jusqu'au bout
(voir PresenceManager._step) : après un /skip ou la nuit, il est repris.

Les saisons s'enchaînent (voir next_seasons et link_next_seasons) : une suite n'est jamais commencée seule, et la
saison suivante d'une saison finie devient une série en cours, à son premier épisode.

Gardé dans anime_history.json, avec de quoi continuer une série sortie depuis du top d'AniList ; une série en
diffusion sortie du top y est vérifiée chaque jour (voir to_check et PresenceManager.check_anime). Claude le
consulte avec l'outil « mes_animes » (voir summary) quand on lui demande où il en est.
"""

from __future__ import annotations

import json
import logging
import random
from datetime import date
from pathlib import Path

from .files import write_atomic
from .memory import ToolResult
from .presence_sources import Anime

logger = logging.getLogger("chatbot.presence")

DEFAULT_EPISODES = 12  # épisodes disponibles quand AniList ne le précise pas
CONTINUE_CHANCE = 2 / 3  # chances de continuer une série en cours plutôt que d'en commencer une
MAX_IN_PROGRESS = 3  # séries en cours au plus : au-delà, il en finit une avant d'en commencer une autre
LONG_SERIES = 60  # épisodes au-delà desquels une série est longue : une seule en cours à la fois
HISTORY_SINCE = "décembre 2026"  # arrivée de cet historique : aucun suivi précis avant
SHOWN_FINISHED = 10  # séries terminées données par l'outil « mes_animes », les plus récentes

# Outil de Claude : où il en est de ses séries. Consulté seulement quand on lui en parle : dans le prompt, la liste
# changerait à chaque épisode fini et ferait réécrire tout le cache, conversation comprise.
ANIME_TOOL = {
    "name": "mes_animes",
    "description": (
        "Où tu en es vraiment de tes animes : séries en cours (dernier épisode vu en entier), séries à jour en "
        "attente de nouveaux épisodes, et dernières séries terminées. Utilise-le quand on te demande où tu en es "
        "d'un anime ou ce que tu as regardé, au lieu d'inventer."
    ),
    "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
}
MAX_ANIME_CALLS = 2  # appels à l'outil au plus par réponse


def available(anime: Anime) -> int:
    """Épisodes que le bot peut regarder (un film compte pour un)."""
    return 1 if anime.movie else anime.episodes or DEFAULT_EPISODES


class AnimeHistory:
    def __init__(self, path: Path):
        self.path = path
        # Titre → infos de l'anime au dernier tirage, dernier épisode vu (« seen » : 0 si aucun encore) et jour où
        # il l'a été (« last », AAAA-MM-JJ, None avant le premier).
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
        # Une suite (Season 2…) ne se commence pas seule : elle arrive après la saison d'avant (link_next_seasons).
        new = [anime for anime in sources if anime.title not in self.series and not anime.follows]
        if any(available(anime) > LONG_SERIES for anime in ongoing):
            new = [anime for anime in new if available(anime) <= LONG_SERIES]
        if ongoing and (len(ongoing) >= MAX_IN_PROGRESS or not new or random.random() < CONTINUE_CHANCE):
            anime = random.choice(ongoing)
            return anime, self.seen(anime.title) + 1
        if not new:  # tout le top a été vu : il revoit une série depuis le début, une première saison si possible
            new = [anime for anime in sources if not anime.follows] or list(sources)
        anime = random.choice(new)
        self.series.pop(anime.title, None)
        return anime, 1

    def start(self, anime: Anime) -> None:
        """Retient la série tirée, avec ses infos à jour : il pourra la continuer même sortie du top d'AniList."""
        self.series[anime.title] = {"episodes": anime.episodes, "duration": anime.duration, "movie": anime.movie,
                                    "airing": anime.airing, "seen": self.seen(anime.title),
                                    "last": (self.series.get(anime.title) or {}).get("last"), "id": anime.anilist_id,
                                    "follows": anime.follows, "next": anime.next_season}
        self.save()

    def next_seasons(self, sources: list[Anime]) -> dict[int, str]:
        """Saisons suivantes à enchaîner : identifiant AniList → titre de la saison finie qui y mène. Les infos du top
        (sources) priment : une suite annoncée après la fin d'une saison y apparaît."""
        current = {anime.title: anime for anime in sources}
        known = {entry["id"] for entry in self.series.values() if entry["id"] is not None}
        pending = {}
        for title in self.series:
            anime = current.get(title) or self._stored(title)
            if anime.next_season and anime.next_season not in known and self._finished(title, anime):
                pending[anime.next_season] = title
        return pending

    def link_next_seasons(self, animes: list[Anime], sources: list[Anime]) -> None:
        """Ajoute aux séries en cours, à leur premier épisode, les saisons suivantes trouvées dans animes (le top, ou
        une réponse d'AniList par identifiant)."""
        pending = self.next_seasons(sources)
        for anime in animes:
            if anime.anilist_id in pending and anime.title not in self.series:
                logger.info("Anime : « %s » enchaîné après « %s ».", anime.title, pending.pop(anime.anilist_id))
                self.start(anime)

    def to_check(self, sources: list[Anime]) -> list[int]:
        """Identifiants AniList des séries en diffusion sorties du top (sources) : le bot n'en a plus de nouvelles,
        et sans vérification (voir update) leur nombre d'épisodes resterait figé, même saison finie."""
        top = {anime.title for anime in sources}
        return [entry["id"] for title, entry in self.series.items()
                if entry["airing"] and entry["id"] is not None and title not in top]

    def update(self, animes: list[Anime]) -> None:
        """Met à jour les séries vérifiées sur AniList (voir to_check) : épisodes sortis, diffusion finie ou non. Une
        série à jour qui a de nouveaux épisodes redevient en cours ; une saison finie n'est plus « en attente »."""
        by_id = {anime.anilist_id: anime for anime in animes if anime.anilist_id is not None}
        changed = False
        for title, entry in self.series.items():
            anime = by_id.get(entry["id"])
            if anime is None:
                continue
            fresh = {"episodes": anime.episodes, "duration": anime.duration, "movie": anime.movie,
                     "airing": anime.airing, "follows": anime.follows, "next": anime.next_season}
            if any(entry[key] != value for key, value in fresh.items()):
                entry.update(fresh)
                changed = True
                state = "toujours en diffusion" if anime.airing else "diffusion terminée"
                logger.info("Anime : « %s » vérifié sur AniList, %s épisode(s) sorti(s), %s.", title,
                            anime.episodes, state)
        if changed:
            self.save()

    def _finished(self, title: str, anime: Anime) -> bool:
        """Saison vue en entier et terminée (pas seulement à jour d'une diffusion en cours)."""
        return not anime.airing and self.seen(title) >= available(anime)

    def watched(self, title: str, episode: int | None, day: date | None = None) -> None:
        """Épisode vu jusqu'au bout (None : le film entier), ce jour-là (day, heure locale ; aujourd'hui par
        défaut). Un anime tiré avant cet historique est ignoré : rien ne dit qu'il avait vu les épisodes d'avant."""
        entry = self.series.get(title)
        if entry is None:
            return
        entry["seen"] = max(entry["seen"], episode or 1)
        entry["last"] = (day or date.today()).isoformat()
        anime = self._stored(title)
        if entry["seen"] >= available(anime):
            logger.info("Anime : « %s » %s.", title, "à jour" if anime.airing else "terminé")
        self.save()

    def summary(self, sources: list[Anime], watching: tuple[str, int | None] | None = None) -> ToolResult:
        """Résultat de l'outil « mes_animes » : séries en cours, à jour, puis terminées, les plus récentes d'abord.
        sources : le top d'AniList (épisodes sortis à jour) ; watching : anime et épisode du statut en cours."""
        current = {anime.title: anime for anime in sources}
        ongoing, caught_up, finished = [], [], []
        for title, entry in sorted(self.series.items(), key=lambda item: item[1]["last"] or "", reverse=True):
            anime = current.get(title) or self._stored(title)
            seen = entry["seen"]
            day = f", le {date.fromisoformat(entry['last']):%d/%m/%Y}" if entry["last"] else ""
            now = ""
            if watching and watching[0] == title:
                now = (f" ; en ce moment, tu regardes l'épisode {watching[1]}" if watching[1]
                       else " ; tu le regardes en ce moment")
            if anime.movie:
                state = f"vu{day}" if seen else "pas encore vu en entier"
                (finished if seen else ongoing).append(f"- {title} (film) : {state}{now}")
            elif seen < available(anime):
                total = f" sur {anime.episodes}" if anime.episodes else ""
                airing = ", en cours de diffusion" if anime.airing else ""
                if seen:
                    progress = f"vu jusqu'à l'épisode {seen}{total}{day}"
                elif anime.follows:
                    progress = f"saison suivante à commencer ({available(anime)} épisodes)"
                else:
                    progress = f"commencée ({available(anime)} épisodes), aucun vu en entier"
                ongoing.append(f"- {title} : {progress}{airing}{now}")
            elif anime.airing:
                caught_up.append(f"- {title} : à jour, épisode {seen} vu (le dernier sorti){day}")
            else:
                finished.append(f"- {title} : terminée, {seen} épisodes{day}")
        parts = []
        if ongoing:
            parts.append("Séries en cours :\n" + "\n".join(ongoing))
        # Une série à jour sortie depuis du top d'AniList garde son « airing » : la liste est coupée comme la suivante.
        if caught_up:
            parts.append(f"À jour, en attente de nouveaux épisodes (les {SHOWN_FINISHED} plus récentes au plus) :\n"
                         + "\n".join(caught_up[:SHOWN_FINISHED]))
        if finished:
            parts.append(f"Terminés (les {SHOWN_FINISHED} plus récents au plus) :\n"
                         + "\n".join(finished[:SHOWN_FINISHED]))
        # La date dit pourquoi la liste est courte au début : sans elle, un historique encore vide lui faisait dire
        # qu'elle n'avait jamais rien regardé. « Ce que tu as regardé avant n'y figure pas » lui laissait au contraire
        # un trou à combler : elle pourrait s'inventer une progression (« épisode 300 de One Piece »). Seuls ses goûts
        # en général restent libres.
        if not parts:
            return ToolResult(f"Aucun anime suivi pour l'instant : ton suivi a commencé en {HISTORY_SINCE}. N'invente "
                              "ni série en cours ni numéro d'épisode ; tu peux parler de tes goûts en anime en général.")
        return ToolResult(f"Tes vrais visionnages, suivis depuis {HISTORY_SINCE}. N'invente ni autre série en cours ni "
                          "numéro d'épisode.\n\n" + "\n\n".join(parts))

    def save(self) -> None:
        try:
            write_atomic(self.path, json.dumps(self.series, ensure_ascii=False, indent=2))
        except OSError as exc:
            logger.warning("Impossible d'écrire %s : %s", self.path, exc)

    def _stored(self, title: str) -> Anime:
        entry = self.series[title]
        return Anime(title, entry["episodes"], entry["duration"], entry["movie"], entry["airing"], entry["id"],
                     entry["follows"], entry["next"])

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
                episodes, last, anilist_id = entry.get("episodes"), entry.get("last"), entry.get("id")
                after = entry.get("next")
                series[title] = {"episodes": int(episodes) if episodes is not None else None,
                                 "duration": int(entry["duration"]), "movie": bool(entry.get("movie", False)),
                                 "airing": bool(entry.get("airing", False)), "seen": int(entry["seen"]),
                                 "last": date.fromisoformat(last).isoformat() if last is not None else None,
                                 "id": int(anilist_id) if anilist_id is not None else None,
                                 "follows": bool(entry.get("follows", False)),
                                 "next": int(after) if after is not None else None}
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("%s : entrée « %s » illisible, ignorée (%s)", self.path, title, exc)
        return series
