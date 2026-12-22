"""Animes regardés par le bot pour son statut Discord : où il en est de chaque univers.

Un univers, c'est une série avec tout ce qui la suit ou la précède sur AniList (saisons, films entre deux saisons),
regardé dans l'ordre de sortie : tirer la saison 3 de Shingeki no Kyojin fait commencer l'univers par sa saison 1 (voir
PresenceSources.fetch_universe et PresenceManager.choose_anime). Comme un vrai spectateur, il suit quelques univers à la
fois (voir choose) : le plus souvent il en continue un (CONTINUE_CHANCE), sinon il en commence un nouveau, avec au plus
MAX_IN_PROGRESS univers en cours, dont en principe un seul avec une série de plus de LONG_SERIES épisodes (One Piece,
Naruto). Un univers fini n'est plus tiré ; une série en cours de diffusion revient quand de nouveaux épisodes sortent,
et un univers fini reprend quand une suite sort. Un épisode ne compte comme vu que s'il est allé jusqu'au bout (voir
PresenceManager._step) : après un /skip ou la nuit, il est repris.

Gardé dans anime_history.json : une entrée par étape (titre → infos, épisodes vus, univers), et une entrée « écartée »
pour ce qui ne se regarde pas (résumé, remontage ou autre doublon écarté par Claude, clip musical), pour ne pas le
tirer de nouveau. Les séries en diffusion sorties du top, les univers qu'AniList n'a pas pu décrire au tirage et les
liens de chaque univers (une suite sortie depuis) sont revus chaque jour (voir PresenceManager.check_anime). Claude
consulte le tout avec l'outil « mes_animes » (voir summary) quand on lui demande où il en est.
"""

from __future__ import annotations

import json
import logging
import random
from datetime import date
from pathlib import Path

from .files import set_aside, write_atomic
from .memory import ToolResult
from .presence_sources import Anime, universe_order

logger = logging.getLogger("chatbot.presence")

DEFAULT_EPISODES = 12  # épisodes disponibles quand AniList ne le précise pas
CONTINUE_CHANCE = 2 / 3  # chances de continuer un univers en cours plutôt que d'en commencer un
MAX_IN_PROGRESS = 3  # univers en cours au plus : au-delà, il en finit un avant d'en commencer un autre
# Épisodes au-delà desquels une série est longue : un seul univers qui en contient une en cours à la fois. Compté
# par série, pas sur tout l'univers : One Piece ne finit jamais, et en compter le total bloquerait Shingeki no
# Kyojin ou My Hero Academia (des saisons courtes, mais plus de 60 épisodes en tout) tant qu'il est en cours.
LONG_SERIES = 60
HISTORY_SINCE = "décembre 2026"  # arrivée de cet historique : aucun suivi précis avant
SHOWN_FINISHED = 10  # univers terminés (ou à jour) donnés par l'outil « mes_animes », les plus récents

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
        # Titre → infos de l'anime au dernier tirage, dernier épisode vu (« seen » : 0 si aucun encore), jour où il
        # l'a été (« last », AAAA-MM-JJ), univers (« universe » : titre de sa première étape connue), univers décrit
        # par AniList (« discovered »), et « skip » pour un anime écarté, qui n'est pas une étape.
        self.series: dict[str, dict] = self._load()

    # ------------------------------------------------------------ lecture

    def seen(self, title: str) -> int:
        """Dernier épisode vu jusqu'au bout (0 : aucun)."""
        entry = self.series.get(title)
        return entry["seen"] if entry else 0

    def universes(self) -> dict[str, list[str]]:
        """Univers → titres de ses étapes, dans l'ordre où il les regarde (ordre de sortie)."""
        groups: dict[str, list[str]] = {}
        for title, entry in self.series.items():
            if not entry["skip"]:
                groups.setdefault(entry["universe"], []).append(title)
        return {key: sorted(titles, key=lambda title: universe_order(self._stored(title)))
                for key, titles in groups.items()}

    def known_ids(self) -> tuple[set[int], set[int]]:
        """Identifiants AniList des étapes de l'historique, et des animes écartés."""
        kept = {entry["id"] for entry in self.series.values() if entry["id"] is not None and not entry["skip"]}
        skipped = {entry["id"] for entry in self.series.values() if entry["id"] is not None and entry["skip"]}
        return kept, skipped

    def unknown(self, animes: list[Anime]) -> list[Anime]:
        """Ceux de ces animes qui ne sont pas dans l'historique, ni comme étape ni comme écarté. Reconnus au titre et
        à l'identifiant : AniList change parfois un titre, et un anime renommé serait revu depuis l'épisode 1."""
        kept, skipped = self.known_ids()
        return [anime for anime in animes
                if anime.title not in self.series and anime.anilist_id not in kept | skipped]

    def members(self, ids: set[int]) -> list[tuple[Anime, bool]]:
        """Animes des univers auxquels appartiennent ces identifiants AniList, dans l'ordre de sortie, avec True pour
        un anime écarté : ce qui est déjà trié d'un univers qui s'agrandit (voir PresenceManager.main_story)."""
        keys = {entry["universe"] for entry in self.series.values() if entry["id"] in ids and entry["universe"]}
        found = [(self._stored(title), entry["skip"]) for title, entry in self.series.items()
                 if entry["universe"] in keys]
        return sorted(found, key=lambda item: universe_order(item[0]))

    def next_step(self, key: str, sources: list[Anime]) -> tuple[Anime, int] | None:
        """Étape à regarder dans cet univers et son premier épisode, ou None s'il est fini (ou à jour)."""
        return self._next(self.universes().get(key, []), {anime.title: anime for anime in sources})

    def ongoing(self, sources: list[Anime]) -> list[tuple[Anime, int]]:
        """Étape à regarder, et son premier épisode, de chaque univers en cours."""
        current = {anime.title: anime for anime in sources}
        return [step for titles in self.universes().values() if (step := self._next(titles, current))]

    def position(self, title: str) -> tuple[int, int]:
        """Place de cette étape dans son univers (à partir de 0) et nombre d'étapes : (0, 1) pour une série seule."""
        entry = self.series.get(title)
        titles = self.universes().get(entry["universe"], []) if entry and not entry["skip"] else []
        return (titles.index(title), len(titles)) if title in titles else (0, 1)

    def choose(self, sources: list[Anime]) -> tuple[Anime, int | None]:
        """Anime à regarder : (étape d'un univers en cours, premier épisode), ou (anime du top, None) pour un nouvel
        univers, à découvrir sur AniList avant de le commencer (voir PresenceManager.choose_anime). sources : le top."""
        current = {anime.title: anime for anime in sources}
        ongoing = [(titles, step) for titles in self.universes().values() if (step := self._next(titles, current))]
        new = self.unknown(sources)
        if any(self._longest(titles, current) > LONG_SERIES for titles, _ in ongoing):
            # Le reste de son univers n'est connu qu'après : seul l'anime tiré compte ici. Une saison courte de Bleach
            # ou un film de Dragon Ball tirés pendant One Piece passent donc, avec Bleach ou Dragon Ball Z dans leur
            # univers : rare, et accepté plutôt que de découvrir chaque univers avant de choisir.
            new = [anime for anime in new if available(anime) <= LONG_SERIES]
        if ongoing and (len(ongoing) >= MAX_IN_PROGRESS or not new or random.random() < CONTINUE_CHANCE):
            return random.choice(ongoing)[1]
        if new:
            return random.choice(new), None
        universes = self.universes()
        if not universes:
            return random.choice(sources), None
        titles = universes[random.choice(list(universes))]  # tout le top est vu : il revoit un univers depuis le début
        for title in titles:
            self.series[title]["seen"] = 0
        self.save()
        return self._next(titles, current)

    # ------------------------------------------------------------ écriture

    def add_universe(self, steps: list[Anime], skipped: list[Anime] = (), linked: set[int] = frozenset(),
                     discovered: bool = True) -> str | None:
        """Retient les étapes d'un univers (déjà connues : gardées telles quelles) et les animes écartés. linked :
        animes de l'historique (étapes ou écartés) auxquels il se rattache (univers qui s'agrandit). discovered : décrit
        par AniList ; sinon (AniList injoignable), il le sera à la vérification quotidienne. S'il touche plusieurs
        univers connus, ils n'en font qu'un (une saison commencée seule, quand AniList ne répondait pas, et les
        saisons d'avant) : réunis sous la même clé. Renvoie la clé de l'univers."""
        keys = [self.series[anime.title]["universe"] for anime in steps
                if anime.title in self.series and not self.series[anime.title]["skip"]]
        # Rattaché à un anime écarté (suite d'un récap) : même univers que lui.
        keys += [entry["universe"] for entry in self.series.values() if entry["id"] in linked and entry["universe"]]
        key = keys[0] if keys else (steps[0].title if steps else None)
        for entry in self.series.values():
            if entry["universe"] in keys:
                entry["universe"] = key
        added = [anime.title for anime in steps if anime.title not in self.series]
        for anime in steps:
            self.series.setdefault(anime.title, self._entry(anime, key, discovered))
        for anime in skipped:
            self.series.setdefault(anime.title, self._entry(anime, key, discovered, skip=True))
        if discovered and key is not None:
            for entry in self.series.values():
                if entry["universe"] == key:
                    entry["discovered"] = True
        if added:
            logger.info("Anime : univers « %s », étape(s) ajoutée(s) : %s.", key, ", ".join(added))
        self.save()
        return key

    def refresh(self, anime: Anime) -> None:
        """Infos à jour d'une étape tirée (liste d'AniList) : il pourra la continuer même sortie du top."""
        entry = self.series.get(anime.title)
        if entry is None or entry["skip"]:
            return
        fresh = self._info(anime)
        if any(entry[key] != value for key, value in fresh.items()):
            entry.update(fresh)
            self.save()

    def watched(self, title: str, episode: int | None, day: date | None = None) -> None:
        """Épisode vu jusqu'au bout (None : le film entier), ce jour-là (day, heure locale ; aujourd'hui par
        défaut). Un anime tiré avant cet historique est ignoré : rien ne dit qu'il avait vu les épisodes d'avant."""
        entry = self.series.get(title)
        if entry is None or entry["skip"]:
            return
        entry["seen"] = max(entry["seen"], episode or 1)
        entry["last"] = (day or date.today()).isoformat()
        anime = self._stored(title)
        if entry["seen"] >= available(anime):
            logger.info("Anime : « %s » %s.", title, "à jour" if anime.airing else "terminé")
        self.save()

    # ------------------------------------------------------------ vérification quotidienne

    def to_check(self, sources: list[Anime]) -> list[int]:
        """Identifiants AniList des séries en diffusion sorties du top (sources) : le bot n'en a plus de nouvelles,
        et sans vérification (voir update) leur nombre d'épisodes resterait figé, même saison finie."""
        top = {anime.title for anime in sources}
        return [entry["id"] for title, entry in self.series.items()
                if entry["airing"] and entry["id"] is not None and not entry["skip"] and title not in top]

    def update(self, animes: list[Anime]) -> None:
        """Met à jour les séries vérifiées sur AniList (voir to_check) : épisodes sortis, diffusion finie ou non. Une
        série à jour qui a de nouveaux épisodes redevient en cours ; une saison finie n'est plus « en attente »."""
        by_id = {anime.anilist_id: anime for anime in animes if anime.anilist_id is not None}
        changed = False
        for title, entry in self.series.items():
            anime = by_id.get(entry["id"])
            if anime is None or entry["skip"]:
                continue
            fresh = self._info(anime)
            if any(entry[key] != value for key, value in fresh.items()):
                entry.update(fresh)
                changed = True
                state = "toujours en diffusion" if anime.airing else "diffusion terminée"
                logger.info("Anime : « %s » vérifié sur AniList, %s épisode(s) sorti(s), %s.", title,
                            anime.episodes, state)
        if changed:
            self.save()

    def to_discover(self) -> list[int]:
        """Identifiant AniList de la première étape des univers qu'AniList n'a pas encore décrits (injoignable au
        tirage) : ils sont découverts à la vérification quotidienne, étapes d'avant comprises."""
        ids = []
        for titles in self.universes().values():
            if not any(self.series[title]["discovered"] for title in titles):
                ids += [self.series[title]["id"] for title in titles if self.series[title]["id"] is not None][:1]
        return ids

    def followed_ids(self) -> list[int]:
        """Identifiants AniList de tout ce que contiennent les univers décrits, écartés compris : une suite sortie
        depuis peut se rattacher à n'importe lequel (la saison 2 de Jujutsu Kaisen à la saison 1, pas au film qui l'a
        suivie ; une suite à un récap écarté)."""
        described = {entry["universe"] for entry in self.series.values() if entry["discovered"] and not entry["skip"]}
        return [entry["id"] for entry in self.series.values()
                if entry["id"] is not None and entry["universe"] in described]

    # ------------------------------------------------------------ outil « mes_animes »

    def summary(self, sources: list[Anime], watching: tuple[str, int | None] | None = None) -> ToolResult:
        """Résultat de l'outil « mes_animes » : univers en cours, à jour, puis terminés, les plus récents d'abord.
        sources : le top d'AniList (épisodes sortis à jour) ; watching : anime et épisode du statut en cours."""
        current = {anime.title: anime for anime in sources}
        ongoing, caught_up, finished = [], [], []
        for key, titles in self.universes().items():
            recent = max(self.series[title]["last"] or "" for title in titles)
            step = self._next(titles, current)
            if step:
                anime = step[0]
                ongoing.append((recent, self._ongoing_line(anime, titles, watching)))
                continue
            airing = [title for title in titles if self._anime(title, current).airing]
            if airing:
                title = airing[-1]
                caught_up.append((recent, f"- {title} : à jour, épisode {self.seen(title)} vu (le dernier sorti)"
                                          f"{self._day(title)}{self._where(title, titles, key)}"))
            else:
                single_movie = len(titles) == 1 and self._anime(titles[0], current).movie
                steps = f" ({len(titles)} étapes)" if len(titles) > 1 else ""
                day = f", le {date.fromisoformat(recent):%d/%m/%Y}" if recent else ""
                finished.append((recent, f"- {key}{' (film) : vu' if single_movie else ' : terminé'}{steps}{day}"))
        parts = []
        if ongoing:
            parts.append("Séries en cours :\n" + "\n".join(line for _, line in sorted(ongoing, reverse=True)))
        # Une série à jour sortie depuis du top d'AniList garde son « airing » : la liste est coupée comme la suivante.
        if caught_up:
            lines = [line for _, line in sorted(caught_up, reverse=True)][:SHOWN_FINISHED]
            parts.append(f"À jour, en attente de nouveaux épisodes (les {SHOWN_FINISHED} plus récentes au plus) :\n"
                         + "\n".join(lines))
        if finished:
            lines = [line for _, line in sorted(finished, reverse=True)][:SHOWN_FINISHED]
            parts.append(f"Terminés (les {SHOWN_FINISHED} plus récents au plus) :\n" + "\n".join(lines))
        # La date dit pourquoi la liste est courte au début : sans elle, un historique encore vide lui faisait dire
        # qu'elle n'avait jamais rien regardé. « Ce que tu as regardé avant n'y figure pas » lui laissait au contraire
        # un trou à combler : elle pourrait s'inventer une progression (« épisode 300 de One Piece »). Seuls ses goûts
        # en général restent libres.
        if not parts:
            return ToolResult(f"Aucun anime suivi pour l'instant : ton suivi a commencé en {HISTORY_SINCE}. N'invente "
                              "ni série en cours ni numéro d'épisode ; tu peux parler de tes goûts en anime en général.")
        return ToolResult(f"Tes vrais visionnages, suivis depuis {HISTORY_SINCE}. N'invente ni autre série en cours ni "
                          "numéro d'épisode.\n\n" + "\n\n".join(parts))

    def _ongoing_line(self, anime: Anime, titles: list[str], watching: tuple[str, int | None] | None) -> str:
        title, seen = anime.title, self.seen(anime.title)
        if anime.movie:
            progress = "(film) : pas encore vu en entier"
        elif seen:
            total = f" sur {anime.episodes}" if anime.episodes else ""
            progress = f": vu jusqu'à l'épisode {seen}{total}{self._day(title)}"
        elif titles.index(title) > 0:
            progress = f": à commencer ({available(anime)} épisodes)"
        else:
            progress = f": commencée ({available(anime)} épisodes), aucun vu en entier"
        airing = ", en cours de diffusion" if anime.airing and not anime.movie else ""
        now = ""
        if watching and watching[0] == title:
            now = f" ; en ce moment, tu regardes l'épisode {watching[1]}" if watching[1] else " ; tu le regardes en ce moment"
        return f"- {title} {progress}{airing}{self._where(title, titles, self.series[title]['universe'])}{now}"

    @staticmethod
    def _where(title: str, titles: list[str], key: str) -> str:
        return f" — étape {titles.index(title) + 1} sur {len(titles)} de « {key} »" if len(titles) > 1 else ""

    def _day(self, title: str) -> str:
        last = self.series[title]["last"]
        return f", le {date.fromisoformat(last):%d/%m/%Y}" if last else ""

    # ------------------------------------------------------------ internes

    def _next(self, titles: list[str], current: dict[str, Anime]) -> tuple[Anime, int] | None:
        """Première étape pas vue en entier et son épisode suivant ; une série seulement à jour d'une diffusion en
        cours compte comme vue (il attend la suite)."""
        for title in titles:
            anime = self._anime(title, current)
            if self.seen(title) < available(anime):
                return anime, self.seen(title) + 1
        return None

    def _longest(self, titles: list[str], current: dict[str, Anime]) -> int:
        return max(available(self._anime(title, current)) for title in titles)

    def _anime(self, title: str, current: dict[str, Anime]) -> Anime:
        """Infos à jour (liste d'AniList) quand l'étape y est encore : une série en diffusion a peut-être de nouveaux
        épisodes. Sinon, celles gardées."""
        return current.get(title) or self._stored(title)

    @staticmethod
    def _info(anime: Anime) -> dict:
        return {"episodes": anime.episodes, "duration": anime.duration, "movie": anime.movie, "airing": anime.airing,
                "id": anime.anilist_id, "released": list(anime.released) if anime.released else None}

    def _entry(self, anime: Anime, universe: str, discovered: bool, skip: bool = False) -> dict:
        return {**self._info(anime), "seen": 0, "last": None, "universe": universe, "discovered": discovered,
                "skip": skip}

    def save(self) -> None:
        try:
            write_atomic(self.path, json.dumps(self.series, ensure_ascii=False, indent=2))
        except OSError as exc:
            logger.warning("Impossible d'écrire %s : %s", self.path, exc)

    def _stored(self, title: str) -> Anime:
        entry = self.series[title]
        return Anime(title, entry["episodes"], entry["duration"], entry["movie"], entry["airing"], entry["id"],
                     tuple(entry["released"]) if entry["released"] else None)

    def _load(self) -> dict[str, dict]:
        """Historique enregistré. Un fichier illisible est mis de côté, pour pouvoir le réparer ; une entrée abîmée
        (fichier modifié à la main) est ignorée, avec un avertissement."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"le fichier contient un {type(data).__name__} au lieu d'un dictionnaire")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.error("%s illisible (%s) : les animes repartent de zéro. %s", self.path, exc, set_aside(self.path))
            return {}
        series = {}
        for title, entry in data.items():
            try:
                episodes, last, anilist_id = entry.get("episodes"), entry.get("last"), entry.get("id")
                released = entry.get("released")
                series[title] = {
                    "episodes": int(episodes) if episodes is not None else None,
                    "duration": int(entry["duration"]), "movie": bool(entry.get("movie", False)),
                    "airing": bool(entry.get("airing", False)), "seen": int(entry["seen"]),
                    "last": date.fromisoformat(last).isoformat() if last is not None else None,
                    "id": int(anilist_id) if anilist_id is not None else None,
                    "released": [int(part) for part in released][:3] if released else None,
                    # Entrée d'avant les univers : une série seule, à décrire par AniList.
                    "universe": str(entry.get("universe") or title), "discovered": bool(entry.get("discovered")),
                    "skip": bool(entry.get("skip", False)),
                }
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("%s : entrée « %s » illisible, ignorée (%s)", self.path, title, exc)
        return series
