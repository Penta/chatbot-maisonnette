"""Animes, musiques et jeux réels pour le statut Discord, lus sur AniList, Deezer et Steam."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp

logger = logging.getLogger("chatbot.presence")

ANILIST_URL = "https://graphql.anilist.co"
ANILIST_FIELDS = ("id title { romaji } format status episodes duration nextAiringEpisode { episode } "
                  "startDate { year month day } "
                  "relations { edges { relationType node { id format startDate { year month day } } } }")
# Formats des étapes d'un univers, regardées dans l'ordre de sortie (voir fetch_universe) : séries et films (comme
# celui de Kimetsu no Yaiba entre deux saisons), OVA et épisodes spéciaux. Reliés comme « suite » ou « précédent », ils
# sont sur la trame : Zoku Owarimonogatari est une OVA, la fin de Shingeki no Kyojin (The Final Season - Kanketsu-hen)
# deux épisodes spéciaux. Une histoire annexe ou un récap est relié autrement, et n'est pas suivi (voir
# UNIVERSE_RELATIONS et universe_steps). Seuls les clips musicaux ne sont pas regardés.
STEP_FORMATS = ("TV", "TV_SHORT", "ONA", "OVA", "SPECIAL", "MOVIE")
# Liens qui font un univers : la trame principale. Les spin-offs, histoires annexes, parodies ou récaps (« SIDE_STORY »,
# « SPIN_OFF », « SUMMARY »…) n'en font pas partie : Detective Conan ou Fate entraîneraient sinon des dizaines d'entrées.
UNIVERSE_RELATIONS = ("PREQUEL", "SEQUEL")
MAX_UNIVERSE_MEDIA = 60  # animes lus au plus pour un univers
MAX_UNIVERSE_STEPS = 30  # étapes gardées au plus, les premières sorties
# Requêtes au plus pour découvrir un univers, une par « niveau » de suites : Monogatari en demande 9. Une de plus que
# la limite d'AniList (30 par minute) fait passer au secours (voir PresenceManager.choose_anime).
MAX_UNIVERSE_REQUESTS = 20
SHORT_SERIES = 13  # épisodes au plus d'une version TV d'un film, écartée comme doublon (voir universe_steps)
ANILIST_QUERY = """
query ($page: Int) {
  Page(page: $page, perPage: 50) {
    media(type: ANIME, sort: POPULARITY_DESC, isAdult: false) { %s }
  }
}
""" % ANILIST_FIELDS
# Animes précis, par identifiant (voir fetch_media), 50 au plus par requête ; pas de contenu pour adultes, comme le top.
ANILIST_IDS_QUERY = """
query ($ids: [Int]) {
  Page(perPage: 50) {
    media(id_in: $ids, type: ANIME, isAdult: false) { %s }
  }
}
""" % ANILIST_FIELDS
ANIME_PAGES = 10  # 10 pages de 50 : le top 500 des animes les plus populaires
# Les tops Deezer contiennent 100 titres.
DEEZER_TRACKS_URL = "https://api.deezer.com/playlist/{}/tracks?limit=100"
# Recherche de la boutique Steam (celle du site, sans clé) : meilleures ventes en France, jeux seulement
# (category1=998, sans DLC ni logiciels). Elle donne le nom et l'image de chaque jeu, pas son identifiant :
# il est lu dans l'adresse de l'image (…/apps/<identifiant>/…).
STEAM_SEARCH_URL = "https://store.steampowered.com/search/results/"
STEAM_TOP_GAMES = 500  # assez pour varier, assez connus pour que les membres en parlent
STEAM_PAGE_SIZE = 100
_STEAM_APPID = re.compile(r"/apps/(\d+)/")
STEAM_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
# Descripteurs de contenu Steam écartés : 3 = contenu sexuel réservé aux adultes,
# 4 = nudité ou contenu sexuel fréquents (1 = « un peu de nudité » reste accepté).
STEAM_EXCLUDED_DESCRIPTORS = {3, 4}
STEAM_DESCRIPTION_MAX_LENGTH = 300
DEFAULT_TRACK_DURATION = 180  # secondes, si Deezer n'indique pas la durée
DEFAULT_EPISODE_DURATION = 24  # minutes, si AniList n'indique pas la durée
TIMEOUT = aiohttp.ClientTimeout(total=30)


class SourceError(Exception):
    """Lecture d'une source impossible."""


@dataclass(frozen=True)
class Anime:
    title: str
    episodes: int | None  # épisodes déjà sortis (None : inconnu)
    duration: int         # minutes par épisode
    movie: bool = False   # film ou épisode unique : affiché sans numéro d'épisode
    airing: bool = False  # en cours de diffusion : d'autres épisodes sortiront (voir anime_history)
    anilist_id: int | None = None  # pour retrouver la série sur AniList une fois sortie du top
    released: tuple[int, int, int] | None = None  # date de sortie (mois et jour à 0 s'ils manquent) : ordre d'un univers


@dataclass(frozen=True)
class Game:
    name: str
    description: str | None  # présentation courte de la boutique Steam


@dataclass(frozen=True)
class Track:
    title: str
    artist: str
    duration: int  # secondes


async def get_json(session: aiohttp.ClientSession, method: str, url: str, **kwargs) -> dict:
    try:
        async with session.request(method, url, **kwargs) as response:
            if response.status in (401, 403):
                raise SourceError(f"accès refusé (HTTP {response.status})")
            if response.status != 200:
                raise SourceError(f"réponse HTTP {response.status}")
            return await response.json(content_type=None)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        raise SourceError(type(exc).__name__) from None


def release_date(media: dict) -> tuple[int, int, int] | None:
    """Date de sortie d'une réponse d'AniList (mois et jour à 0 s'ils manquent), ou None si l'année manque."""
    date = media.get("startDate") or {}
    if not isinstance(date.get("year"), int):
        return None
    return date["year"], date.get("month") or 0, date.get("day") or 0


def parse_anime(m: dict) -> Anime | None:
    """Anime d'une réponse d'AniList, ou None s'il n'est pas regardable (pas encore sorti, sans titre, ou en
    diffusion sans date du prochain épisode)."""
    title = (m.get("title") or {}).get("romaji")
    if not title:
        return None
    status = m.get("status")
    if status == "NOT_YET_RELEASED":
        return None
    episodes = m.get("episodes")  # total prévu, pas forcément tous sortis
    if status in ("RELEASING", "HIATUS"):
        # En cours de diffusion : seuls les épisodes déjà sortis comptent. Sans date du
        # prochain épisode (pause), on ne sait pas lesquels sont sortis : anime écarté.
        next_episode = (m.get("nextAiringEpisode") or {}).get("episode")
        if not next_episode or next_episode <= 1:
            return None
        episodes = next_episode - 1
    # Film, ou épisode spécial unique déjà terminé : affiché sans numéro d'épisode.
    # Une série qui n'a encore qu'un épisode sorti garde le sien.
    movie = m.get("format") == "MOVIE" or (status == "FINISHED" and episodes == 1)
    anilist_id = m.get("id") if isinstance(m.get("id"), int) else None
    return Anime(title, episodes, m.get("duration") or DEFAULT_EPISODE_DURATION, movie,
                 airing=status in ("RELEASING", "HIATUS"), anilist_id=anilist_id, released=release_date(m))


def linked_ids(m: dict) -> list[int]:
    """Identifiants des animes reliés à celui-ci dans un même univers (voir UNIVERSE_RELATIONS)."""
    edges = (m.get("relations") or {}).get("edges") or []
    return [edge["node"]["id"] for edge in edges
            if isinstance(edge, dict) and edge.get("relationType") in UNIVERSE_RELATIONS
            and isinstance(edge.get("node"), dict) and isinstance(edge["node"].get("id"), int)]


def universe_steps(media: dict[int, dict], kept: set[int] = frozenset(), skipped: set[int] = frozenset()
                   ) -> tuple[list[Anime], list[Anime]]:
    """Étapes regardables d'un univers (séries et films sortis), dans l'ordre de sortie, et animes écartés.

    Écartés, dans l'ordre de sortie : une version alternative (lien « ALTERNATIVE » d'AniList) d'une étape gardée
    (le film Mugen Ressha-hen et sa version TV, Dragon Ball Z et son remontage Dragon Ball Kai), et une étape dont
    toutes les étapes précédentes sont écartées (Unlimited Blade Works 2nd Season, après la version alternative
    écartée). Pour Fate, une seule version de l'histoire est donc regardée, la première sortie. Exception : une série
    de plus de SHORT_SERIES épisodes qui reprend seulement des films est gardée, elle les prolonge (Dragon Ball Super,
    après les films Kami to Kami et Fukkatsu no « F »). Écartée aussi, une étape tirée d'une étape gardée (lien
    « PARENT » : films de montage, récaps), sans entraîner ce qui la suit. kept et skipped : étapes déjà gardées ou
    écartées de l'historique, pour un univers qui s'agrandit."""
    candidates = sorted(((anime, m) for m in media.values()
                         if m.get("format") in STEP_FORMATS and (anime := parse_anime(m))),
                        key=lambda item: universe_order(item[0]))
    candidate_ids = {anime.anilist_id for anime, _ in candidates}
    movies = {anime.anilist_id for anime, _ in candidates if anime.movie}
    kept, skipped = set(kept), set(skipped)
    steps, dropped = [], []
    for anime, m in candidates:
        edges = [edge for edge in (m.get("relations") or {}).get("edges") or [] if isinstance(edge, dict)
                 and isinstance(edge.get("node"), dict) and isinstance(edge["node"].get("id"), int)]
        alternatives = {edge["node"]["id"] for edge in edges if edge.get("relationType") == "ALTERNATIVE"} & kept
        before = {edge["node"]["id"] for edge in edges if edge.get("relationType") == "PREQUEL"}
        before &= candidate_ids | kept | skipped  # un clip qui relie deux saisons n'est pas une étape
        # Une vraie série qui reprend des films les prolonge (Dragon Ball Super, après Kami to Kami et Fukkatsu no
        # « F ») : gardée. Une version TV courte d'un film (Mugen Ressha-hen en 7 épisodes) reste un doublon.
        extends = not anime.movie and (anime.episodes or 0) > SHORT_SERIES and alternatives <= movies
        # Tiré d'une étape gardée (lien « PARENT ») sans en suivre une déjà gardée : films de montage de Gundam
        # (1981-82), récap. Écarté, mais « couvert » par l'étape d'origine : ce qui le suit (Z Gundam, après le film
        # III) reste une vraie suite. AniList met aussi « PARENT » sur un vrai film nouveau, comme Kara no Kyoukai:
        # Mirai Fukuin ; lui suit une étape gardée (Shuushou), sortie avant : il est gardé.
        derived = {edge["node"]["id"] for edge in edges if edge.get("relationType") == "PARENT"} & kept
        if derived and not before & kept:
            dropped.append(anime)
        elif (alternatives and not extends) or (before and before <= skipped):
            skipped.add(anime.anilist_id)
            dropped.append(anime)
        else:
            kept.add(anime.anilist_id)
            steps.append(anime)
    # Clips rencontrés (ils peuvent relier des saisons) : écartés eux aussi, pour que la vérification quotidienne ne
    # les prenne pas chaque jour pour une suite inconnue.
    dropped += [anime for m in media.values() if m.get("format") not in STEP_FORMATS and (anime := parse_anime(m))]
    return steps[:MAX_UNIVERSE_STEPS], dropped


def universe_order(anime: Anime) -> tuple:
    """Ordre de sortie ; sans date, à la fin ; à égalité, par identifiant puis titre."""
    return anime.released or (9999, 0, 0), anime.anilist_id or 0, anime.title


class PresenceSources:
    """Listes téléchargées au démarrage puis une fois par jour, gardées en cache sur le disque.

    Si une source ne répond pas, sa liste précédente (ou celle du cache) est conservée."""

    def __init__(self, cache_file: Path, deezer_playlists: tuple[int, ...]):
        self.cache_file = cache_file
        self.deezer_playlists = deezer_playlists
        self.anime: list[Anime] = []
        self.music: list[Track] = []
        self.games: list[int] = []  # identifiants des meilleures ventes de Steam en France

    def load_cache(self) -> None:
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            # Ancien cache, sans « movie » : un seul épisode y voulait dire « film ».
            self.anime = [Anime(**{"movie": a.get("episodes") == 1, **a,
                                   "released": tuple(a["released"]) if a.get("released") else None})
                          for a in data.get("anime", [])]
            self.music = [Track(**t) for t in data.get("music", [])]
            # « top_games » : l'ancienne liste « games », toute la boutique Steam, est ignorée.
            self.games = [g for g in data.get("top_games", []) if isinstance(g, int)]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as exc:  # AttributeError : entrée qui n'est pas une fiche
            logger.warning("Cache des statuts %s illisible, ignoré : %s", self.cache_file, exc)

    def save_cache(self) -> None:
        data = {"anime": [asdict(a) for a in self.anime], "music": [asdict(t) for t in self.music],
                "top_games": self.games}
        try:
            # Sans indentation : le fichier n'est pas fait pour être lu.
            self.cache_file.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        except OSError as exc:
            logger.warning("Impossible d'écrire le cache des statuts %s : %s", self.cache_file, exc)

    async def refresh(self) -> None:
        sources = [("anime", "Animes (AniList)", self.fetch_anime), ("music", "Musiques (Deezer)", self.fetch_music),
                   ("games", "Jeux (Steam)", self.fetch_games)]
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            for attr, label, fetch in sources:
                try:
                    items = await fetch(session)
                    if not items:
                        raise SourceError("liste vide")
                except SourceError as exc:
                    logger.warning("%s : lecture impossible (%s), %d élément(s) conservé(s).",
                                   label, exc, len(getattr(self, attr)))
                except Exception:
                    # Réponse d'une forme inattendue : sans ce filet, les autres sources seraient perdues, et
                    # au démarrage (PresenceManager._run) toute la gestion du statut s'arrêterait.
                    logger.exception("%s : réponse inattendue, %d élément(s) conservé(s).",
                                     label, len(getattr(self, attr)))
                else:
                    setattr(self, attr, items)
                    logger.info("%s : %d élément(s).", label, len(items))
        self.save_cache()

    @staticmethod
    async def fetch_anime(session: aiohttp.ClientSession) -> list[Anime]:
        anime: dict[str, Anime] = {}
        for page in range(1, ANIME_PAGES + 1):
            data = await get_json(session, "POST", ANILIST_URL,
                                  json={"query": ANILIST_QUERY, "variables": {"page": page}})
            try:
                media = data["data"]["Page"]["media"]
            except (KeyError, TypeError):
                raise SourceError("réponse inattendue") from None
            for m in media:
                if item := parse_anime(m):
                    anime[item.title] = item
        return list(anime.values())

    @staticmethod
    async def fetch_anime_by_ids(ids: list[int]) -> list[Anime]:
        """État actuel de ces séries sur AniList, même sorties du top (voir PresenceManager.check_anime). Une
        série introuvable, ou en pause sans date du prochain épisode, est absente de la liste. Lève SourceError."""
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            return [item for m in await PresenceSources.fetch_media(session, ids) if (item := parse_anime(m))]

    @staticmethod
    async def fetch_media(session: aiohttp.ClientSession, ids: list[int]) -> list[dict]:
        """Réponses brutes d'AniList pour ces animes, par lots de 50. Lève SourceError."""
        media = []
        for start in range(0, len(ids), 50):
            data = await get_json(session, "POST", ANILIST_URL,
                                  json={"query": ANILIST_IDS_QUERY, "variables": {"ids": ids[start:start + 50]}})
            try:
                media += [m for m in data["data"]["Page"]["media"] if isinstance(m, dict)]
            except (KeyError, TypeError):
                raise SourceError("réponse inattendue") from None
        return media

    @staticmethod
    async def fetch_universe(start: int, kept: set[int] = frozenset(), skipped: set[int] = frozenset()
                             ) -> tuple[list[Anime], list[Anime], set[int]]:
        """Univers d'un anime : tout ce qui s'y rattache par les liens « suite » et « précédent », de proche en proche
        (une requête par niveau). Les animes déjà dans l'historique
        (kept : ses
        étapes, skipped : ceux qu'il a écartés) ne sont pas relus.

        Renvoie (étapes, écartés, étapes connues auxquelles il se rattache). Les étapes sont les séries et films sortis
        (STEP_FORMATS), dans l'ordre de sortie ; sont écartés (voir universe_steps) les versions alternatives d'une étape
        gardée, comme la version TV du film Mugen Ressha-hen (Kimetsu no Yaiba) ou Dragon Ball Kai, remontage de
        Dragon Ball Z. Lève SourceError."""
        media: dict[int, dict] = {}
        linked: set[int] = set()
        asked: set[int] = set()
        frontier = [start]
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            for _ in range(MAX_UNIVERSE_REQUESTS):
                frontier = [i for i in frontier if i not in asked][:MAX_UNIVERSE_MEDIA - len(media)]
                if not frontier:
                    break
                asked.update(frontier)
                following = []
                for m in await PresenceSources.fetch_media(session, frontier):
                    if not isinstance(m.get("id"), int) or m["id"] in media:
                        continue
                    media[m["id"]] = m
                    for other in linked_ids(m):
                        if other in kept:
                            linked.add(other)
                        elif other not in skipped and other not in media and other not in asked \
                                and other not in following:
                            following.append(other)
                frontier = following
        steps, dropped = universe_steps(media, kept, skipped)
        return steps, dropped, linked

    @staticmethod
    async def fetch_links(ids: list[int]) -> set[int]:
        """Animes reliés (suite, précédent) à ceux-ci, d'après AniList : une suite sortie depuis y apparaît. Lève
        SourceError."""
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            return {other for m in await PresenceSources.fetch_media(session, ids) for other in linked_ids(m)}

    async def fetch_music(self, session: aiohttp.ClientSession) -> list[Track]:
        """Titres de toutes les playlists lisibles. Une playlist illisible (supprimée, numéro faux, panne) est
        ignorée et nommée dans le journal ; erreur seulement si aucune ne répond."""
        tracks: dict[int, Track] = {}  # par identifiant Deezer : un titre présent dans deux tops ne compte qu'une fois
        errors: dict[int, SourceError] = {}
        for playlist in self.deezer_playlists:
            try:
                data = await get_json(session, "GET", DEEZER_TRACKS_URL.format(playlist))
                tracks.update(self._playlist_tracks(data))
            except SourceError as exc:
                errors[playlist] = exc
        if errors and len(errors) == len(self.deezer_playlists):
            # Aucune playlist lue : sans doute Deezer en panne, pas les numéros. refresh l'écrit une seule fois
            # dans le journal et garde la liste précédente.
            raise SourceError(" ; ".join(f"playlist {playlist} : {exc}" for playlist, exc in errors.items()))
        for playlist, exc in errors.items():
            logger.warning("Musiques (Deezer) : playlist %s illisible (%s), ignorée. "
                           "Vérifier DEEZER_PLAYLISTS si cela dure.", playlist, exc)
        return list(tracks.values())

    @staticmethod
    def _playlist_tracks(data) -> dict[int, Track]:
        """Titres d'une réponse Deezer, par identifiant. Réponse d'une forme inattendue : SourceError."""
        if not isinstance(data, dict):
            raise SourceError("réponse inattendue")
        if "error" in data:  # Deezer signale ses erreurs avec un code HTTP 200
            error = data["error"]
            raise SourceError(error.get("message", "erreur") if isinstance(error, dict) else "erreur")
        tracks: dict[int, Track] = {}
        try:
            for t in data.get("data", []):
                if t.get("id") and t.get("title") and t.get("artist", {}).get("name"):
                    tracks[t["id"]] = Track(t["title"], t["artist"]["name"], t.get("duration") or DEFAULT_TRACK_DURATION)
        except (AttributeError, TypeError, KeyError):
            raise SourceError("réponse inattendue") from None
        return tracks

    @staticmethod
    async def fetch_games(session: aiohttp.ClientSession) -> list[int]:
        """Identifiants des STEAM_TOP_GAMES meilleures ventes de Steam en France (jeux seulement), page par page."""
        games: dict[int, None] = {}  # dans l'ordre, sans doublon (le classement peut bouger entre deux pages)
        for start in range(0, STEAM_TOP_GAMES, STEAM_PAGE_SIZE):
            params = {"filter": "topsellers", "category1": "998", "cc": "fr", "json": "1",
                      "start": str(start), "count": str(STEAM_PAGE_SIZE)}
            data = await get_json(session, "GET", STEAM_SEARCH_URL, params=params)
            items = data.get("items") if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise SourceError("réponse inattendue")
            for item in items:
                logo = item.get("logo") if isinstance(item, dict) else None
                if isinstance(logo, str) and (match := _STEAM_APPID.search(logo)):
                    games[int(match.group(1))] = None
            if len(items) < STEAM_PAGE_SIZE:
                break  # fin du classement
        return list(games)[:STEAM_TOP_GAMES]

    @staticmethod
    async def game_details(appid: int) -> Game | None:
        """Fiche d'un jeu sur la boutique, ou None s'il ne convient pas (introuvable, pas un jeu, pas sorti, pour adultes).
        Réponse d'une forme inattendue (Steam répond parfois « null ») : SourceError."""
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            data = await get_json(session, "GET", STEAM_DETAILS_URL,
                                  params={"appids": str(appid), "l": "french", "cc": "fr"})
        try:
            return PresenceSources._game(data.get(str(appid)) or {})
        except (AttributeError, TypeError):
            raise SourceError("réponse inattendue") from None

    @staticmethod
    def _game(entry: dict) -> Game | None:
        info = entry.get("data") if entry.get("success") else None
        if not info or info.get("type") != "game" or not info.get("name"):
            return None
        if (info.get("release_date") or {}).get("coming_soon"):
            return None
        descriptors = set((info.get("content_descriptors") or {}).get("ids") or [])
        try:
            adult = int(info.get("required_age") or 0) >= 18
        except ValueError:
            adult = False
        if adult or descriptors & STEAM_EXCLUDED_DESCRIPTORS:
            return None
        description = html.unescape(info.get("short_description") or "").strip()
        return Game(info["name"], description[:STEAM_DESCRIPTION_MAX_LENGTH] or None)
