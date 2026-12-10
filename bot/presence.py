"""Statut Discord du bot : l'anime qu'il regarde, la musique qu'il écoute, le jeu auquel il joue…

Chaque statut est tiré au sort selon PRESENCE_WEIGHTS, avec sa propre durée (quelques épisodes,
quelques morceaux, une session de jeu…) ; à la fin, un nouveau statut est tiré. Pendant la nuit
(PRESENCE_NIGHT), le bot est absent.

Absent, le bot ne répond pas avant son retour ; en « Ne pas déranger », il répond au bout de
quelques minutes (voir wait_turn). S'il était en pleine conversation dans son salon, il prévient
d'abord qu'il s'absente (voir departure_note et ChatBot.on_status_change).

Le statut en cours est gardé dans presence_state.json : après un redémarrage, le bot le reprend
là où il en serait s'il ne s'était pas arrêté (voir restore). Les animes sont suivis dans l'ordre, série par
série (voir anime_history.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING

import discord

from .anime_history import AnimeHistory
from .anime_history import available as available_episodes
from .memory import ToolResult
from .presence_sources import Anime, Game, PresenceSources, SourceError, Track, Universe

if TYPE_CHECKING:
    from discord.ext import commands

    from .claude_client import ClaudeClient
    from .config import Settings

logger = logging.getLogger("chatbot.presence")

UTC = timezone.utc  # datetime.UTC n'existe qu'à partir de Python 3.11
SOURCES_REFRESH_INTERVAL = 24 * 3600  # secondes
CUSTOM_STATUS_MAX_LENGTH = 128  # limite de Discord
RECENT_CUSTOM_STATUSES = 4  # statuts personnalisés récents, à ne pas répéter
# Variété : chances des derniers types de statut tirés, du plus récent au plus ancien (0 : exclu).
# Les deux derniers ne peuvent pas revenir, le troisième revient deux fois moins souvent.
RECENT_KIND_FACTORS = (0, 0, 0.5)
GAME_ATTEMPTS = 8  # jeux essayés avant d'abandonner (fiche introuvable, jeu pas sorti, pour adultes…)
DND_REPLY_MINUTES = (5, 15)  # délai de réponse en « Ne pas déranger »

# Durée de chaque statut, tirée au sort entre ces bornes.
ANIME_EPISODES = (1, 5)
NEW_UNIVERSE_ATTEMPTS = 3  # animes tirés au plus pour trouver un nouvel univers à regarder (voir choose_anime)
MUSIC_TRACKS = (6, 20)
MINUTES = {  # en minutes
    "jeu": (45, 120),
    "en_ligne": (15, 45),
    "pensee": (30, 90),
    "absent": (10, 60),
    "ne_pas_deranger": (30, 90),
}

WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


class Kind(Enum):
    # Les valeurs sont les noms utilisés dans PRESENCE_WEIGHTS.
    ANIME = "anime"
    MUSIC = "musique"
    THOUGHT = "pensee"
    GAME = "jeu"
    ONLINE = "en_ligne"
    DND = "ne_pas_deranger"
    IDLE = "absent"
    NIGHT = "nuit"  # absent automatiquement pendant PRESENCE_NIGHT, jamais tiré au sort


@dataclass(frozen=True)
class Status:
    kind: Kind
    title: str | None = None    # anime, jeu, pensée, ou raison d'une absence
    track: Track | None = None  # musique en cours
    episode: int | None = None  # épisode en cours (None pour un film)
    details: str | None = None  # présentation du jeu, pour Claude uniquement
    episodes: int | None = None  # épisodes de l'anime sortis jusqu'ici (None : inconnu)
    airing: bool = False  # anime en cours de diffusion : son dernier épisode sorti n'est pas la fin
    follows: bool = False  # étape d'un univers qui suit ce qu'il a déjà vu (voir anime_history.py)
    sequel: bool = False  # une étape suit dans son univers : le dernier épisode n'est pas la fin de l'histoire

    def activity(self) -> discord.BaseActivity | None:
        if self.kind is Kind.ANIME:
            state = f"Épisode {self.episode}" if self.episode else None
            return discord.Activity(type=discord.ActivityType.watching, name=self.title, state=state)
        if self.kind is Kind.MUSIC:
            return discord.Activity(type=discord.ActivityType.listening,
                                    name=f"{self.track.title} de {self.track.artist}")
        if self.kind is Kind.GAME:
            return discord.Game(name=self.title)
        if self.title:  # pensée, ou raison d'une absence
            return discord.CustomActivity(name=self.title)
        return None

    def discord_status(self) -> discord.Status:
        if self.kind is Kind.DND:
            return discord.Status.dnd
        if self.kind in (Kind.IDLE, Kind.NIGHT):
            return discord.Status.idle
        return discord.Status.online

    @property
    def available(self) -> bool:
        return self.kind not in (Kind.DND, Kind.IDLE, Kind.NIGHT)

    def unavailability(self) -> str:
        """Pourquoi le bot ne répondait pas, vu de lui-même (statut absent ou Ne pas déranger)."""
        reason = f" (statut affiché : « {self.title} »)" if self.title else ""
        if self.kind is Kind.NIGHT:
            return "absente pour la nuit"
        if self.kind is Kind.DND:
            return f"en « Ne pas déranger »{reason}"
        return f"absente{reason}"

    def describe(self) -> str | None:
        """Ce que fait le bot, vu de lui-même (None : en ligne, sans activité)."""
        reason = f" (statut affiché : « {self.title} »)" if self.title else ""
        if self.kind is Kind.ANIME:
            if not self.episode and self.follows:  # film entre deux saisons (Kimetsu no Yaiba : Mugen Ressha-hen)
                return f"tu regardes le film « {self.title} », la suite de ce que tu as déjà vu"
            if not self.episode:  # film
                return f"tu regardes l'anime « {self.title} »"
            # Les séries se regardent dans l'ordre depuis l'épisode 1 (voir anime_history.py).
            total = f" sur {self.episodes}" if self.episodes else ""
            season = " de cette saison" if self.follows else ""
            if self.episode == 1 and self.follows:
                seen = "tu commences cette saison, après avoir vu ce qui la précède"
            elif self.episode == 1:
                seen = "tu commences la série"
            elif self.episode == 2:
                seen = f"tu as déjà vu le premier{season}"
            else:
                seen = f"tu as déjà vu les {self.episode - 1} précédents{season}"
            if self.episode == self.episodes:
                seen += ", et c'est le dernier sorti pour l'instant" if self.airing else ", et c'est le dernier"
            return f"tu regardes l'épisode {self.episode}{total} de l'anime « {self.title} » ({seen})"
        if self.kind is Kind.MUSIC:
            return f"tu écoutes « {self.track.title} » de {self.track.artist}"
        if self.kind is Kind.GAME:
            details = f" (présentation du jeu sur Steam : {self.details})" if self.details else ""
            return f"tu joues à « {self.title} » sur Steam{details}"
        if self.kind is Kind.THOUGHT:
            return f"tu affiches le statut personnalisé « {self.title} »"
        if self.kind is Kind.DND:
            return f"tu es en « Ne pas déranger »{reason}"
        if self.kind is Kind.IDLE:
            return f"tu es absente{reason}"
        if self.kind is Kind.NIGHT:
            return "tu es absente pour la nuit"
        return None

    def label(self) -> str:
        """Le statut tel qu'il s'affiche sur Discord, pour les administrateurs (/skip)."""
        reason = f" (« {self.title} »)" if self.title else ""
        if self.kind is Kind.ANIME:
            episode = f"l'épisode {self.episode} de " if self.episode else ""
            return f"regarde {episode}« {self.title} »"
        if self.kind is Kind.MUSIC:
            return f"écoute « {self.track.title} » de {self.track.artist}"
        if self.kind is Kind.GAME:
            return f"joue à « {self.title} »"
        if self.kind is Kind.THOUGHT:
            return f"pensée du moment « {self.title} »"
        if self.kind is Kind.DND:
            return f"Ne pas déranger{reason}"
        if self.kind in (Kind.IDLE, Kind.NIGHT):
            return f"absent{reason}"
        return "en ligne, sans activité"

    def to_dict(self) -> dict:
        data = {"kind": self.kind.value, "title": self.title, "episode": self.episode, "details": self.details,
                "track": asdict(self.track) if self.track else None, "episodes": self.episodes,
                "airing": self.airing or None, "follows": self.follows or None,
                "sequel": self.sequel or None}
        return {key: value for key, value in data.items() if value is not None}

    @classmethod
    def from_dict(cls, data: dict) -> Status:
        track = Track(**data["track"]) if data.get("track") else None
        return cls(Kind(data["kind"]), title=data.get("title"), track=track,
                   episode=data.get("episode"), details=data.get("details"), episodes=data.get("episodes"),
                   airing=bool(data.get("airing", False)), follows=bool(data.get("follows", False)),
                   sequel=bool(data.get("sequel", False)))


# Un statut et sa durée en secondes. Un anime ou une musique en enchaîne plusieurs (un par épisode
# ou par morceau) : c'est le « programme » du statut.
Step = tuple[Status, float]


def format_duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d}" if minutes % 60 else f"{minutes // 60} h"


class PresenceManager:
    def __init__(self, bot: commands.Bot, claude: ClaudeClient, settings: Settings):
        self.bot = bot
        self.claude = claude
        self.settings = settings
        self.weights = {Kind(name): weight for name, weight in settings.presence_weights.items()}
        self.sources = PresenceSources(
            settings.history_file.with_name("presence_sources.json"),
            settings.deezer_playlists,
        )
        self.status = Status(Kind.ONLINE)
        self.program: list[Step] = []  # étapes restantes du statut en cours
        self.step_end = datetime.min.replace(tzinfo=UTC)  # fin de l'étape en cours (UTC)
        self.status_end: datetime | None = None  # fin du statut en cours, toutes étapes comprises
        self.recent_custom: deque[str] = deque(maxlen=RECENT_CUSTOM_STATUSES)
        self.recent_kinds: deque[Kind] = deque(maxlen=len(RECENT_KIND_FACTORS))  # derniers types tirés
        self.state_file = settings.history_file.with_name("presence_state.json")
        self.anime_history = AnimeHistory(settings.history_file.with_name("anime_history.json"))
        self._tasks: list[asyncio.Task] = []
        self._changed = asyncio.Event()  # déclenché à chaque changement de statut (voir wait_turn)
        self._step_lock = asyncio.Lock()  # /skip et la boucle ne changent pas le statut en même temps
        self._wake = asyncio.Event()  # réveille la boucle après un /skip

    def start(self) -> None:
        if self.is_night(datetime.now(self.settings.timezone)):
            self.status = Status(Kind.NIGHT)  # démarrage la nuit : absent dès le premier message
        else:
            self.restore()
        self._tasks.append(asyncio.create_task(self._run()))

    # ------------------------------------------------------------ sauvegarde

    def save(self) -> None:
        """Garde le statut en cours et la suite de son programme, pour les reprendre au redémarrage."""
        data = {
            "saved_at": datetime.now(UTC).isoformat(),
            "status": self.status.to_dict(),
            "step_end": self.step_end.isoformat(),
            "status_end": self.status_end.isoformat() if self.status_end else None,
            "program": [[status.to_dict(), seconds] for status, seconds in self.program],
            "recent_custom": list(self.recent_custom),
            "recent_kinds": [kind.value for kind in self.recent_kinds],
        }
        tmp = self.state_file.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            logger.warning("Impossible d'écrire %s : %s", self.state_file, exc)

    def restore(self) -> None:
        """Reprend le statut d'avant le redémarrage, là où il en serait s'il avait continué
        pendant l'arrêt (un anime avance d'autant d'épisodes). Un statut terminé entre-temps,
        coupé par la nuit, ou désactivé depuis dans PRESENCE_WEIGHTS laisse place à un nouveau."""
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.recent_custom.extend(data.get("recent_custom", []))
            self.recent_kinds.extend(Kind(value) for value in data.get("recent_kinds", []))
            status = Status.from_dict(data["status"])
            program = [(Status.from_dict(step), float(seconds)) for step, seconds in data.get("program", [])]
            saved_at = datetime.fromisoformat(data["saved_at"])
            step_end = datetime.fromisoformat(data["step_end"])
            status_end = datetime.fromisoformat(data["status_end"]) if data.get("status_end") else None
            if any(date and date.tzinfo is None for date in (saved_at, step_end, status_end)):
                # Fichier modifié à la main : comparée à l'heure actuelle, une telle date lèverait TypeError.
                raise ValueError("date sans fuseau horaire")
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            logger.warning("%s illisible, ignoré : %s", self.state_file, exc)
            return

        now = datetime.now(UTC)
        if self.weights.get(status.kind, 0) <= 0:
            return  # nuit, ou statut désactivé depuis dans PRESENCE_WEIGHTS
        if night := self.settings.presence_night:
            if self.next_hour(saved_at.astimezone(self.settings.timezone), night[0]) <= now:
                return  # une nuit est passée depuis : le statut s'est arrêté avec elle
        while step_end <= now and program:
            self.watched(status)  # fini pendant l'arrêt
            status, seconds = program.pop(0)
            step_end += timedelta(seconds=seconds)
        if step_end <= now:
            self.watched(status)
            return
        self.status, self.program, self.step_end, self.status_end = status, program, step_end, status_end
        logger.info("Statut d'avant le redémarrage repris : %s, encore %s.", status.describe() or "en ligne",
                    format_duration((step_end - now).total_seconds() * self.settings.presence_speed))

    def stop(self) -> None:
        for task in self._tasks:
            task.cancel()

    def prompt_note(self) -> str | None:
        """Ligne ajoutée au début du message envoyé à Claude."""
        description = self.status.describe()
        if not description:
            return None
        if self.status_end and self.status.kind is not Kind.NIGHT:
            now = datetime.now(UTC)
            speed = self.settings.presence_speed
            total = format_duration((self.status_end - now).total_seconds() * speed)
            if not self.program:
                # Dernier de la série : describe le dit déjà.
                if self.status.kind is Kind.ANIME and self.status.episode and self.status.episode != self.status.episodes:
                    description += " (le dernier épisode que tu comptes regarder)"
                elif self.status.kind is Kind.MUSIC:
                    description += " (le dernier morceau que tu comptes écouter)"
                description += f", encore pendant environ {total}"
            else:
                # Anime ou musique : l'épisode (ou le morceau) en cours n'est qu'une partie du programme.
                current = format_duration((self.step_end - now).total_seconds() * speed)
                if self.status.kind is Kind.ANIME:
                    description += (f" (fin de l'épisode dans environ {current}) ; tu comptes regarder "
                                    f"jusqu'à l'épisode {self.program[-1][0].episode}, encore environ {total} en tout")
                else:
                    description += (f" (fin du morceau dans environ {current}) ; encore {len(self.program)} "
                                    f"morceau(x) après celui-ci, environ {total} de musique en tout")
        return f"[ton statut Discord : {description}]"

    @property
    def available(self) -> bool:
        return self.status.available

    async def wait_turn(self) -> None:
        """Attend que le bot puisse répondre : dès qu'il redevient disponible, ou, en « Ne pas
        déranger », au bout d'un délai tiré au sort (DND_REPLY_MINUTES)."""
        loop = asyncio.get_running_loop()
        deadline: float | None = None
        while not self.available:
            changed = self._changed
            timeout = None
            if self.status.kind is Kind.DND:
                if deadline is None:
                    minutes = random.uniform(*DND_REPLY_MINUTES)
                    deadline = loop.time() + minutes * 60 / self.settings.presence_speed
                timeout = deadline - loop.time()
                if timeout <= 0:
                    return
            try:
                await asyncio.wait_for(changed.wait(), timeout)
            except asyncio.TimeoutError:
                return

    def late_note(self, status: Status, several: bool) -> str:
        """Indique à Claude qu'il répond en retard, et pourquoi."""
        now = datetime.now(self.settings.timezone).strftime("%H:%M")
        subject = "Ces messages sont arrivés" if several else "Ce message est arrivé"
        return f"[{subject} pendant que tu étais {status.unavailability()} ; tu y réponds seulement maintenant, à {now}.]"

    def departure_note(self) -> str:
        """Demande à Claude de prévenir le salon qu'il s'absente (statut qui vient de changer)."""
        now = datetime.now(self.settings.timezone).strftime("%H:%M")
        return (f"[Il est {now} et tu passes à l'instant à ce statut, alors qu'une conversation est en cours "
                "dans le salon. Préviens en un court message, dans ton style et dans le fil de la discussion, "
                "que tu t'absentes, en accord avec ton statut. Ne pose pas de question : tu ne verras "
                "pas la réponse tout de suite.]")

    async def apply(self) -> None:
        """Envoie le statut à Discord (aussi rappelé après une reconnexion, qui l'efface)."""
        try:
            await self.bot.change_presence(activity=self.status.activity(), status=self.status.discord_status())
        except Exception as exc:  # déconnecté : on_ready le renverra
            logger.warning("Statut Discord non appliqué : %s", exc)

    # ------------------------------------------------------------ boucles

    async def _run(self) -> None:
        self.sources.load_cache()
        await self.sources.refresh()
        await self.check_anime()
        self._tasks.append(asyncio.create_task(self._refresh_loop()))
        await self.bot.wait_until_ready()
        while True:
            try:
                async with self._step_lock:
                    wake = await self._step()
            except Exception:
                logger.exception("Erreur inattendue dans la gestion du statut")
                wake = datetime.now(UTC) + timedelta(minutes=1)
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), max(1.0, (wake - datetime.now(UTC)).total_seconds()))
            except asyncio.TimeoutError:
                pass

    async def skip(self) -> Status | None:
        """Abandonne le statut en cours (programme compris) et en tire un nouveau tout de suite.

        Renvoie le nouveau statut, ou None la nuit : le bot dort, il n'y a rien à passer."""
        async with self._step_lock:
            if self.status.kind is Kind.NIGHT or self.is_night(datetime.now(self.settings.timezone)):
                return None
            logger.info("Statut passé avant sa fin.")
            self.program = []
            self.step_end = datetime.min.replace(tzinfo=UTC)
            await self._step(skipped=True)
        self._wake.set()  # la boucle recalcule son prochain réveil
        return self.status

    def remaining(self) -> str | None:
        """Durée restante du statut en cours, programme compris (None : inconnue)."""
        if self.status_end is None:
            return None
        seconds = (self.status_end - datetime.now(UTC)).total_seconds() * self.settings.presence_speed
        return format_duration(seconds)

    async def _refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(SOURCES_REFRESH_INTERVAL)
            try:
                await self.sources.refresh()
            except Exception:
                logger.exception("Erreur inattendue pendant la mise à jour des listes de statuts")
            await self.check_anime()

    async def check_anime(self) -> None:
        """Vérifie sur AniList, une fois par jour avec les listes : les séries en diffusion sorties du top 500 (sans
        cela, le bot ne saurait pas qu'elles ont de nouveaux épisodes, ou que leur saison est finie), les univers
        qu'AniList n'a pas pu décrire au tirage, et les liens de tout ce que contient chaque univers, pour une suite
        sortie depuis : peu de nouvelles saisons entrent dans le top 500. AniList qui ne répond pas : rien ne change,
        nouvel essai le lendemain."""
        try:
            if ids := self.anime_history.to_check(self.sources.anime):
                self.anime_history.update(await self.sources.fetch_anime_by_ids(ids))
            for anilist_id in self.anime_history.to_discover():
                await self.add_universe(anilist_id)
            if ids := self.anime_history.followed_ids():
                kept, skipped = self.anime_history.known_ids()
                if new := sorted(await self.sources.fetch_links(ids) - kept - skipped):
                    # Lus d'un coup (une requête par lot de 50) : une suite annoncée, pas encore sortie, n'est pas
                    # découverte, sans quoi chacune coûterait des requêtes chaque jour jusqu'à sa sortie.
                    out = sorted(a.anilist_id for a in await self.sources.fetch_anime_by_ids(new) if a.anilist_id)
                    for anilist_id in out:
                        kept, skipped = self.anime_history.known_ids()
                        if anilist_id not in kept | skipped:  # pas déjà ajouté avec l'univers d'un autre lien
                            await self.add_universe(anilist_id)
        except SourceError as exc:
            logger.warning("Animes : vérification impossible sur AniList (%s).", exc)
        except Exception:  # réponse d'une forme inattendue : au démarrage, ne pas arrêter la gestion du statut
            logger.exception("Animes : réponse inattendue d'AniList.")

    async def add_universe(self, anilist_id: int) -> str | None:
        """Découvre sur AniList l'univers de cet anime, en fait trier l'histoire principale par Claude (voir
        main_story) et l'ajoute à l'historique (étapes nouvelles seulement) ; renvoie sa clé. Lève SourceError."""
        kept, skipped = self.anime_history.known_ids()
        universe = await self.sources.fetch_universe(anilist_id, kept, skipped)
        linked = universe.linked | ({anilist_id} & kept)  # tiré seul (AniList injoignable), décrit plus tard
        steps, dropped = await self.main_story(universe, linked)
        return self.anime_history.add_universe(steps, dropped + universe.clips, linked)

    async def main_story(self, universe: Universe, linked: set[int]) -> tuple[list[Anime], list[Anime]]:
        """(étapes, écartés) parmi les étapes possibles d'un univers : Claude garde l'histoire principale et écarte
        résumés, remontages et autres doublons, en sachant ce qui en est déjà trié (univers qui s'agrandit). Un seul
        anime d'un univers nouveau : rien à trier. Claude injoignable ou réponse inutilisable : tout est gardé, dans
        l'ordre de sortie ; un doublon regardé de temps en temps ne gêne personne. linked : animes de
        l'historique auxquels l'univers se rattache, étapes ou écartés (suite d'un récap)."""
        # Déjà dans l'historique (étape tirée seule avant d'être décrite, ou renommée depuis sur AniList, d'où aussi
        # l'identifiant) : déjà trié, et gardé tel quel.
        kept, skipped = self.anime_history.known_ids()
        candidates = [anime for anime in universe.candidates
                      if anime.title not in self.anime_history.series and anime.anilist_id not in kept | skipped]
        known = self.anime_history.members(linked)
        if not candidates or (len(candidates) == 1 and not known):
            return candidates, []
        known_lines = [f"- {anime.anilist_id} : {anime.title}"
                       f" ({anime.released[0] if anime.released else 'date inconnue'}) : {'écarté' if skip else 'gardé'}"
                       for anime, skip in known]
        answer = await self.claude.main_story([universe.lines[anime.anilist_id] for anime in candidates],
                                              known_lines)
        if answer is None:
            return candidates, []
        steps = [anime for anime in candidates if anime.anilist_id in answer]
        if not steps and not known:  # tout écarté d'un univers nouveau : réponse sans doute fausse
            logger.warning("Anime : Claude a écarté tout l'univers de « %s », tout est gardé.", candidates[0].title)
            return candidates, []
        dropped = [anime for anime in candidates if anime.anilist_id not in answer]
        if dropped:
            logger.info("Anime : écarté(s) par Claude (résumés, remontages…) : %s.",
                        ", ".join(anime.title for anime in dropped))
        return steps, dropped

    async def choose_anime(self) -> tuple[Anime, int]:
        """Anime à regarder et premier épisode. Pour un nouvel univers, il est d'abord découvert sur AniList, et
        commence par sa première étape sortie : tirer la saison 3 fait commencer par la saison 1. Tiré sans rien à
        regarder (résumé écarté par Claude, ou suite d'un univers déjà fini), un autre est essayé, NEW_UNIVERSE_ATTEMPTS
        fois au plus ; ensuite, un univers en cours, sinon un anime du top encore inconnu, commencé seul (jamais un
        anime écarté). AniList injoignable : un univers en cours, sinon l'anime tiré seul, décrit plus tard par la
        vérification quotidienne."""
        for _ in range(NEW_UNIVERSE_ATTEMPTS):
            anime, first = self.anime_history.choose(self.sources.anime)
            if first is not None:
                return anime, first
            if anime.anilist_id is None:
                break
            try:
                key = await self.add_universe(anime.anilist_id)
            except Exception as exc:  # SourceError, ou réponse d'une forme inattendue
                if isinstance(exc, SourceError):
                    logger.warning("Anime : univers de « %s » pas découvert sur AniList (%s).", anime.title, exc)
                else:  # bug possible : la trace complète est gardée
                    logger.exception("Anime : univers de « %s » pas découvert, erreur inattendue.", anime.title)
                if ongoing := self.anime_history.ongoing(self.sources.anime):
                    return random.choice(ongoing)
                break
            if key is not None and (step := self.anime_history.next_step(key, self.sources.anime)):
                return step
        if anime.title in self.anime_history.series:
            # Plusieurs tirages sans rien à regarder : le dernier est déjà dans l'historique (écarté, ou relié à un
            # univers fini). Jamais lancé tel quel : un écarté n'avance pas. Un univers en cours, sinon un autre anime
            # du top encore inconnu, commencé seul.
            if ongoing := self.anime_history.ongoing(self.sources.anime):
                return random.choice(ongoing)
            if fresh := [a for a in self.sources.anime if a.title not in self.anime_history.series]:
                anime = random.choice(fresh)
        key = self.anime_history.add_universe([anime], discovered=False)
        return self.anime_history.next_step(key, self.sources.anime) or (anime, 1)

    async def _step(self, skipped: bool = False) -> datetime:
        """Passe à l'étape suivante quand la précédente est finie (ou abandonnée avec /skip : skipped) ; renvoie
        l'heure du prochain réveil."""
        night = self.settings.presence_night
        now = datetime.now(UTC)
        local = now.astimezone(self.settings.timezone)
        if now >= self.step_end and not skipped:
            self.watched(self.status)  # allé jusqu'au bout : ni coupé par la nuit, ni abandonné avec /skip

        if self.is_night(local):
            if self.status.kind is not Kind.NIGHT:
                # Coupure nette : le statut en cours s'arrête, un nouveau sera tiré au réveil.
                self.program = []
                self.status_end = None
                await self.set_status(Status(Kind.NIGHT))
            self.step_end = self.next_hour(local, night[1])
            return self.step_end

        if now >= self.step_end:
            if not self.program:
                self.program = await self.draw()
                self.recent_kinds.append(self.program[0][0].kind)  # celui affiché (en ligne si un jeu échoue…)
                total = sum(seconds for _, seconds in self.program)
                self.status_end = now + timedelta(seconds=total)
                logger.info("Nouveau statut pour %s.", format_duration(total * self.settings.presence_speed))
            status, seconds = self.program.pop(0)
            self.step_end = now + timedelta(seconds=seconds)
            await self.set_status(status, skipped)

        if night:
            return min(self.step_end, self.next_hour(local, night[0]))
        return self.step_end

    # ------------------------------------------------------------ tirage

    async def draw(self) -> list[Step]:
        """Tire un nouveau statut et son programme (durées divisées par PRESENCE_SPEED)."""
        available = {kind: weight for kind, weight in self.weights.items() if weight > 0 and self.has_source(kind)}
        # Les derniers types tirés reviennent moins, ou pas (voir RECENT_KIND_FACTORS), tant qu'il reste un autre choix.
        for recent, factor in zip(reversed(self.recent_kinds), RECENT_KIND_FACTORS):
            if recent not in available:
                continue
            if factor == 0 and len(available) > 1:
                del available[recent]
            elif factor > 0:
                available[recent] *= factor
        kind = random.choices(list(available), weights=list(available.values()))[0] if available else Kind.ONLINE
        speed = self.settings.presence_speed

        if kind is Kind.ANIME:
            anime, first = await self.choose_anime()
            self.anime_history.refresh(anime)
            index, count = self.anime_history.position(anime.title)  # place dans son univers
            follows, sequel = index > 0, index < count - 1
            if anime.movie:  # un film en plusieurs parties dure le temps de toutes ses parties
                movie = Status(kind, title=anime.title, follows=follows, sequel=sequel)
                return [(movie, (anime.episodes or 1) * anime.duration * 60 / speed)]
            count = min(random.randint(*ANIME_EPISODES), available_episodes(anime) - first + 1)
            return [(Status(kind, title=anime.title, episode=n, episodes=anime.episodes, airing=anime.airing,
                            follows=follows, sequel=sequel),
                     anime.duration * 60 / speed) for n in range(first, first + count)]

        if kind is Kind.MUSIC:
            count = min(random.randint(*MUSIC_TRACKS), len(self.sources.music))
            tracks = random.sample(self.sources.music, count)
            return [(Status(kind, track=t), t.duration / speed) for t in tracks]

        seconds = random.randint(*MINUTES[kind.value]) * 60 if kind.value in MINUTES else 0
        if kind is Kind.GAME:
            game = await self.pick_game()
            if game is None:
                return [(Status(Kind.ONLINE), seconds / speed)]
            return [(Status(kind, title=game.name, details=game.description), seconds / speed)]
        if kind in (Kind.THOUGHT, Kind.IDLE, Kind.DND):
            text = await self.write_custom_status(kind, seconds)
            if kind is Kind.THOUGHT and not text:
                kind = Kind.ONLINE  # pensée impossible à écrire : en ligne, sans activité
            return [(Status(kind, title=text), seconds / speed)]
        return [(Status(kind), seconds / speed)]

    async def pick_game(self) -> Game | None:
        """Jeu au hasard parmi les meilleures ventes de Steam, en écartant les jeux pas sortis ou pour adultes."""
        for appid in random.sample(self.sources.games, min(GAME_ATTEMPTS, len(self.sources.games))):
            try:
                game = await self.sources.game_details(appid)
            except SourceError as exc:
                logger.warning("Fiche du jeu Steam %s illisible : %s", appid, exc)
                return None
            if game:
                return game
            logger.info("Jeu Steam %s écarté (introuvable, pas un jeu, pas sorti ou pour adultes).", appid)
        return None

    async def write_custom_status(self, kind: Kind, seconds: int) -> str | None:
        local = datetime.now(self.settings.timezone)
        now = f"{WEEKDAYS[local.weekday()]} {local.strftime('%d/%m/%Y, %H:%M')}"
        text = await self.claude.write_custom_status(
            kind.value, now, format_duration(seconds), list(self.recent_custom), CUSTOM_STATUS_MAX_LENGTH,
        )
        if text:
            self.recent_custom.append(text)
        return text

    def has_source(self, kind: Kind) -> bool:
        if kind is Kind.ANIME:
            return bool(self.sources.anime)
        if kind is Kind.MUSIC:
            return bool(self.sources.music)
        if kind is Kind.GAME:
            return bool(self.sources.games)
        return True

    def watched(self, status: Status) -> None:
        """Retient un épisode d'anime (ou un film) regardé jusqu'au bout, pour reprendre la série à la suite."""
        if status.kind is Kind.ANIME and status.title:
            self.anime_history.watched(status.title, status.episode, datetime.now(self.settings.timezone).date())

    def anime_summary(self) -> ToolResult:
        """Résultat de l'outil « mes_animes » de Claude : où le bot en est de ses séries, épisode en cours compris."""
        watching = (self.status.title, self.status.episode) if self.status.kind is Kind.ANIME else None
        return self.anime_history.summary(self.sources.anime, watching)

    async def set_status(self, status: Status, skipped: bool = False) -> None:
        """skipped : le statut précédent a été abandonné avant sa fin avec /skip."""
        before, self.status = self.status, status
        self._changed.set()  # réveille les réponses en attente
        self._changed = asyncio.Event()
        logger.info("Statut Discord : %s", status.describe() or "en ligne, sans activité")
        self.save()
        await self.apply()
        self.bot.dispatch("status_change", before, status, skipped)  # appelle on_status_change du bot

    # ------------------------------------------------------------ nuit

    def is_night(self, local: datetime) -> bool:
        if not self.settings.presence_night:
            return False
        start, end = self.settings.presence_night
        if start < end:
            return start <= local.hour < end
        return local.hour >= start or local.hour < end  # nuit à cheval sur minuit (ex. 23-6)

    @staticmethod
    def next_hour(local: datetime, hour: int) -> datetime:
        """Prochain passage à hour:00, en UTC."""
        candidate = local.replace(hour=hour, minute=0, second=0, microsecond=0)
        if candidate <= local:
            candidate += timedelta(days=1)
        return candidate.astimezone(UTC)
