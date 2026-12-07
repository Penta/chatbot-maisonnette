"""Registre des membres vus par le bot (noms, anciens pseudos, réglages de la mémoire), dans un fichier JSON."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path

from .files import write_atomic

logger = logging.getLogger("chatbot.members")

# Version 2 : mémoire à activer soi-même avec /memoire (depuis la 5.11). Version 3 : plus aucune fiche
# pour un membre qui ne l'a pas activée (voir _remove_old_files). Version 4 : « memory » vaut null tant que le
# membre n'a rien choisi, et suit alors MEMORY_DEFAULT (voir _unchosen).
FILE_VERSION = 4
# Dates des modifications faites à la main avec /memoire (voir MemoryStore.edited), rangé à côté du registre.
# Depuis la 5.11, toute désactivation de la mémoire y laisse la date de sa fiche (voir MemoryStore.forget).
EDITS_FILE = "modifications.json"
_EDITED_MEMBER = re.compile(r"^membres/(\d+)\.md$")
# Noms Discord d'un membre : nom d'utilisateur (unique), nom d'affichage, pseudo sur le serveur.
NAME_KEYS = ("username", "global_name", "nickname")
# Anciens pseudos gardés par membre, du plus ancien au plus récent.
MAX_FORMER_NAMES = 5


class MemberRegistry:
    """Garde, pour chaque membre vu (auteur d'un message lu par le bot, ou membre mentionné), ses noms
    actuels et ses anciens pseudos, et s'il a activé la mémoire (désactivée par défaut).

    Le fichier n'est réécrit que si quelque chose change : pas d'écriture à chaque message.

    « memory » : True ou False quand le membre a choisi avec /memoire, None tant qu'il n'a rien choisi ; il suit
    alors default_memory (MEMORY_DEFAULT)."""

    def __init__(self, file_path: Path, default_memory: bool = False):
        self.file_path = file_path
        self.default_memory = default_memory
        # Raison pour laquelle le fichier est illisible, ou None. Repartir d'un registre vide oublierait
        # qui a désactivé la mémoire : la mémoire est alors coupée, et le fichier n'est jamais réécrit.
        self.broken: str | None = None
        # Version écrite à chaque sauvegarde : 2 tant que les anciennes fiches n'ont pas pu être effacées,
        # pour que l'effacement soit retenté au démarrage suivant (voir _remove_old_files).
        self._version = FILE_VERSION
        self._data: dict[str, dict] = self._load()
        self._save_lock = asyncio.Lock()
        # Dernière sauvegarde ratée (disque plein, droits) : le fichier est en retard sur _data. La
        # suivante, quelle qu'elle soit, réécrit tout et rattrape ce retard.
        self._unsaved = False

    # ------------------------------------------------------------------ accès

    def get(self, member_id: int | str) -> dict | None:
        return self._data.get(str(member_id))

    def members(self) -> dict[str, dict]:
        """Tous les membres connus, par identifiant."""
        return self._data

    def memory_enabled(self, member_id: int | str) -> bool:
        """La mémoire est activée pour ce membre : par lui avec /memoire, ou par défaut (MEMORY_DEFAULT) s'il n'a
        rien choisi. Sinon, rien n'est noté sur lui."""
        entry = self.get(member_id)
        if entry is None:
            return False
        return self.default_memory if entry["memory"] is None else entry["memory"]

    async def see(self, member_id: int, username: str, global_name: str | None,
                  nickname: str | None = None, in_guild: bool = True) -> None:
        """Enregistre un membre ou met ses noms à jour ; un nom remplacé rejoint les anciens pseudos.

        in_guild=False (message privé) : le pseudo sur le serveur n'est pas connu, il reste inchangé."""
        names = {"username": username, "global_name": global_name or None}
        if in_guild:
            names["nickname"] = nickname or None
        key = str(member_id)
        entry = self._data.get(key)
        if entry is None:
            self._data[key] = {
                **{name_key: None for name_key in NAME_KEYS}, **names,
                "former_names": [], "memory": None,
                "first_seen": datetime.now().strftime("%Y-%m-%d"),
            }
            logger.info("Nouveau membre dans le registre : %s (%s)", display_name(self._data[key]), key)
            await self._save()
            return
        old_names = [entry[name_key] for name_key in NAME_KEYS if entry[name_key]]
        changed = False
        for name_key, value in names.items():
            if entry[name_key] != value:
                entry[name_key] = value
                changed = True
        if not changed:
            return
        current = {entry[name_key] for name_key in NAME_KEYS if entry[name_key]}
        former = [name for name in entry["former_names"] if name not in current]
        for name in old_names:
            if name not in current and name not in former:
                former.append(name)
        entry["former_names"] = former[-MAX_FORMER_NAMES:]
        logger.info("Noms mis à jour dans le registre : %s (%s)", display_name(entry), key)
        await self._save()

    async def set_memory(self, member_id: int | str, enabled: bool) -> bool:
        """Le membre active ou désactive la mémoire : son choix, gardé même si MEMORY_DEFAULT change. Renvoie
        False si le réglage n'a pas pu être enregistré : il s'applique quand même, mais serait perdu à un
        redémarrage avant la prochaine sauvegarde réussie."""
        if (entry := self.get(member_id)) is None:
            return True
        if entry["memory"] != enabled:
            entry["memory"] = enabled
            logger.info("Mémoire %s pour %s (%s)", "activée" if enabled else "désactivée", display_name(entry), member_id)
        elif not self._unsaved:
            return True
        return await self._save()

    # ------------------------------------------------------------ internes

    def _load(self) -> dict[str, dict]:
        if not self.file_path.exists():
            return {}
        try:
            # -sig : BOM laissé par certains éditeurs Windows (Bloc-notes) après une correction à la main.
            raw = json.loads(self.file_path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict) or not isinstance(raw.get("members"), dict):
                raise ValueError("« members » absent ou n'est pas un dictionnaire")
            version = raw.get("version")
            if version not in (2, 3, FILE_VERSION):
                raise ValueError(f"format {version!r} inconnu (attendu : {FILE_VERSION})")
            data = {key: self._sanitize(key, value) for key, value in raw["members"].items()}
        except (ValueError, OSError) as exc:  # JSON invalide, mauvais encodage ou structure inattendue
            self.broken = str(exc)
            logger.error("Registre des membres illisible (%s) : mémoire des membres coupée jusqu'à sa "
                         "réparation. Corrige %s puis redémarre le bot ; le supprimer oublierait les choix de "
                         "chacun : la mémoire suivrait MEMORY_DEFAULT pour tous.", exc, self.file_path)
            return {}
        if version == 2 and not self._remove_old_files(data):
            self._version = 2  # refait au prochain démarrage ; d'ici là, rien n'est noté dans une fiche à effacer
        elif version != FILE_VERSION:
            self._unchosen(data)
        if version != FILE_VERSION:
            try:
                write_atomic(self.file_path, json.dumps({"version": self._version, "members": data},
                                                        ensure_ascii=False, indent=2))
            except OSError as exc:  # refait au prochain démarrage
                logger.error("Impossible de sauvegarder le registre des membres : %s", exc)
        return data

    def _unchosen(self, data: dict[str, dict]) -> None:
        """Passage à la version 4, une seule fois : « memory » faux voulait dire « pas activée », sans dire si
        le membre l'avait désactivée lui-même ou n'avait rien choisi. Seul le premier cas laisse une trace : la
        date de sa fiche dans EDITS_FILE (voir MemoryStore.forget). Les autres n'ont rien choisi, et suivent
        désormais MEMORY_DEFAULT. Fichier des dates illisible : dans le doute, personne n'est changé. Sans nouvel
        essai au démarrage suivant : la première modification avec /memoire remplace ce fichier, sans les
        anciennes dates (voir MemoryStore._load_edits), et ceux qui ont dit non seraient pris pour sans choix.

        Limite : la 5.10 (mémoire activée par défaut, à désactiver soi-même) ne datait rien. Un membre qui l'avait
        désactivée alors est pris pour un membre sans choix : .env.exemple et le README le signalent à
        l'administrateur, avant MEMORY_DEFAULT=on. Une date sans désactivation (anciennes notes retirées
        avant la 5.14) fait au contraire garder la mémoire désactivée : dans le doute, rien n'est activé."""
        try:
            edits = json.loads((self.file_path.parent / EDITS_FILE).read_text(encoding="utf-8-sig"))
            if not isinstance(edits, dict):
                raise ValueError(f"le fichier contient un {type(edits).__name__} au lieu d'un dictionnaire")
        except FileNotFoundError:
            edits = {}
        except (OSError, ValueError) as exc:
            logger.warning("Registre des membres : %s illisible (%s), impossible de savoir qui a désactivé la "
                           "mémoire. Elle reste désactivée pour tous ceux qui ne l'ont pas activée, même avec "
                           "MEMORY_DEFAULT=on : à eux de l'activer avec /memoire.", EDITS_FILE, exc)
            return
        chose = {match.group(1) for name in edits if (match := _EDITED_MEMBER.match(str(name)))}
        unchosen = [key for key, entry in data.items() if entry["memory"] is False and key not in chose]
        for key in unchosen:
            data[key]["memory"] = None
        logger.info("Registre des membres : %d membre(s) sans choix pour la mémoire, qui suivent désormais "
                    "MEMORY_DEFAULT ; %d l'ont désactivée eux-mêmes.", len(unchosen),
                    sum(1 for entry in data.values() if entry["memory"] is False))

    def _remove_old_files(self, data: dict[str, dict]) -> bool:
        """Passage à la version 3, une seule fois : efface les fiches écrites avant la 5.11 (mémoire alors
        activée par défaut) sur les membres qui ne l'ont pas activée depuis. Rika ne s'en servait plus, et
        personne ne pouvait les lire. Fait à la conversion seulement : un registre perdu ou illisible, où
        plus personne n'a activé la mémoire, n'efface jamais les fiches.

        Renvoie False si une fiche n'a pas pu être effacée : à refaire. Un membre sans choix (None) est arrivé depuis
        ce premier essai : sa fiche, permise par MEMORY_DEFAULT, n'est pas ancienne."""
        directory = self.file_path.parent / "membres"
        removed = 0
        for path in sorted(directory.glob("*.md")) if directory.is_dir() else []:
            entry = data.get(path.stem)
            if not path.stem.isdigit() or (entry is not None and entry["memory"] is not False):
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                logger.error("Impossible d'effacer l'ancienne fiche %s : %s", path, exc)
                return False
        logger.info("Registre des membres : %d ancienne(s) fiche(s) effacée(s), sur des membres qui n'ont "
                    "pas activé la mémoire.", removed)
        return True

    @staticmethod
    def _sanitize(key: str, value) -> dict:
        """Une entrée du fichier, complétée si besoin. ValueError si elle est illisible, ou si on ne sait
        pas si la mémoire est activée : mieux vaut que l'administrateur corrige le fichier."""
        if not isinstance(value, dict) or not isinstance(value.get("username"), str):
            raise ValueError(f"membre {key} : entrée illisible")
        if value.get("memory", False) is not None and not isinstance(value.get("memory"), bool):
            raise ValueError(f"membre {key} : « memory » doit valoir true, false ou null")
        entry = {name_key: value.get(name_key) if isinstance(value.get(name_key), str) else None for name_key in NAME_KEYS}
        former = value.get("former_names")
        entry["former_names"] = [n for n in former if isinstance(n, str)] if isinstance(former, list) else []
        entry["memory"] = value["memory"]
        entry["first_seen"] = value.get("first_seen") if isinstance(value.get("first_seen"), str) else None
        return entry

    async def _save(self) -> bool:
        """Écrit le registre ; renvoie False s'il n'a pas pu l'être."""
        if self.broken:
            return False  # le fichier illisible attend sa réparation : l'écraser perdrait les désactivations
        payload = {"version": self._version, "members": self._data}
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        async with self._save_lock:
            try:
                await asyncio.to_thread(write_atomic, self.file_path, text)
            except OSError as exc:
                logger.error("Impossible de sauvegarder le registre des membres : %s", exc)
                self._unsaved = True
                return False
            self._unsaved = False
            return True


def display_name(entry: dict) -> str:
    """Le nom affiché sur le serveur : pseudo, sinon nom d'affichage, sinon nom d'utilisateur."""
    return entry["nickname"] or entry["global_name"] or entry["username"]


def with_username(name: str, username: str) -> str:
    """« Johnounet (johnk) » : le nom affiché, libre et non unique, suivi du nom d'utilisateur, unique,
    pour que personne ne puisse se faire passer pour un autre en prenant son pseudo. Seul s'il est
    identique au nom affiché (« Penta » et « penta »)."""
    return name if name.casefold() == username.casefold() else f"{name} ({username})"
