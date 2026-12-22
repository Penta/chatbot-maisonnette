"""Communication avec l'API de Claude (Anthropic)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import anthropic

from .anime_history import ANIME_TOOL, MAX_ANIME_CALLS
from .config import Settings
from .emojis import DISCORD_EMOJI, SHORT_EMOJI
from .errors import UserFacingError
from .media import ImageData, user_content
from .memory import (MAX_LINE_LENGTH, MAX_NICKNAME_LENGTH, MAX_NICKNAMES, MEMORY_TOOL, UNDATED_BEFORE, MemoryStore,
                     ToolResult)
from .models import cache_read_ratio, thinking_off
from .own_messages import MAX_MESSAGE_ACTIONS, OWN_MESSAGES_TOOL, OwnMessages
from .prompts import (CODE_NOTE, CUSTOM_STATUS_PROMPT, CUSTOM_STATUS_REQUESTS, DEFAULT_PERSONALITY, EMOJI_NOTE,
                      GROUP_NOTE, MEMBER_MEMORY_NOTE, MEMORY_NOTE, OUTPUT_NOTE, PRESENCE_NOTE, TOOL_NOTE,
                      UNIVERSE_KNOWN, UNIVERSE_PROMPT, WEB_NOTE)
from .text_utils import strip_reasoning

logger = logging.getLogger("chatbot.claude")

# Erreur due à la configuration (clé, crédit, modèle, réglages) : seul l'administrateur peut la corriger.
CONFIG_ERROR = "Je suis mal configuré, préviens l'administrateur du bot."
TRUNCATED_ERROR = ("Ma réponse a été coupée avant que j'aie pu l'écrire. Si cela se répète, "
                   "préviens l'administrateur du bot.")
# Claude a refusé de répondre (stop_reason « refusal ») : ses filtres de sécurité, ou lui-même.
REFUSAL_ERROR = "Je ne peux pas répondre à ce message."
# À partir de Sonnet 5.6 et Opus 5.6 : réponse arrêtée parce qu'un appel d'outil, ou une réponse au format imposé, ne
# respecte pas ce format. Rien n'en est utilisable, mais la même demande peut réussir la fois suivante.
MALFORMED = "schema_enforcement_failed"
MALFORMED_ERROR = "Je n'ai pas réussi à terminer ma réponse, réessaie dans un instant."
# Ajouté quand la conversation gardée en mémoire est peut-être en cause : elle ferait refuser aussi les suivants.
REFUSAL_RESET_HINT = ("Si je refuse aussi les suivants, un administrateur peut vider ma mémoire de la conversation "
                      "avec `/reset`.")

# Réponse imposée au tri d'un univers d'anime (voir main_story) : les identifiants à garder, rien d'autre.
UNIVERSE_SCHEMA = {
    "type": "object",
    "properties": {"garder": {"type": "array", "items": {"type": "integer"}}},
    "required": ["garder"],
    "additionalProperties": False,
}

THINKING_BLOCKS = ("thinking", "redacted_thinking")
# Nombre maximal de relances quand l'API met la réponse en pause pendant les recherches.
MAX_CONTINUATIONS = 3
# Taille maximale du texte d'une page lue, renvoyé à chaque appel suivant du même message (les PDF n'ont pas
# de limite : l'API ne l'applique qu'au texte).
WEB_PAGE_MAX_TOKENS = 10_000
# Ajouté au dernier résultat quand un outil du bot a fait toutes ses opérations pour cette réponse.
LIMIT_NOTE = ("Limite d'opérations atteinte pour l'outil « {name} » dans ce message : ne l'utilise plus, "
              "et réponds quand tu as fini.")
# Envoyé quand Claude a fini sans rien écrire, le plus souvent après un outil : il croit avoir déjà répondu.
EMPTY_NOTE = ("[Ta réponse est vide : personne n'a rien reçu. Écris maintenant ta réponse complète, sans parler de ce "
              "rappel.]")


class ClaudeError(UserFacingError):
    """Erreur lors de l'appel à Claude, avec un message affichable sur Discord."""


@dataclass
class Answer:
    text: str
    web_used: bool  # Claude a fait au moins une recherche web ou lu une page


class ClaudeClient:
    # Outil « mes_animes » (voir anime_history.py) : branché par le bot quand le statut Discord est activé
    # (PresenceManager.anime_summary), sinon absent. Toujours le même d'un appel à l'autre : le cache est préservé.
    anime_summary: Callable[[], ToolResult] | None = None

    def __init__(self, settings: Settings, memory: MemoryStore | None = None):
        self.settings = settings
        self.memory = memory  # None : mémoire des membres désactivée
        # Le SDK réessaie tout seul les erreurs temporaires (surcharge, limite de requêtes…),
        # dans la limite de API_TIMEOUT au total (voir _call).
        self._client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.api_timeout,
            max_retries=3,
        )
        self._personality_cache: tuple[float, str] | None = None

    async def close(self) -> None:
        await self._client.close()

    async def check_access(self) -> str | None:
        """Vérifie au démarrage la clé API et CLAUDE_MODEL, par un appel gratuit (aucun token consommé).
        Renvoie le problème à corriger si le bot ne peut pas fonctionner, None sinon. Une panne passagère
        de l'API n'empêche pas le démarrage. Un crédit épuisé ne se voit qu'au premier message."""
        model = self.settings.model
        try:
            await asyncio.wait_for(self._client.models.retrieve(model), min(self.settings.api_timeout, 15))
        except anthropic.AuthenticationError:
            return "clé API Anthropic invalide : vérifie ANTHROPIC_API_KEY dans le .env."
        except anthropic.PermissionDeniedError as exc:
            return f"accès refusé par l'API Anthropic (clé désactivée ou sans accès ?) : {self._api_message(exc)}"
        except anthropic.NotFoundError:
            return f"modèle {model} introuvable chez Anthropic : vérifie CLAUDE_MODEL dans le .env."
        except (anthropic.APIError, asyncio.TimeoutError) as exc:
            logger.warning("Clé API et modèle non vérifiés au démarrage (API injoignable ?) : %s",
                           str(exc) or "délai dépassé")
        return None

    # ------------------------------------------------------------ personnalité

    def personality(self) -> str:
        """Lit personality_prompt.txt (relu automatiquement s'il a été modifié)."""
        path: Path = self.settings.personality_file
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            if self._personality_cache != (0.0, DEFAULT_PERSONALITY):
                logger.warning("%s introuvable : utilisation de la personnalité par défaut.", path)
                self._personality_cache = (0.0, DEFAULT_PERSONALITY)
            return DEFAULT_PERSONALITY
        except OSError as e:
            return self._personality_unreadable(-1.0, f"{path} illisible ({e})")
        if self._personality_cache is not None and self._personality_cache[0] == mtime:
            return self._personality_cache[1]
        if path.is_dir():  # ConfigMap montée comme dossier (Windows lèverait une PermissionError peu parlante)
            return self._personality_unreadable(
                mtime, f"{path} est un dossier : PERSONALITY_FILE doit désigner le fichier lui-même")
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            return self._personality_unreadable(
                mtime, f"{path} n'est pas en UTF-8 : enregistre-le en UTF-8 (Bloc-notes : Enregistrer sous, Encodage)")
        except OSError as e:
            return self._personality_unreadable(mtime, f"{path} illisible ({e})")
        self._personality_cache = (mtime, text or DEFAULT_PERSONALITY)
        logger.info("Personnalité chargée depuis %s", path)
        return self._personality_cache[1]

    def _personality_unreadable(self, mtime: float, reason: str) -> str:
        """Garde la dernière personnalité valide (ou celle par défaut) ; une seule erreur par version du fichier."""
        text = self._personality_cache[1] if self._personality_cache else DEFAULT_PERSONALITY
        if self._personality_cache is None or self._personality_cache[0] != mtime:
            kept = "celle par défaut" if text == DEFAULT_PERSONALITY else "la dernière valide"
            logger.error("%s. Personnalité conservée : %s.", reason, kept)
            self._personality_cache = (mtime, text)
        return text

    # ------------------------------------------------------------------ appel

    async def ask(self, history: list[dict], parts: list[tuple[str, list[ImageData]]],
                  emojis: list[str] | None = None, cache_history: bool = True, member_notes: str = "",
                  own_messages: OwnMessages | None = None, may_stay_silent: bool = False) -> Answer:
        """Envoie l'historique + le ou les nouveaux messages (texte, images ou PDF), et renvoie la réponse de Claude.

        emojis : noms des emojis du serveur que Claude peut écrire (voir EMOJI_NOTE).
        cache_history=False évite d'écrire les messages en cache quand l'appel suivant ne les
        reprendra pas (mentions : contexte différent à chaque fois).
        member_notes : fiches des membres concernés (voir MemoryStore.notes_for), jointes au message
        mais absentes de l'historique.
        own_messages : outil « mes_messages » du salon de la conversation (voir own_messages.py).
        may_stay_silent : personne n'attend de réponse (message spontané), une réponse vide n'est pas redemandée."""
        content = user_content(parts)
        # Les fiches, absentes de l'historique enregistré, viennent après le marqueur de cache :
        # placées avant, elles empêcheraient le message suivant de relire l'historique en cache.
        history_marker = cache_history
        if member_notes:
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            if cache_history:
                content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
                history_marker = False  # marqueur déjà placé, avant les fiches
            content.append({"type": "text", "text": member_notes})
        messages = list(history)
        if cache_history and messages:
            # Repère sur la fin de l'historique, en plus de celui du nouveau message : celui-ci n'est pas
            # enregistré tel qu'il est envoyé quand il contient un PDF ou un fichier texte (remplacés par un
            # repère dans la mémoire, comme une image trop ancienne). Sans ce second repère, le message suivant ne retrouverait
            # en cache que le prompt système, après une coupe de la mémoire ou une pause.
            last = messages[-1]
            blocks = ([{"type": "text", "text": last["content"]}] if isinstance(last["content"], str)
                      else list(last["content"]))
            blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
            messages[-1] = {**last, "content": blocks}
        messages.append({"role": "user", "content": content})
        attachments = {("pdf" if image.is_pdf else "image") for _, images in parts for image in images}

        system = self.personality() + MEMORY_NOTE + GROUP_NOTE + CODE_NOTE + OUTPUT_NOTE
        if self.settings.web_search:
            system += WEB_NOTE
        if self.memory:
            system += MEMBER_MEMORY_NOTE.format(member_limit=self.memory.member_limit,
                                                server_limit=self.memory.server_limit,
                                                max_nicknames=MAX_NICKNAMES,
                                                max_nickname_length=MAX_NICKNAME_LENGTH,
                                                max_line_length=MAX_LINE_LENGTH, undated_before=UNDATED_BEFORE)
        if self.settings.web_search or self.memory or own_messages:
            system += TOOL_NOTE
        if self.settings.presence:
            system += PRESENCE_NOTE
        if emojis:
            system += EMOJI_NOTE.format(example=emojis[0], names=" ".join(f":{name}:" for name in emojis))
        if self.memory:
            # En dernier : la liste des membres et le fichier général sont ce qui change le plus souvent.
            # Le prompt système n'a pourtant qu'un marqueur de cache : tout changement ici fait réécrire
            # en cache tout le prompt, historique compris, à la requête suivante.
            system += self.memory.system_context()

        # Cache de prompt : les outils et la personnalité, identiques d'un message à l'autre, sont
        # relus depuis le cache à 10 % du prix ou moins selon le modèle (pendant 5 minutes, prolongées à chaque message).
        # Le marqueur sur "system" couvre ce bloc fixe ; celui de la fin de l'historique et celui de premier
        # niveau (ou celui placé avant les fiches) couvrent en plus l'historique, qui change à chaque message
        # mais reprend le début de la requête précédente. Trois repères sur les quatre permis par l'API ;
        # chaque token n'est écrit qu'une fois, quel que soit le nombre de repères.
        # Une écriture en cache coûte 25 % de plus : inutile si elle ne sera jamais relue.
        params: dict = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
        }
        if history_marker:
            params["cache_control"] = {"type": "ephemeral"}
        # Par défaut, les modèles récents réfléchissent avant de répondre, et cette réflexion
        # consomme le budget MAX_TOKENS. Avec THINKING=off, on la coupe de la façon propre au
        # modèle (voir models.py) ; impossible sur certains (Sonnet 5.6, Opus 5.5…) : seul EFFORT la réduit.
        if self.settings.thinking:
            params["thinking"] = {"type": "adaptive"}
        elif (off := thinking_off(self.settings.model)) is not None:
            params["thinking"] = off
        if self.settings.effort:
            params["extra_body"] = {"output_config": {"effort": self.settings.effort}}
        tools: list[dict] = []
        if self.settings.web_search:
            # Outils exécutés par Anthropic : leurs appels se font sans nous. L'API compte max_uses sur tout
            # le message, relances comprises, mais seulement les appels directs : sans allowed_callers, ceux
            # du filtrage automatique repartiraient de zéro à chaque relance. Ces outils ne changent pas
            # en cours de message : l'API l'exige pour reprendre un appel en attente, et le cache est préservé.
            tools += [
                {"type": "web_search_20260209", "name": "web_search", "max_uses": self.settings.web_max_uses,
                 "allowed_callers": ["direct"]},
                {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": self.settings.web_max_uses,
                 "allowed_callers": ["direct"], "max_content_tokens": WEB_PAGE_MAX_TOKENS},
            ]
        # Outils exécutés par le bot (voir _run_tools), chacun avec son nombre d'opérations par réponse.
        limits: dict[str, int] = {}
        if self.memory:
            tools.append(MEMORY_TOOL)
            limits[MEMORY_TOOL["name"]] = self.settings.memory_max_operations
        if own_messages:
            tools.append(OWN_MESSAGES_TOOL)
            limits[OWN_MESSAGES_TOOL["name"]] = MAX_MESSAGE_ACTIONS
        if self.anime_summary:
            tools.append(ANIME_TOOL)
            limits[ANIME_TOOL["name"]] = MAX_ANIME_CALLS
        if tools:
            params["tools"] = tools

        responses = [await self._call(params, attachments)]
        discarded = []  # réponses jetées (voir MALFORMED), facturées quand même
        pauses = 0
        asked_again = may_stay_silent  # réponse vide déjà redemandée (voir EMPTY_NOTE)
        done: dict[str, int] = {}  # opérations faites par outil, appels refusés compris
        while True:
            last = responses[-1]
            # Lors de longues recherches, l'API peut rendre la main avant la fin (pause_turn) :
            # on renvoie alors sa réponse partielle telle quelle pour qu'elle continue.
            if last.stop_reason == "pause_turn" and pauses < MAX_CONTINUATIONS:
                pauses += 1
                follow_up = []
            # Appel à un outil du bot : il l'exécute et renvoie le résultat. Quand un outil a fait toutes ses
            # opérations, le bot le dit à Claude à la suite des résultats, pour qu'il réponde sans appel de
            # plus. Ni tool_choice ni la liste des outils ne changent : l'un ferait relire toute la
            # conversation au prix fort, l'autre réécrire tout le cache.
            elif last.stop_reason == "tool_use" and limits and "tool_choice" not in params:
                before = dict(done)
                results, refused = await self._run_tools(last, done, limits, own_messages)
                if not results:
                    break
                notes = [LIMIT_NOTE.format(name=name)
                         for name, most in limits.items() if before.get(name, 0) < most <= done.get(name, 0)]
                # Dans le dernier résultat, pas dans un texte à part : après un résultat d'outil, celui-ci pousse Claude
                # à finir sans rien écrire, et l'API le refuse tant qu'une recherche web de la même réponse attend.
                results[-1]["content"] = "\n\n".join([results[-1]["content"], *notes])
                follow_up = [{"role": "user", "content": results}]
                # Claude n'a fait que des appels refusés : malgré le prix, l'appel suivant ne peut plus
                # utiliser d'outil, et répond en texte. Chaque tour fait donc au moins une opération,
                # ce qui garantit la fin de la boucle.
                if refused == len(results):
                    params = {**params, "tool_choice": {"type": "none"}}
            # Appel d'outil mal formé : réponse jetée en entier, sans exécuter ses autres appels, et même demande
            # refaite, une seule fois par message.
            elif last.stop_reason == MALFORMED and not discarded:
                logger.warning("Appel d'outil mal formé par Claude : réponse jetée, demandée une deuxième fois.")
                discarded.append(responses.pop())
                responses.append(await self._call({**params, "messages": messages}, attachments))
                continue
            # Rien d'écrit : réponse redemandée, une seule fois par message.
            elif last.stop_reason == "end_turn" and not asked_again and not self._final_text(responses):
                logger.info("Réponse vide de Claude : demandée une deuxième fois.")
                asked_again = True
                # Sans ses textes blancs, que l'API refuse. S'il ne reste que de la réflexion, rien n'est renvoyé ; sinon,
                # c'est une recherche web avec son résultat, que l'API exige si elle attendait depuis la réponse précédente.
                kept = [block for block in last.content if block.type != "text" or block.text.strip()]
                if any(block.type not in THINKING_BLOCKS for block in kept):
                    messages = messages + [{"role": "assistant", "content": kept}]
                messages = messages + [{"role": "user", "content": EMPTY_NOTE}]
                responses.append(await self._call({**params, "messages": messages}, attachments))
                continue
            else:
                break
            # Réponse renvoyée telle quelle, réflexion comprise : l'API l'exige pour continuer.
            messages = messages + [{"role": "assistant", "content": last.content}, *follow_up]
            responses.append(await self._call({**params, "messages": messages}, attachments))

        text = self._final_text(responses)
        self._log_usage(discarded + responses)
        web_used = self._web_used(responses)
        stop_reason = responses[-1].stop_reason
        if stop_reason == MALFORMED:
            logger.warning("Appel d'outil mal formé une deuxième fois : pas de réponse.")
            raise ClaudeError(MALFORMED_ERROR)
        if stop_reason == "refusal":
            # Le refus peut tomber en cours de route : le début déjà écrit n'est pas une réponse, ni sur Discord
            # ni dans l'historique, où le bot croirait l'avoir dit. Avant le nettoyage de la réflexion, qui
            # recopierait ce texte dans le journal.
            self._log_refusal(responses[-1], "réponse", text)
            raise ClaudeError(f"{REFUSAL_ERROR} {REFUSAL_RESET_HINT}" if history else REFUSAL_ERROR)
        # Sans ce nettoyage, la réflexion affichée resterait en mémoire et le modèle l'imiterait ensuite.
        if (cleaned := strip_reasoning(text)) != text:
            logger.warning("Réflexion écrite dans la réponse, retirée avant l'envoi : %r", text[:500])
            text = cleaned

        if stop_reason == "max_tokens":
            # Un appel d'outil coupé n'est pas exécuté : sans ce message, la note perdue passerait inaperçue.
            cut = [block.name for block in responses[-1].content if block.type in ("tool_use", "server_tool_use")]
            if cut:
                logger.warning("Appel à l'outil « %s » coupé par MAX_TOKENS (%s), donc pas exécuté : augmente "
                               "MAX_TOKENS dans le .env.", ", ".join(cut), self.settings.max_tokens)
            else:
                logger.warning("Réponse coupée par MAX_TOKENS (%s) : augmente MAX_TOKENS dans le .env "
                               "si cela arrive souvent.", self.settings.max_tokens)
            # Coupée avant son premier mot (réflexion ou appel d'outil trop long) : « […] » seul
            # n'aurait aucun sens sur Discord ni dans l'historique.
            if not text:
                raise ClaudeError(TRUNCATED_ERROR)
            text += " […]"
        elif stop_reason == "pause_turn":
            logger.warning("Recherche web toujours en cours après %s relances : réponse partielle.", MAX_CONTINUATIONS)
        if not text:
            logger.warning("Réponse vide de Claude (stop_reason=%s).", stop_reason)
            raise ClaudeError("Je n'ai rien trouvé à répondre à ça.")
        return Answer(text, web_used)

    async def _run_tools(self, response, done: dict[str, int], limits: dict[str, int],
                         own_messages: OwnMessages | None) -> tuple[list[dict], int]:
        """Exécute les appels aux outils du bot (« memoire », « mes_messages », « mes_animes ») d'une réponse. Renvoie leurs
        résultats, à envoyer tous dans un même message comme l'exige l'API, et le nombre d'appels refusés
        (outil inconnu ou limite atteinte).
        done : opérations déjà faites pour cette réponse, par outil (mis à jour) ; limits : leur maximum."""
        results = []
        refused = 0
        for block in response.content:
            if block.type != "tool_use":
                continue
            if block.name not in limits or not isinstance(block.input, dict):
                result = ToolResult(f"Outil inconnu : {block.name}.", is_error=True)
                refused += 1
            elif done.get(block.name, 0) >= limits[block.name]:
                result = ToolResult("Limite d'opérations atteinte pour ce message : réponds maintenant, "
                                    "sans utiliser cet outil de nouveau.", is_error=True)
                refused += 1
            elif block.name == MEMORY_TOOL["name"]:
                result = await self.memory.run(block.input)
            elif block.name == ANIME_TOOL["name"]:
                result = self.anime_summary()
            else:
                result = await own_messages.run(block.input)
            done[block.name] = done.get(block.name, 0) + 1
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": result.content,
                            "is_error": result.is_error})
        return results, refused

    async def write_custom_status(self, kind: str, now: str, duration: str, recent: list[str],
                                  max_length: int) -> str | None:
        """Statut personnalisé du bot (voir CUSTOM_STATUS_REQUESTS), ou None en cas d'échec."""
        recent_part = ""
        if recent:
            recent_part = " Ne reprends pas tes statuts récents : " + ", ".join(f"« {r} »" for r in recent) + "."
        prompt = CUSTOM_STATUS_PROMPT.format(
            now=now, request=CUSTOM_STATUS_REQUESTS[kind].format(duration=duration), recent=recent_part,
        )
        params: dict = {
            "model": self.settings.model,
            "max_tokens": 1000,
            "system": self.personality() + OUTPUT_NOTE,
            "messages": [{"role": "user", "content": prompt}],
            # Une phrase courte : inutile de réfléchir longtemps.
            "extra_body": {"output_config": {"effort": "low"}},
        }
        if (off := thinking_off(self.settings.model)) is not None:
            params["thinking"] = off
        try:
            response = await self._call(params)
        except ClaudeError:
            return None
        self._log_usage([response])
        if response.stop_reason == "refusal":  # un statut coupé en plein milieu n'a pas de sens
            self._log_refusal(response, "statut personnalisé", self._final_text([response]))
            return None
        lines = [line.strip() for line in self._final_text([response]).splitlines() if line.strip()]
        # Un emoji du serveur s'afficherait sous forme de code (<:nom:123…> ou :nom:) : on le retire.
        thought = SHORT_EMOJI.sub("", DISCORD_EMOJI.sub("", lines[0])).strip("\"'«» ") if lines else ""
        thought = re.sub(r"\s{2,}", " ", thought)
        if not thought or "<" in thought:  # vide, ou balise interne écrite par erreur
            logger.warning("Statut personnalisé inutilisable : %r", thought)
            return None
        return thought[:max_length]

    async def main_story(self, candidates: list[str], known: list[str]) -> list[int] | None:
        """Identifiants des animes de l'histoire principale d'un univers, parmi candidates (une ligne par anime,
        voir describe_media) ; known : ce qui en est déjà trié. None si Claude ne répond pas, refuse ou répond hors
        format (voir PresenceManager.main_story)."""
        prompt = UNIVERSE_PROMPT.format(known=UNIVERSE_KNOWN.format(lines="\n".join(known)) if known else "",
                                        candidates="\n".join(candidates))
        params: dict = {
            "model": self.settings.model,
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": prompt}],
            # Un tri que Claude connaît déjà, sans longue réflexion ; réponse au format imposé : une liste
            # d'identifiants, sans texte autour.
            "extra_body": {"output_config": {"effort": "low",
                                             "format": {"type": "json_schema", "schema": UNIVERSE_SCHEMA}}},
        }
        if (off := thinking_off(self.settings.model)) is not None:
            params["thinking"] = off
        try:
            response = await self._call(params)
        except ClaudeError:
            return None
        self._log_usage([response])
        text = self._final_text([response])
        if response.stop_reason == "refusal":
            self._log_refusal(response, "tri d'un univers d'anime", text)
            return None
        try:
            if response.stop_reason == MALFORMED:
                raise ValueError("format imposé non respecté")
            ids = json.loads(text)["garder"]
            if not isinstance(ids, list):
                raise TypeError(type(ids).__name__)
        except (ValueError, KeyError, TypeError) as exc:  # coupée (max_tokens) ou mal formée
            logger.warning("Tri d'un univers d'anime : réponse inutilisable (%s).", exc)
            return None
        return [i for i in ids if isinstance(i, int) and not isinstance(i, bool)]

    async def _call(self, params: dict, attachments: set[str] | frozenset[str] = frozenset()):
        """Appel à l'API ; attachments : pièces jointes envoyées ("image", "pdf"), pour les messages d'erreur."""
        try:
            # API_TIMEOUT borne l'attente totale, relances du SDK comprises : une erreur rapide (surcharge)
            # est encore réessayée, mais une requête trop lente n'est pas relancée (recherches refacturées).
            return await asyncio.wait_for(self._client.messages.create(**params), self.settings.api_timeout)
        except anthropic.RateLimitError:
            logger.warning("Limite de requêtes Anthropic atteinte.")
            raise ClaudeError("Je reçois trop de messages en ce moment, réessaie dans une minute.")
        except (anthropic.APITimeoutError, asyncio.TimeoutError):
            logger.warning("Délai dépassé lors de l'appel à Claude (API_TIMEOUT=%g s).", self.settings.api_timeout)
            raise ClaudeError("Je mets trop de temps à répondre, réessaie dans un instant.")
        except anthropic.APIConnectionError as exc:
            logger.error("Connexion à l'API impossible : %s", exc)
            raise ClaudeError("Je n'arrive pas à joindre mon cerveau pour l'instant, réessaie plus tard.")
        except anthropic.BadRequestError as exc:
            # Toutes les erreurs 400 ont le même type : seul le texte de l'API en donne la cause.
            message = self._api_message(exc).lower()
            if "pdf" in attachments and ("pdf" in message or "document" in message):
                logger.error("PDF refusé par l'API : %s", exc)
                raise ClaudeError("Je n'ai pas réussi à lire ce PDF, essaie avec un autre.")
            if "image" in attachments and "image" in message:
                logger.error("Image refusée par l'API : %s", exc)
                raise ClaudeError("Je n'ai pas réussi à lire cette image, essaie avec une autre.")
            if "prompt is too long" in message:
                logger.error("Requête trop longue pour le modèle : %s", exc)
                raise ClaudeError("Ce message dépasse la quantité de texte que je peux lire en une fois. "
                                  "Essaie avec un message ou des fichiers plus courts.")
            if "credit balance" in message:
                logger.critical("Crédit Anthropic épuisé : %s", exc)
                raise ClaudeError(CONFIG_ERROR)
            logger.critical("Requête refusée par l'API, sans doute à cause d'un réglage du .env "
                            "(CLAUDE_MODEL, MAX_TOKENS, THINKING, EFFORT, WEB_SEARCH…) : %s", exc)
            raise ClaudeError(CONFIG_ERROR)
        except anthropic.AuthenticationError:
            logger.critical("Clé API Anthropic invalide : vérifie ANTHROPIC_API_KEY dans le .env.")
            raise ClaudeError(CONFIG_ERROR)
        except anthropic.PermissionDeniedError as exc:
            logger.critical("Accès refusé par l'API (clé sans accès à ce modèle ou à cet outil ?) : %s", exc)
            raise ClaudeError(CONFIG_ERROR)
        except anthropic.NotFoundError as exc:
            logger.critical("Modèle introuvable : vérifie CLAUDE_MODEL dans le .env (%s).", exc)
            raise ClaudeError(CONFIG_ERROR)
        except anthropic.RequestTooLargeError as exc:
            # Seules les pièces jointes peuvent atteindre la limite (128 Mo), et le budget de media.py
            # garde chaque requête bien en dessous : simple garde-fou.
            logger.error("Requête trop lourde pour l'API : %s", exc)
            raise ClaudeError("Ces fichiers sont trop lourds pour moi tous ensemble, renvoie-les un par un.")
        except anthropic.APIStatusError as exc:
            logger.error("Erreur de l'API (%s) : %s", exc.status_code, exc)
            raise ClaudeError("Une erreur est survenue de mon côté, réessaie dans un instant.")

    @staticmethod
    def _log_refusal(response, what: str, text: str) -> None:
        """Journalise un refus de Claude, avec sa catégorie quand l'API la donne (stop_details peut manquer)."""
        category = getattr(getattr(response, "stop_details", None), "category", None)
        # Le texte jeté n'est pas recopié : seule sa longueur dit si le refus est venu en cours de route.
        logger.warning("Refus de Claude (%s, catégorie : %s) : %s caractère(s) écrit(s) avant le refus, jeté(s).",
                       what, category or "non précisée", len(text))

    @staticmethod
    def _api_message(exc: anthropic.APIStatusError) -> str:
        """Texte de l'erreur renvoyée par l'API ({"error": {"message": …}})."""
        body = exc.body
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            return str(body["error"].get("message", ""))
        return str(exc)

    @staticmethod
    def _final_text(responses) -> str:
        """Texte de la réponse finale, sans les commentaires écrits entre deux recherches."""
        parts: list[str] = []
        for response in responses:
            for block in response.content:
                if block.type == "text":
                    parts.append(block.text)
                elif block.type not in THINKING_BLOCKS:
                    # Appel ou résultat d'outil : le texte écrit avant n'était qu'un commentaire.
                    parts = []
        return "".join(parts).strip()

    @staticmethod
    def _web_used(responses) -> bool:
        """Vrai si Claude a fait au moins une recherche web ou lu une page dans ces réponses."""
        usages = [r.usage.server_tool_use for r in responses if r.usage.server_tool_use]
        return any(usage.web_search_requests or usage.web_fetch_requests for usage in usages)

    def _log_usage(self, responses) -> None:
        """Journalise la consommation."""
        input_tokens = sum(r.usage.input_tokens for r in responses)
        cache_write = sum(r.usage.cache_creation_input_tokens or 0 for r in responses)
        cache_read = sum(r.usage.cache_read_input_tokens or 0 for r in responses)
        output_tokens = sum(r.usage.output_tokens for r in responses)
        searches = fetches = 0
        for r in responses:
            if r.usage.server_tool_use:
                searches += r.usage.server_tool_use.web_search_requests or 0
                fetches += r.usage.server_tool_use.web_fetch_requests or 0
        price_input, price_output = self.settings.price_input_per_mtok, self.settings.price_output_per_mtok
        if price_input is None or price_output is None:
            cost = "inconnu (renseigne PRICE_INPUT_PER_MTOK et PRICE_OUTPUT_PER_MTOK dans le .env)"
        else:
            # Écriture en cache : 125 % du prix d'entrée ; lecture depuis le cache : selon le modèle (voir models.py).
            read_ratio = cache_read_ratio(self.settings.model)
            amount = ((input_tokens + cache_write * 1.25 + cache_read * read_ratio) * price_input
                      + output_tokens * price_output) / 1_000_000
            amount += searches * self.settings.price_web_search_per_1000 / 1000
            cost = f"{amount:.5f} $"
        web = f", recherches web : {searches}, pages lues : {fetches}" if searches or fetches else ""
        logger.info(
            "Appel Claude (%s) — entrée : %s tokens (+ cache : %s lus, %s écrits), sortie : %s tokens%s, "
            "coût estimé : %s",
            responses[-1].model, input_tokens, cache_read, cache_write, output_tokens, web, cost,
        )
