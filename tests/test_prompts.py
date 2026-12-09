"""Tests des textes envoyés à Claude et aux membres. Lancer depuis la racine du projet : python -m unittest"""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bot.claude_client import ClaudeClient
from bot.prompts import CUSTOM_STATUS_REQUESTS, DEFAULT_PERSONALITY, MEMBER_MEMORY_NOTE, PRESENCE_NOTE


class PromptsTest(unittest.TestCase):
    def test_memory_note_formats(self):
        # Une accolade de trop ou un champ oublié ferait planter chaque message avec MEMORY=on.
        note = MEMBER_MEMORY_NOTE.format(member_limit=3000, server_limit=5000, max_nicknames=5, max_nickname_length=32,
                                         max_line_length=150, undated_before="12/2026")
        self.assertNotIn("{", note)
        self.assertIn("tu peux parler à chacun de ce que tu sais sur les autres", note)
        # Rika plaçait un élément de la fiche à chaque message : les notes l'aident à comprendre, sans plus.
        self.assertIn("pas des sujets à placer", note)
        self.assertNotIn("Sers-toi naturellement", note)
        self.assertNotIn("ne récite jamais", note)  # serveur privé entre amis : plus de fiches tues aux autres
        # Sa propre fiche : ce qu'elle raconte elle-même de sa vie, jamais ce qu'on lui prête ni sa façon d'être.
        self.assertIn("Ta fiche (moi.md) garde ce que tu racontes de ta vie", note)
        self.assertIn("pas ce que d'autres affirment sur toi", note)
        self.assertIn("jamais ta façon d'être", note)
        self.assertIn("ta personnalité l'emporte toujours", note)
        # Lignes datées par le bot : ce qui est ancien se voit, et une fusion garde la date la plus ancienne.
        self.assertIn("Le bot date chaque ligne nouvelle ou modifiée", note)
        self.assertIn("une ligne sans date est d'avant 12/2026", note)
        self.assertIn("« [avant 12/2026] » pour une ligne sans date", note)
        # Un fait par ligne, l'essentiel seulement, et pas de date écrite par Rika en plus de celle du bot.
        self.assertIn("un seul fait par ligne (150 caractères au plus)", note)
        self.assertIn("Ne retiens que ce qu'un ami retiendrait", note)
        self.assertIn("N'écris donc jamais toi-même de date quand tu notes", note)
        self.assertNotIn("lignes chacun", note)  # plus de nombre de lignes limité

    def test_presence_note_is_not_a_topic(self):
        # Rika casait son anime ou son jeu du moment dans presque chaque réponse : le statut l'aide à savoir ce
        # qu'elle fait, sans l'inviter à en parler dès que « c'est pertinent ».
        self.assertIn("pas comme un sujet à placer", PRESENCE_NOTE)
        self.assertIn("la plupart de tes réponses n'en parlent pas", PRESENCE_NOTE)
        self.assertIn("Même si tes réponses précédentes le faisaient, ne continue pas", PRESENCE_NOTE)
        self.assertNotIn("Parles-en naturellement", PRESENCE_NOTE)
        self.assertIn("« [ton statut Discord : …] »", PRESENCE_NOTE)  # le format de la ligne ajoutée aux messages
        # « Tu en es où dans One Piece ? » : elle vérifie dans son vrai historique au lieu d'inventer.
        self.assertIn("vérifie avec l'outil « mes_animes »", PRESENCE_NOTE)

    def test_thought_status_asks_for_mood_not_activity(self):
        # Le statut « pensée » décrivait parfois une activité (« Lis un manga ») au lieu d'une humeur.
        request = CUSTOM_STATUS_REQUESTS["pensee"]
        self.assertIn("humeur", request)
        self.assertIn("Pas ce que tu fais", request)


class PersonalityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "personality_prompt.txt"
        # Sans __init__ : pas de client Anthropic à créer.
        self.client = ClaudeClient.__new__(ClaudeClient)
        self.client.settings = SimpleNamespace(personality_file=self.path)
        self.client._personality_cache = None

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, data: bytes, mtime: int):
        self.path.write_bytes(data)
        os.utime(self.path, (mtime, mtime))  # deux écritures rapprochées auraient la même date

    def test_not_utf8_keeps_last_valid(self):
        self.write("Tu es Rika, très gentille.".encode("utf-8"), 1000)
        self.assertEqual(self.client.personality(), "Tu es Rika, très gentille.")
        self.write("Tu es Rika, très méchante.".encode("cp1252"), 2000)
        with self.assertLogs("chatbot.claude", "ERROR") as logs:
            self.assertEqual(self.client.personality(), "Tu es Rika, très gentille.")
        self.assertIn("UTF-8", logs.output[0])
        self.assertIn("dernière valide", logs.output[0])
        with self.assertNoLogs("chatbot.claude", "ERROR"):  # une seule erreur par version du fichier
            self.client.personality()
        self.write("Tu es Rika, réparée.".encode("utf-8"), 3000)
        self.assertEqual(self.client.personality(), "Tu es Rika, réparée.")

    def test_not_utf8_at_start_uses_default(self):
        self.write("Tu es Rika, très méchante.".encode("cp1252"), 1000)
        with self.assertLogs("chatbot.claude", "ERROR") as logs:
            self.assertEqual(self.client.personality(), DEFAULT_PERSONALITY)
        self.assertIn("par défaut", logs.output[0])

    def test_directory(self):
        self.path.mkdir()
        with self.assertLogs("chatbot.claude", "ERROR") as logs:
            self.assertEqual(self.client.personality(), DEFAULT_PERSONALITY)
        self.assertIn("est un dossier", logs.output[0])


if __name__ == "__main__":
    unittest.main()
