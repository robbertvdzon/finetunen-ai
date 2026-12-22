"""Vergelijk de downloadbare proef met de meetcode zonder een model te starten."""
import hashlib
import re
import subprocess
import unittest
from pathlib import Path

import numpy as np

import zeven_run as runner
import zeven

QWEN = Path(__file__).parent / "docs/qwen"


class TestHandleiding(unittest.TestCase):
    def test_bestanden(self):
        script = QWEN / "start.sh"
        subprocess.run(["/bin/bash", "-n", script], check=True)
        hashes = re.findall(r"([a-f0-9]{64})  ([a-z.]+)", script.read_text())
        self.assertEqual(len(hashes), 7)
        for digest, naam in hashes:
            pad = QWEN / naam if naam.endswith(".py") else runner.MAP / naam
            self.assertEqual(hashlib.sha256(pad.read_bytes()).hexdigest(), digest, naam)

    def test_prompt(self):
        self.assertEqual(zeven.CODES, runner.CODES)
        self.assertEqual(zeven.DOEL, runner.DOEL)
        self.assertEqual(zeven.TERMS, runner.TERMS)
        self.assertEqual(zeven.DEFS, runner.DEFS)
        tekst = zeven.vraag("[onderwerp]\n[mailtekst]")
        self.assertEqual(tekst, (runner.MAP / "prompt.txt").read_text().strip())

    def test_score_en_drempel(self):
        mails = runner.lees(runner.MAP / "validatie.jsonl")
        scores = np.random.default_rng(42).standard_normal((1000, 7))
        for i, mail in enumerate(mails):
            if mail["afdeling"] != runner.HAND:
                scores[i, runner.NAMEN.index(mail["afdeling"])] += 2
        ms = np.zeros(1000)
        keuzes = zeven.kies_codes(scores, ms)
        self.assertEqual(keuzes, runner.kies_codes(scores, ms))
        grens, met = zeven.kies(mails, keuzes)
        self.assertEqual((grens, met), runner.kies(mails, keuzes))
        self.assertEqual(zeven.cijfer(met), runner.handmatig_cijfer(met))


if __name__ == "__main__":
    unittest.main()
