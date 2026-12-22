"""Snelle, modelvrije tests voor de Nederlandse promptvergelijking."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import prompt_zeven_run as run
from plan_prompt_zeven import PROMPTS, VOLGORDE, wachtrij
from prompt_zeven_data import SCENES


class PromptProeven(unittest.TestCase):
    def test_prompts(self):
        self.assertEqual(len(VOLGORDE),14)
        self.assertEqual(set(SCENES),set(run.z.DOEL))
        self.assertEqual(PROMPTS['D1'][2],PROMPTS['D3'][2])
        for _, _, tekst in PROMPTS.values():
            self.assertEqual(tekst.count('[onderwerp]\n[mailtekst]'),1)
            for woord in run.z.TERMS:
                self.assertIn(woord+' = ',tekst)

    def test_selectie(self):
        with tempfile.TemporaryDirectory() as pad, patch.object(run,'W',Path(pad)):
            for k in PROMPTS:
                run.z.schrijf(run.W/f'{k}.json',{'zonder':{'goed':183}})
            self.assertEqual(run.winnaar(),('D2',False))
            for k in ['D3','D5']:
                run.z.schrijf(run.W/f'{k}.json',{'zonder':{'goed':184}})
            self.assertEqual(run.winnaar(),('D3',True))

    def test_overzicht(self):
        html=wachtrij({})
        self.assertNotIn('Drempel',html)
        self.assertNotIn('Cijfer',html)
        for k in VOLGORDE:
            self.assertEqual(html.count(f'id="{k}"'),1)
        with self.assertRaises(ValueError):
            wachtrij({'D1':{'status':'Bezig'},'D2':{'status':'Bezig'}})


if __name__ == '__main__':
    unittest.main()
