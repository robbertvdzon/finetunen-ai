"""Snelle controles, zonder een taalmodel te laden."""
import unittest
import numpy as np
from zeven_run import CODES, HAND, tellen, kies_codes, handmatig_cijfer, kies
from zeven_data import DOEL, MAP, lees, normaliseer, Counter


class TestZeven(unittest.TestCase):
    def test_sets(self):
        mails=[lees(MAP/f'{s}.jsonl') for s in ('train','validatie','eindtest')]
        self.assertEqual(list(map(len,mails)),[20000,1000,1000])
        for r in mails[1:]:
            self.assertEqual(Counter(m['afdeling'] for m in r),DOEL)
        self.assertEqual({m['afdeling'] for m in mails[0]},set(CODES.values()))
        self.assertEqual(len({normaliseer(m['mail']) for r in mails for m in r}),22000)

    def test_regels(self):
        records=[dict(id=str(i),afdeling=a) for i,a in enumerate([*CODES.values(),HAND])]
        antwoorden=kies_codes(np.vstack([np.eye(7)*5,np.zeros(7)]),np.ones(8))
        grens,met=kies(records,antwoorden)
        self.assertEqual(grens,15)
        self.assertEqual(handmatig_cijfer(met),10)
        self.assertEqual(handmatig_cijfer(tellen(records,antwoorden,100)),0)
        self.assertEqual(tellen(records,antwoorden,0)['foutpunten'],5)
        antwoorden[0]['code']='G'
        self.assertEqual(tellen(records,antwoorden,15)['foutpunten'],5)


if __name__=='__main__':
    unittest.main()
