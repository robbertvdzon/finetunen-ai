"""Modelvrije tests voor de tabel, de selectie en het publicatiemoment."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reeks_duizend import REEKS, COMBI, tel, z
import publiceer_reeks as site


class Reeks(unittest.TestCase):
    def test_definities(self):
        self.assertEqual(len(REEKS),12)
        self.assertEqual(tuple(REEKS)[-6:],('bitfit','volledig',COMBI,'qlora','prompt-tuning','prefix-tuning'))
        self.assertEqual(len(z.CODES),7)
        self.assertEqual(len(z.TERMS),7)
        self.assertEqual(len(set(z.TERMS)),7)

    def test_alle_1000_tellen_ook_bij_lage_zekerheid(self):
        mails=[dict(afdeling=z.CODES['A'])]*1000
        keuzes=[dict(code='A',score=.15)]*700+[dict(code='G',score=.98)]*300
        self.assertEqual(tel(mails,keuzes),700)
        with self.assertRaises(AssertionError):
            tel(mails[:935],keuzes[:935])

    def test_bron_en_afdelingen(self):
        with tempfile.TemporaryDirectory() as tmp:
            pad=Path(tmp)
            z.schrijf(pad/'selectie.json',{})
            mails=[dict(id=i,afdeling='planning') for i in range(1000)]
            resultaten=[dict(id=i,verwacht='planning',gekozen='planning') for i in range(1000)]
            d=dict(bron='vast',selectie=site.vingerafdruk(pad/'selectie.json'),
                   resultaten=resultaten,goed=1000,fout=0,totaal=1000)
            z.schrijf(pad/'validatie.json',d)
            self.assertEqual(site.controleer(pad,'validatie',mails,{'validatie':'vast'}),d)
            with self.assertRaises(AssertionError):
                site.controleer(pad,'validatie',mails,{'validatie':'afwijkend'})
            resultaten[100]['gekozen']='facturatie'
            z.schrijf(pad/'validatie.json',d)
            with self.assertRaises(AssertionError):
                site.controleer(pad,'validatie',mails,{'validatie':'vast'})

    def test_ranglijst(self):
        data={k:dict(naam=v[0],eind=None,training=None if k=='basis' else dict(seconden=123)) for k,v in REEKS.items()}
        data['basis']['eind']=dict(goed=200)
        self.assertFalse(site.ranglijst(data))
        data['lora']['eind']=dict(goed=563)
        html=site.ranglijst(data)
        self.assertIn('56,3%',html)
        self.assertIn('2 min 03 s',html)
        self.assertIn('Geen training',html)
        data['volledig']['training']['seconden']=3600
        self.assertEqual(site.trainingstijd(COMBI,data),'62 min 03 s totaal, waarvan 2 min 03 s voor de classificatielaag')
        self.assertLess(html.index('reeks-lora.html'),html.index('reeks-basis.html'))
        self.assertNotIn('qlora',html)
        self.assertIn('Tussenstand',html)
        for k,r in data.items():
            r['eind']=dict(goed=100)
        with tempfile.TemporaryDirectory() as tmp, patch.object(site,'DOCS',Path(tmp)/'methoden'):
            p=Path(tmp)/'index.html'
            p.write_text('      <section id="vergelijking" class="chapter">'+site.BEGIN+site.EINDE+'</section>')
            site.blog(data)
            tekst=p.read_text()
            site.blog(data)
            self.assertEqual(tekst,p.read_text())
            self.assertIn('Eindresultaten',tekst)
            self.assertEqual(tekst.count('href='),12)

    def test_grafiek(self):
        curve=[dict(stap=0,goed=258),dict(stap=100,goed=700),dict(stap=200,goed=600)]
        beeld=site.grafiek(curve,curve[1])
        self.assertIn('1.000 validatiemails',beeld)
        self.assertIn('circle cx="469.0"',beeld)
        self.assertIn('100%',beeld)
