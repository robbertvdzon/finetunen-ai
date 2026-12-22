"""Controleer de overgang van de trainingscurve naar validatie en eindtest zonder model."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import blog_lora as blog
import plan_prompt_zeven as plan
import prompt_zeven_run as run
import prompt_duizend as data
import publiceer_prompt_zeven as site


class Metingen(unittest.TestCase):
    def test_sets(self):
        gezien = {m['mail'] for m in data.lees(run.TRAIN)}
        for pad, vroeger in [(data.VALIDATIE,run.VALIDATIE), (data.EIND,data.PAD)]:
            mails = data.lees(pad)
            self.assertEqual(Counter(m['afdeling'] for m in mails), data.VERDELING)
            self.assertEqual(len({m['id'] for m in mails}),1000)
            if vroeger.exists():
                origineel = [m for m in data.lees(vroeger) if m['afdeling']!=data.HAND]
                self.assertEqual(len(origineel),935)
                self.assertEqual([m for m in mails if not m['id'].startswith('duizend-')],origineel)
            for m in mails:
                self.assertNotIn(m['mail'],gezien)
                gezien.add(m['mail'])

    def test_serie(self):
        with tempfile.TemporaryDirectory() as mapje:
            w = Path(mapje)
            h = w/'duizend'
            stand = h/'voortgang.json'
            for k in ('B2','E3'):
                (w/k).mkdir()
                (w/k/'beste.safetensors').write_text(k)
            for k in plan.PROMPTS:
                run.z.schrijf(w/f'{k}.json',{'zonder':{'goed':210 if k=='D3' else 120}})
            (w/'E3/validatiecurve.jsonl').write_text(
                '{"stap":0,"prompt":"D3","goed":210}\n{"stap":100,"prompt":"D3","goed":600}\n')
            (w/'index.html').write_text('<section id="promptproeven"></section><section id="inlichtingen"></section>')
            def meting(pad,code,prompt,adapter=None,*,hermeting=False):
                bron = data.VALIDATIE if hermeting else data.EIND
                mails = data.lees(bron)
                goed = {'D3':250, 'E3':700, 'F2':260, 'F5':680}.get(code,110)
                keuzes = []
                for i,m in enumerate(mails):
                    k = run.z.router.CODES[m['afdeling']]
                    keuzes.append(dict(code=k if i<goed else ('B' if k=='A' else 'A'),score=.5,ms=1))
                d = dict(code=code,prompt=prompt,ms=1,gb=1,duur=1,
                         set=run.vingerafdruk(bron),zonder=run.z.tellen(mails,keuzes))
                run.z.schrijf((h if hermeting else w)/f'{code}.json',d)

            def vervang(cmd,**kwargs):
                run.validatie(w,cmd[-1])

            with patch.multiple(run,W=w,HER=h,HERSTAND=stand,ADAPTER=w/'B2',RESULTAAT=w/'E3',meet=meting), \
                 patch.object(run.subprocess,'run',vervang), patch.multiple(blog,W=w,HER=h), \
                 patch.multiple(site,W=w,HERSTAND=stand,DOCS=w), patch.object(plan,'HERSTAND',stand):
                self.assertEqual(blog.cijfers(),('validatie',935,210,600))
                for k in ('F1','F2','F3','F4'):
                    run.taak(w,k)
                    self.assertEqual(blog.cijfers(),('validatie',1000,250,700))
                run.taak(w,'F5')
                self.assertEqual(blog.cijfers(),('eindtest',1000,260,680))
                self.assertIn('68,0%',blog.sectie())
                self.assertEqual(tuple(run.z.laad(stand)),plan.VOLGORDE)
                site.publiceer()
                self.assertIn('14 van 14', (w/'index.html').read_text())
                for html in [plan.artikel(),plan.wachtrij({}),*(f.read_text() for f in w.glob('*.html'))]:
                    self.assertNotRegex(html,r'(?i)(nieuwe|beste|betere|andere|winnende|huidige) prompt')
                d = run.z.laad(w/'F5.json')
                d['set'] = run.vingerafdruk(data.VALIDATIE)
                run.z.schrijf(w/'F5.json',d)
                with self.assertRaises(AssertionError):
                    blog.cijfers()
