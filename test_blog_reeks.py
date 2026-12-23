"""Controleer de gepubliceerde recepten zonder te trainen of een server te starten."""
from html import unescape
from pathlib import Path
import re
import subprocess
import unittest
from urllib.parse import urlsplit

from handleiding_reeks import KOP, LOKAAL, REEKS, link
from publiceer_reeks import routeschema

DOCS = Path(__file__).parent / 'docs'


class Blog(unittest.TestCase):
    def test_routeschemas(self):
        for k in REEKS:
            with self.subTest(methode=k):
                html = (DOCS/f'methoden/reeks-{k}.html').read_text()
                self.assertIn(routeschema(k), html)
                self.assertEqual(html.count(f'src="../assets/qwen-route-{k}.svg"'), 1)
                self.assertNotIn('class="route-stappen', html)

    def test_paginas(self):
        for p in [DOCS/'index.html', DOCS/'methoden/index.html',
                  *(DOCS/link(k) for k in REEKS),
                  *(DOCS/f'methoden/reeks-{k}.html' for k in REEKS)]:
            html = p.read_text()
            self.assertEqual(html.count('<h1'), 1)
            if p.name.startswith('reeks-'):
                self.assertIn('href="../#praktijk"', html.split('<figure', 1)[0])
            for ref in re.findall(r'(?:href|src)="(.*?)"', html):
                url = urlsplit(ref)
                if url.scheme:
                    continue
                doel = (p.parent/url.path if url.path else p).resolve()
                if doel.is_dir():
                    doel /= 'index.html'
                self.assertTrue(doel.is_file(), (p, ref))
                if url.fragment:
                    self.assertIn(f'id="{url.fragment}"', doel.read_text(), (p, ref))

    def test_eindstand(self):
        metingen = (DOCS/'methoden/index.html').read_text()
        self.assertNotRegex(metingen.lower(), r'prompt tuning|prefix tuning|wachtrij')
        self.assertEqual(set(re.findall('id="proef-(.*?)"', metingen)), set(REEKS))
        artikel = (DOCS/'index.html').read_text()
        score = artikel.split('<!-- reeks-duizend -->')[1].split('<!-- einde-reeks-duizend -->')[0]
        self.assertIn('823 · 82,3%', score)
        self.assertIn('279 · 27,9%', score)
        self.assertEqual(re.findall('href="methoden/reeks-(.*?).html"', score)[0], KOP)
        self.assertEqual(set(re.findall(r'href="methoden/reeks-(.*?)\.html"', score)), set(REEKS))
        self.assertEqual(score.count('href='), len(REEKS))

    def test_kopieerblokken(self):
        for k in REEKS:
            with self.subTest(methode=k):
                html = (DOCS/link(k)).read_text()
                blokken = [unescape(s) for s in re.findall(
                    r'<pre tabindex="0"><code>(.*?)</code></pre>', html, re.S)]
                self.assertGreaterEqual(len(blokken), 5)
                for s in blokken:
                    for command in ['/bin/bash', '/bin/zsh']:
                        if Path(command).exists():
                            subprocess.run([command, '-n'], input=s, text=True, check=True)
                    self.assertNotRegex(s, r'https?://\S+\.(py|sh)\b(?!.*uv-install)')
                code, export = [s.split("<<'PY'\n")[1].split('\nPY\n')[0]
                                for s in blokken if "<<'PY'" in s]
                compile(code, k, 'exec')
                compile(code+'\n'+export, k, 'exec')
                self.assertIn('api/generate', blokken[-1])
                if k in LOKAAL:
                    self.assertIn('HTTPServer', code)
                    self.assertIn('zonder met', ''.join(blokken))
                elif k != 'basis':
                    self.assertIn('@'+k+'.json', blokken[-1])
