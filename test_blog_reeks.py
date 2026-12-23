"""Controleer de gepubliceerde recepten zonder te trainen of een server te starten."""
from html import unescape
from pathlib import Path
import re
import subprocess
import unittest
from urllib.parse import urlsplit

from handleiding_reeks import INSTALLATIE, KOP, REEKS, link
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
        for p in [DOCS/'index.html', DOCS/'methoden/index.html', DOCS/INSTALLATIE,
                  *(DOCS/link(k) for k in REEKS),
                  *(DOCS/f'methoden/reeks-{k}.html' for k in REEKS)]:
            html = p.read_text()
            self.assertEqual(html.count('<h1'), 1)
            self.assertNotRegex(html.lower(), r'ollama|gguf|mlx_lm\.server|httpserver|127\.0\.0\.1')
            self.assertIn('installatie.html', html)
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

    def blokken(self, pad):
        html = (DOCS/pad).read_text()
        blokken = [unescape(s) for s in re.findall(
            r'<pre tabindex="0"><code>(.*?)</code></pre>', html, re.S)]
        for s in blokken:
            for command in ['/bin/bash', '/bin/zsh']:
                if Path(command).exists():
                    subprocess.run([command, '-n'], input=s, text=True, check=True)
            self.assertNotRegex(s, r'https?://\S+\.(py|sh)\b(?!.*uv-install)')
        return blokken

    def test_installatie(self):
        installeer, vraag = self.blokken(INSTALLATIE)
        self.assertIn('mkdir -p "$HOME/qwen-post"', installeer)
        self.assertIn('--local-dir qwen', installeer)
        self.assertIn('mlx_lm.generate --model ./qwen', vraag)
        self.assertIn('REST-API', (DOCS/INSTALLATIE).read_text())

    def test_kopieerblokken(self):
        for k in REEKS:
            with self.subTest(methode=k):
                script, *acties = self.blokken(link(k))
                self.assertIn(f"cat > {k}.py <<'PY'", script)
                code = script.split("<<'PY'\n")[1].split('\nPY\n')[0]
                compile(code, k, 'exec')
                self.assertNotIn('caffeinate', script)
                self.assertEqual('--kort' in script, k == KOP)
                opdrachten = '\n'.join(acties)
                self.assertNotRegex(opdrachten, r'curl|uv pip|hf download')
                self.assertIn(f'{k}.py mail', opdrachten)
                self.assertIn(f'{k}.py meet', opdrachten)
                self.assertEqual(f'{k}.py train' in opdrachten, k != 'basis')
                self.assertEqual('--kort' in opdrachten, k == KOP)
                if k == KOP:
                    self.assertIn('--kort train', acties[0])
                    self.assertIn('--kort meet', acties[0])
                    self.assertIn('--kort mail', acties[1])
