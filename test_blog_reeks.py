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
                self.assertIn('--kort', script)
                opdrachten = '\n'.join(acties)
                self.assertNotRegex(opdrachten, r'curl|uv pip|hf download')
                self.assertIn(f'{k}.py mail', opdrachten)
                self.assertIn(f'{k}.py meet', opdrachten)
                self.assertEqual(f'{k}.py train' in opdrachten, k != 'basis')
                self.assertIn('--kort meet', opdrachten)
                self.assertIn('400 if naam == "train" else 100', script)
                if k != 'basis':
                    self.assertIn('interval = 10 if kort else 100' if k == KOP else 'steps_per_report=10 if kort else 100', script)
                    self.assertIn('stappen_per_ronde if kort else 50000' if k == KOP else 'iters=50 if kort else 50000', script)
                    self.assertIn('--kort train', acties[0])
                    self.assertIn('--kort meet', acties[0])
                    self.assertIn('--kort mail', acties[1])

    def test_generate(self):
        for k in REEKS:
            with self.subTest(methode=k):
                html = (DOCS/link(k)).read_text()
                blokken = self.blokken(link(k))[1:]
                opdrachten = [s for s in blokken if '.venv/bin/mlx_lm.generate ' in s]
                if k in (KOP, 'adapterlagen'):
                    self.assertFalse(opdrachten)
                    self.assertIn('Waarom werkt <code>mlx_lm.generate</code> hier niet?', html)
                    continue
                self.assertEqual(len(opdrachten), 1 if k == 'basis' else 2)
                for opdracht in opdrachten:
                    self.assertIn('--prefill-response', opdracht)
                    self.assertEqual('--adapter-path' in opdracht, k != 'basis')
                    self.assertEqual('--model ./qwen-4bit' in opdracht, k == 'qlora')
                if k != 'basis':
                    self.assertIn(f'--adapter-path ./{k}-kort/mlx', opdrachten[0])
                    self.assertIn(f'--adapter-path ./{k}/mlx', opdrachten[1])
                    config, = [s for s in blokken if 'adapter_config.json' in s]
                    self.assertIn(f'for map in {k}-kort {k}', config)
                    self.assertIn('"fine_tune_type":"lora"' if k in ('lora','qlora')
                                  else '"fine_tune_type":"full"', config)
