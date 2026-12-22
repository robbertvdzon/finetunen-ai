"""Controleer of de gepubliceerde stand overeenkomt met de commit op main."""
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
from plan_prompt_zeven import STAND, ROOT, PAGINA, HERSTAND


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def controleer():
    rev = git('rev-parse', 'HEAD').decode().strip()
    assert git('ls-remote','origin','refs/heads/main').decode().split()[0] == rev
    basis = 'docs/methoden/'
    index = git('show',rev+':'+basis+'index.html').decode()
    delen = json.loads((HERSTAND if HERSTAND.exists() else STAND).read_text())
    online = []
    for code,rij in delen.items():
        bestand = f'prompt-zeven-{code}.html'
        if f'href="{bestand}"' in index:
            online.append(bestand)
    for bestand in ['index.html', PAGINA, *online]:
        verwacht = git('show', rev+':'+basis+bestand)
        assert verwacht == (ROOT/basis/bestand).read_bytes()
        for poging in range(35):
            url = f'https://robbertvdzon.github.io/reparatiedienst-ai/methoden/{bestand}?v={rev}-{poging}'
            try:
                with urlopen(url, timeout=12) as res:
                    if res.read() == verwacht:
                        break
            except OSError:
                pass
            time.sleep(4)
        else:
            raise RuntimeError(f'{bestand} nog niet gepubliceerd')
    print('Live',rev,online)


if __name__ == '__main__':
    controleer()
