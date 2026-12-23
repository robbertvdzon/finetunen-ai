"""Vergelijk de gepubliceerde pagina's byte voor byte met de gepushte revisie."""
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
from reeks_duizend import REEKS,ROOT
from handleiding_reeks import INSTALLATIE, link


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def controleer():
    rev=git('rev-parse','HEAD').decode().strip()
    assert git('ls-remote','origin','refs/heads/main').decode().split()[0]==rev
    bestanden=[INSTALLATIE, 'methoden/index.html', 'methoden/archief.html', 'index.html', *(f'methoden/reeks-{key}.html' for key in REEKS)]
    bestanden.extend(link(k) for k in REEKS)
    bestanden.extend(['kopieer.js','qwen/artikel.css','assets/qwen-route-zeven.svg'])
    bestanden.extend(f'assets/qwen-route-{key}.svg' for key in REEKS)
    for pad in bestanden:
        inhoud=git('show',rev+':docs/'+pad)
        assert inhoud==(ROOT/'docs'/pad).read_bytes()
        for poging in range(35):
            url='https://robbertvdzon.github.io/finetunen-ai/'+pad.removesuffix('index.html')+f'?v={rev}-{poging}'
            try:
                with urlopen(url,timeout=12) as res:
                    if res.read()==inhoud:
                        break
            except OSError:
                pass
            time.sleep(4)
        else:
            raise RuntimeError(f'Publicatie van {pad} nog niet bevestigd')
    print('Live',rev,len(bestanden),'bestanden')


if __name__=='__main__':
    controleer()
