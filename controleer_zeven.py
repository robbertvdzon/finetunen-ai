"""Vergelijk de actuele commit en de op GitHub Pages getoonde publicatie."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
from urllib.request import urlopen
from zeven_pagina import W, DOCS, PLAN, lees


def git(*args):
    return subprocess.check_output(['git',*args])


def controleer():
    rev=git('rev-parse','HEAD').decode().strip()
    assert git('ls-remote','origin','refs/heads/main').decode().startswith(rev)
    status=lees(W/'publicatie.json')
    urls=['index.html',PLAN]+[f'zeven-{k}.html' for k,r in status['stappen'].items() if r['link']]
    for naam in urls:
        verwacht=git('show',rev+':docs/methoden/'+naam)
        assert verwacht==(DOCS/naam).read_bytes()
        for i in range(35):
            try:
                with urlopen(f'https://robbertvdzon.github.io/reparatiedienst-ai/methoden/{naam}?versie={rev}-{i}',timeout=12) as res:
                    if res.read()==verwacht:
                        break
            except OSError:
                pass
            time.sleep(4)
        else:
            raise RuntimeError(f'{naam} nog niet live')
    status['commit']=rev
    status['hashes']={k:hashlib.sha256((DOCS/f'zeven-{k}.html').read_bytes()).hexdigest() for k,r in status['stappen'].items() if r['link']}
    (W/'live.json').write_text(json.dumps(status,indent=2))
    print(rev,status['moment'],list(status['hashes']))


if __name__=='__main__':
    controleer()
