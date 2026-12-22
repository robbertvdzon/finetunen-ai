"""Voer de Nederlandse promptvergelijking serieel uit in een eigen werkmap."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
from plan_prompt_zeven import STAND, PROMPTS, VOLGORDE
import zeven_run as z
from zeven_pagina import duur, getal

W = STAND.parent
VALIDATIE = z.MAP / 'validatie.jsonl'
TRAIN = z.MAP / 'train.jsonl'
EIND = W / 'eindtest.jsonl'
ADAPTER = z.W / 'B2'
RESULTAAT = W / 'E3'


def encodeer(tok, records, prompt, training=False):
    _, systeem, tekst = PROMPTS[prompt]
    chat = [{'role': 'system', 'content': systeem}] if systeem else []
    chat.append({'role': 'user', 'content': tekst.replace('[onderwerp]\n[mailtekst]', '{bericht}')})
    invoer = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + 'Trefwoord:'
    opties = [tok.encode(' ' + t, add_special_tokens=False) for t in z.TERMS]
    assert all(len(o) == 1 for o in opties)
    uit = []
    for r in records:
        x = tok.encode(invoer.replace('{bericht}', r['onderwerp'] + '\n' + r['mail']), add_special_tokens=False)
        if len(x) > 509:
            raise ValueError(f'Te lange mail {r["id"]}')
        if training:
            uit.append((x + opties[z.NAMEN.index(r['afdeling'])] + [tok.eos_token_id], len(x)))
        else:
            uit.append(x)
    return uit


def meet(modelpad, code, prompt, adapter=None):
    import mlx.core as mx
    import vergelijk as v
    v.AFDELINGEN = z.CODES
    v.CODES = z.router.CODES
    if adapter:
        args = SimpleNamespace(model=modelpad, methode='lora', uitvoer=adapter, basisgewichten=None)
        q,tok,_,_,_ = v.geladen(args)
    else:
        q,tok,_ = v.bouw(modelpad, 'basis')
        q.eval()
    test = code.startswith('F')
    records = z.lees(EIND if test else VALIDATIE)
    assert Counter(m['afdeling'] for m in records) == z.DOEL
    reeksen = encodeer(tok, records, prompt)
    if prompt == 'D1':
        assert reeksen == z.encodeer(tok, records)
    z.logits(q, tok, reeksen[:8])
    mx.reset_peak_memory()
    start = time.perf_counter()
    scores, ms = z.logits(q, tok, reeksen)
    tijd = time.perf_counter() - start
    antwoorden = z.kies_codes(scores.astype(np.float64), ms)
    eerste = z.tellen(records, antwoorden)
    d = dict(code=code, prompt=prompt, zonder=eerste, ms=statistics.median(ms), duur=tijd,
             gb=mx.get_peak_memory()/1e9)
    z.schrijf(W/f'{code}.json', d)
    print(code, eerste['goed'], 'van 935', flush=True)


def status(code, **velden):
    stand = z.laad(STAND) if STAND.exists() else {}
    stand[code] = velden
    z.schrijf(STAND, stand)


def klaar(code):
    d = z.laad(W/f'{code}.json')
    n = d['zonder']['goed']
    status(code, status='Klaar', direct=getal(100*n/935,1)+'%', aantal=n, missers=935-n,
           ms=getal(d['ms'],1), gb=getal(d['gb'])+' GB', duur=duur(d['duur']),
           pagina=f'prompt-zeven-{code}.html')


def winnaar():
    scores = {k:z.laad(W/f'{k}.json')['zonder']['goed'] for k in PROMPTS}
    beste = max((k for k in scores if k != 'D1'), key=scores.get)
    return beste, scores[beste] > scores['D1']


def serie(pad, codes):
    W.mkdir(exist_ok=True, parents=True)
    z.W.mkdir(exist_ok=True, parents=True)
    with (z.W/'slot').open('a') as slot:
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for code in codes:
            if code in ('E3','F5') and not winnaar()[1]:
                status(code,status='Overgeslagen')
                continue
            if not (W/f'{code}.json').exists():
                status(code, status='Bezig', start=time.time())
                with (W/f'{code}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u',__file__,str(pad),code],
                                   stdout=log, stderr=subprocess.STDOUT,check=True)
            klaar(code)


def taak(pad,code):
    if code in PROMPTS:
        meet(pad,code,code)
    else:
        beste, extra = winnaar()
        if code in ('E1','E2'):
            meet(pad,code,'D1' if code=='E1' else beste,ADAPTER)
        else:
            raise ValueError(code)


if __name__ == '__main__':
    pad = Path(sys.argv[1])
    if len(sys.argv) == 2:
        serie(pad, VOLGORDE[:8])
    else:
        taak(pad,sys.argv[2])
