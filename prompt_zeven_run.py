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
import prompt_duizend as nieuw

W = STAND.parent
VALIDATIE = z.MAP / 'validatie.jsonl'
TRAIN = z.MAP / 'train.jsonl'
EIND = nieuw.EIND
HER = W/'duizend'
HERSTAND = HER/'voortgang.json'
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


def meet(modelpad, code, prompt, adapter=None, *, hermeting=False):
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
    records = z.lees(EIND if test else nieuw.VALIDATIE if hermeting else VALIDATIE)
    verdeling = nieuw.VERDELING if hermeting or test else z.DOEL
    assert Counter(m['afdeling'] for m in records) == verdeling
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
    d['set'] = vingerafdruk(EIND if test else nieuw.VALIDATIE if hermeting else VALIDATIE)
    z.schrijf((HER if hermeting else W)/f'{code}.json', d)
    print(code, eerste['goed'], 'van', len(records) if hermeting or test else 935, flush=True)


def status(code, **velden):
    stand = z.laad(STAND) if STAND.exists() else {}
    stand[code] = velden
    z.schrijf(STAND, stand)


def klaar(code):
    d = z.laad(W/f'{code}.json')
    n = d['zonder']['goed']
    if code.startswith('F'):
        status(code,**samenvatting(code,d))
        return
    tijd = z.laad(RESULTAAT/'training.json')['seconden'] if code=='E3' else d['duur']
    status(code, status='Klaar', direct=getal(100*n/935,1)+'%', aantal=n, missers=935-n,
           ms=getal(d['ms'],1), gb=getal(d['gb'])+' GB', duur=duur(tijd),
           pagina=f'prompt-zeven-{code}.html')


def winnaar():
    scores = {k:z.laad(W/f'{k}.json')['zonder']['goed'] for k in PROMPTS}
    beste = max((k for k in scores if k != 'D1'), key=scores.get)
    return beste, scores[beste] > scores['D1']


def train(pad, prompt):
    import vergelijk as v

    class EersteKeuze(v.Checkpoints):
        def controleer(self, stap, train_info=None):
            training = self.model.training
            self.model.eval()
            try:
                antwoorden = self.voorspel()
                goed = sum(m['afdeling'] == z.CODES[a['code']]
                           for m,a in zip(self.records,antwoorden,strict=True))
                punt = dict(stap=stap, goed=goed, prompt=prompt,
                            train_loss=None if train_info is None else float(train_info['train_loss']))
                if self.beste is None or goed > self.beste:
                    self.beste = goed
                    self.stilstand = 0
                    v.bewaar_gewichten(self.pad / 'beste.safetensors', self.model)
                    z.schrijf(self.pad / 'beste.json', punt)
                elif stap:
                    self.stilstand += 1
                punt['stilstand'] = self.stilstand
                with (self.pad/'validatiecurve.jsonl').open('a') as f:
                    print(json.dumps(punt, allow_nan=False),file=f)
                print(f'Stap {stap}: {goed}/935 goed, beste {self.beste}/935',flush=True)
                if stap >= self.min_stappen and self.stilstand >= v.GEDULD:
                    raise v.StopOpValidatie()
            finally:
                self.model.train(training)

    v.Checkpoints = EersteKeuze
    v.encodeer = lambda tok,rs,training=False: encodeer(tok,rs,prompt,training)
    v.uitkomsten = lambda q,t,r: z.kies_codes(*z.logits(q,t,r))
    v.AFDELINGEN = z.CODES
    v.CODES = z.router.CODES
    args = SimpleNamespace(model=pad,methode='lora',basisgewichten=None,uitvoer=RESULTAAT,
                           validatie=VALIDATIE,trainmails=TRAIN,max_stappen=50000)
    if not (RESULTAAT/'training.json').is_file():
        if (RESULTAAT/'validatiecurve.jsonl').exists():
            RESULTAAT.rename(W/f'E3-afgebroken-{int(time.time())}')
        v.trainen(args)
    meet(pad,'E3',prompt,RESULTAAT)
    d = z.laad(W/'E3.json')
    assert d['zonder']['goed'] == z.laad(RESULTAAT/'beste.json')['goed']


def vingerafdruk(p):
    from hashlib import sha256
    with p.open('rb') as f:
        h = sha256()
        for blok in iter(lambda: f.read(1024*1024),b''):
            h.update(blok)
        return h.hexdigest()


def samenvatting(code,d):
    n = d['zonder']['goed']
    return dict(status='Klaar', direct=getal(n/10,1)+'%', aantal=n, missers=1000-n,
                ms=getal(d['ms'],1), gb=getal(d['gb'])+' GB', duur=duur(d['duur']),
                pagina=f'prompt-zeven-{code}.html')


def herstatus(code, **velden):
    stand = z.laad(HERSTAND) if HERSTAND.exists() else {}
    stand[code] = velden
    z.schrijf(HERSTAND,stand)


def hermeet(pad):
    # De adapter is bewaard. Geen aanroep van train() in deze fase.
    HER.mkdir(exist_ok=True)
    codes = [k for k in VOLGORDE if not k.startswith('F')]
    beste, extra = winnaar()
    for code in codes:
        if code=='E3' and not extra:
            herstatus(code,status='Overgeslagen')
            continue
        p = HER/f'{code}.json'
        if not p.exists():
            herstatus(code,status='Bezig',start=time.time())
            with (HER/f'{code}.log').open('a') as log:
                subprocess.run([sys.executable,'-u',__file__,str(pad),'hermeet',code],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        d = z.laad(p)
        assert d['set']==vingerafdruk(nieuw.VALIDATIE)
        herstatus(code,**samenvatting(code,d))
    scores = {k:z.laad(HER/f'{k}.json')['zonder']['goed'] for k in PROMPTS}
    assert max((k for k in scores if k!='D1'),key=scores.get)==beste
    assert (scores[beste]>scores['D1']) == extra


def validatie(pad,code):
    beste,_ = winnaar()
    prompt = code if code in PROMPTS else 'D1' if code=='E1' else beste
    adapter = {'E1':ADAPTER,'E2':ADAPTER,'E3':RESULTAAT}.get(code)
    meet(pad,code,prompt,adapter,hermeting=True)


def vastleggen():
    beste, extra = winnaar()
    instellingen = dict(prompts=PROMPTS, winnaar=beste, training=extra,
                        validatie=vingerafdruk(nieuw.VALIDATIE),mails=vingerafdruk(EIND),adapter=vingerafdruk(ADAPTER/'beste.safetensors'),
                        nieuw=vingerafdruk(RESULTAAT/'beste.safetensors') if extra else None)
    bestand = W/'vast.json'
    if not bestand.exists():
        z.schrijf(bestand, instellingen)
    assert z.laad(bestand) == json.loads(json.dumps(instellingen))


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
        elif code=='E3' and extra:
            train(pad,beste)
        elif code.startswith('F'):
            # De seriële hoofdtaak houdt het modelslot vast tijdens de hermetingen.
            if code=='F1':
                hermeet(pad)
            assert HERSTAND.exists()
            vastleggen()
            herstatus(code,status='Bezig',start=time.time())
            prompt = 'D1' if code in ('F1','F3') else beste
            adapter = {'F3':ADAPTER,'F4':ADAPTER,'F5':RESULTAAT}.get(code)
            meet(pad,code,prompt,adapter)
            herstatus(code,**samenvatting(code,z.laad(W/f'{code}.json')))
        else:
            raise ValueError(code)


if __name__ == '__main__':
    pad = Path(sys.argv[1])
    if len(sys.argv) == 2:
        serie(pad, VOLGORDE)
    elif sys.argv[2]=='hermeet':
        validatie(pad,sys.argv[3])
    else:
        taak(pad,sys.argv[2])
