"""Eén vaste vergelijking. Elke training en meting heeft een eigen MLX-proces."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from prompt_zeven_run import TRAIN, EIND, PROMPTS, encodeer, vingerafdruk, z
from prompt_duizend import VALIDATIE, VERDELING

ROOT = Path(__file__).resolve().parent
W = ROOT/'proef/reeks-duizend'
PROEVEN = {
    'basis': ('Zonder finetuning', 0),
    'classificatielaag': ('Classificatielaag', 15),
    'laatste-lagen': ('Laatste vier blokken', 45),
    'adapterlagen': ('Extra adapterlagen', 45),
    'lora': ('LoRA', 50),
    'ia3': ('IA³', 60),
    'bitfit': ('BitFit', 60),
    'qlora': ('QLoRA', 75),
    'prompt-tuning': ('Prompt tuning', 75),
    'prefix-tuning': ('Prefix tuning', 75),
    'volledig': ('Hele model', 100),
    'volledig-classificatielaag': ('Hele model + classificatielaag', 15),
}
COMBI = 'volledig-classificatielaag'
# De oorspronkelijke volgorde in vast.json hoort bij de opgeslagen controlesommen.
# De uitvoer en de tabel gebruiken de actuele wachtrij.
REEKS = {k: PROEVEN[k] for k in (
    'basis', 'classificatielaag', 'laatste-lagen', 'adapterlagen', 'lora',
    'ia3', 'bitfit', 'qlora', 'volledig', COMBI,
)}
INSTRUCTIE = 'D3'


def controleer_sets():
    ids, teksten = set(), set()
    for pad, n in [(TRAIN,20000), (VALIDATIE,1000), (EIND,1000)]:
        mails = z.lees(pad)
        labels = Counter(r['afdeling'] for r in mails)
        assert len(mails)==n and set(labels)==set(z.NAMEN)
        if pad != TRAIN:
            assert labels == VERDELING
        assert len({r['id'] for r in mails})==n
        assert not ids.intersection(r['id'] for r in mails)
        assert not teksten.intersection(r['mail'] for r in mails)
        ids.update(r['id'] for r in mails)
        teksten.update(r['mail'] for r in mails)


def manifest(model):
    return dict(model=vingerafdruk(model/'model.safetensors'),
                tokenizer=vingerafdruk(model/'tokenizer.json'),
                train=vingerafdruk(TRAIN), validatie=vingerafdruk(VALIDATIE),
                eindtest=vingerafdruk(EIND), instructie=list(PROMPTS[INSTRUCTIE][1:]),
                antwoorden=list(z.TERMS), afdelingen=list(z.NAMEN), volgorde=list(PROEVEN),
                batch=8, interval=100, minimum=2500, maximum=50000, geduld=5, zaad=42)


def fase(key, naam, **extra):
    z.schrijf(W/'actief.json',dict(methode=key,fase=naam,tijd=time.time(),**extra))
    print(key,naam,extra,flush=True)


def tel(mails, keuzes):
    assert len(keuzes)==len(mails)==1000
    return sum(r['afdeling']==z.CODES[k['code']] for r,k in zip(mails,keuzes,strict=True))


def voer_uit(model,key,actie):
    import mlx.core as mx
    import vergelijk as v
    import numpy as np
    config=z.laad(W/'vast.json')
    assert config == manifest(model)
    assert (v.BATCH,v.STAPGROOTTE,v.GEDULD,v.ZAAD)==(8,100,5,42)
    assert set(REEKS)-{'basis',COMBI} <= set(v.METHODEN)
    pad=W/key
    methode='classificatielaag' if key==COMBI else key
    gewichten=W/'volledig/beste.safetensors' if key==COMBI else None
    if gewichten:
        assert vingerafdruk(gewichten)==z.laad(W/'volledig/selectie.json')['gewichten']
    args=SimpleNamespace(model=model,methode=methode,basisgewichten=gewichten,uitvoer=pad,
                         validatie=VALIDATIE,trainmails=TRAIN,max_stappen=config['maximum'])
    v.AFDELINGEN=z.CODES
    v.CODES=z.router.CODES
    v.encodeer=lambda tok,rs,training=False: encodeer(tok,rs,INSTRUCTIE,training)

    def kies(q,tok,inputs):
        # Alleen de zeven toegestane antwoordtokens. Ook voor prefix en zachte invoer.
        basis=q.basis if isinstance(q,(v.Prefix,v.ZachtePrompt)) else q
        ids=mx.array([tok.encode(' '+t,add_special_tokens=False)[0] for t in z.TERMS])
        uit=[None]*len(inputs)
        for ix,tokens,lengtes in v.batches(inputs):
            h=v.verborgen(q,tokens)[mx.arange(len(ix)),lengtes-1]
            scores=basis.model.embed_tokens.as_linear(h)[:,ids]
            scores=np.array(scores.astype(mx.float32))
            if not np.isfinite(scores).all():
                raise ValueError('Ongeldige modelscores')
            for i,j in zip(ix,scores.argmax(axis=1),strict=True):
                uit[i]=dict(code='ABCDEFG'[j])
        return uit

    v.uitkomsten=kies

    class EersteKeuze(v.Checkpoints):
        def controleer(self,stap,train_info=None):
            training=self.model.training
            self.model.eval()
            try:
                goed=tel(self.records,self.voorspel())
                punt=dict(stap=stap,goed=goed,totaal=1000,tijd=time.time())
                if self.beste is None or goed>self.beste:
                    self.beste=goed
                    self.stilstand=0
                    v.bewaar_gewichten(pad/'beste.safetensors',self.model)
                    z.schrijf(pad/'beste.json',punt)
                else:
                    self.stilstand+=1
                punt['stilstand']=self.stilstand
                with (pad/'validatiecurve.jsonl').open('a') as f:
                    print(json.dumps(punt),file=f)
                fase(key,'Training',stap=stap,goed=goed,beste=self.beste)
                if stap>=self.min_stappen and self.stilstand>=v.GEDULD:
                    raise v.StopOpValidatie()
            finally:
                self.model.train(training)

    v.Checkpoints=EersteKeuze
    if actie=='train':
        if key=='volledig':
            from functools import partial
            mx.set_cache_limit(256*1024**2)
            v.TrainingArgs=partial(v.TrainingArgs,grad_checkpoint=True)
        if methode=='classificatielaag':
            origineel=v.kenmerken
            def kenmerken(q,inputs):
                if len(inputs)!=20000:
                    return origineel(q,inputs)
                # Volledige batches van 16, steeds 1.000 verwerkte mails melden.
                klaar=0
                normaal=v.batches
                def batches(*a,**kw):
                    nonlocal klaar
                    for ix,t,l in normaal(*a,**kw):
                        yield ix,t,l
                        klaar+=len(ix)
                        if klaar%1000<len(ix):
                            fase(key,'Kenmerken berekenen',mails=klaar)
                v.batches=batches
                try:
                    return origineel(q,inputs)
                finally:
                    v.batches=normaal
            v.kenmerken=kenmerken
        v.trainen(args)
        return
    if key=='basis':
        q,tok,_=v.bouw(model,'basis')
        q.eval()
        kop=None
    else:
        q,tok,_,beste,kop=v.geladen(args)
    selectie=dict(methode=key,gewichten=vingerafdruk(pad/'beste.safetensors') if key!='basis' else config['model'],
                  stap=0 if key=='basis' else beste['stap'],instellingen=vingerafdruk(W/'vast.json'))
    if kop is not None:
        selectie['normalisatie']=vingerafdruk(pad/'normalisatie.safetensors')
    if gewichten:
        selectie['basisgewichten']=vingerafdruk(gewichten)
    for soort,bron in [('validatie',VALIDATIE),('eindtest',EIND)]:
        fase(key,'Validatie' if soort=='validatie' else 'Eindtest')
        mails=z.lees(bron)
        inputs=v.encodeer(tok,mails)
        keuzes=kies(q,tok,inputs) if kop is None else v.classificeer(kop,v.kenmerken(q,inputs))
        goed=tel(mails,keuzes)
        if soort=='validatie':
            if key!='basis':
                assert goed==beste['goed'],(goed,beste)
            selectie['validatie']=goed
            if (pad/'selectie.json').exists():
                assert selectie==z.laad(pad/'selectie.json')
            else:
                z.schrijf(pad/'selectie.json',selectie)
        rijen=[dict(id=r['id'],verwacht=r['afdeling'],gekozen=z.CODES[a['code']])
               for r,a in zip(mails,keuzes,strict=True)]
        z.schrijf(pad/(soort+'.json'),dict(goed=goed,fout=1000-goed,totaal=1000,
                  bron=config[soort],selectie=vingerafdruk(pad/'selectie.json'),resultaten=rijen,tijd=time.time()))
        print(soort,goed,'van 1000',flush=True)


def serie(model):
    W.mkdir(exist_ok=True,parents=True)
    z.W.mkdir(exist_ok=True,parents=True)
    with (z.W/'slot').open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        controleer_sets()
        vast=manifest(model)
        if (W/'vast.json').exists():
            assert z.laad(W/'vast.json')==vast
        else:
            z.schrijf(W/'vast.json',vast)
        for key in REEKS:
            pad=W/key
            if (pad/'eindtest.json').exists():
                continue
            if key==COMBI and not (W/'volledig/selectie.json').exists():
                continue
            for poging in range(2):
                try:
                    if not (pad/'training.json').exists() and (pad/'validatiecurve.jsonl').exists():
                        pad.rename(W/f'afgebroken-{key}-{time.time_ns()}')
                    pad.mkdir(exist_ok=True)
                    with (W/f'{key}.log').open('a') as log:
                        for actie in ('train','meet'):
                            if actie=='train' and (key=='basis' or (pad/'training.json').exists()):
                                continue
                            fase(key,'Voorbereiden' if actie=='train' else 'Model laden')
                            subprocess.run([sys.executable,'-u',__file__,str(model),key,actie],
                                stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(slot.fileno(),))
                    assert (pad/'eindtest.json').exists()
                    (W/f'{key}.fout').unlink(missing_ok=True)
                    break
                except subprocess.CalledProcessError:
                    fase(key,'Onderbroken')
                    if poging==0:
                        time.sleep(20)
                    else:
                        (W/f'{key}.fout').write_text('Zie het lokale logboek.')
        klaar=all((W/k/'eindtest.json').exists() for k in REEKS)
        fase(None,'Afgerond' if klaar else 'Controle nodig')
        if not klaar:
            raise SystemExit(1)


if __name__=='__main__':
    model=Path(sys.argv[1]).resolve()
    if len(sys.argv)==2:
        serie(model)
    else:
        voer_uit(model,*sys.argv[2:])
