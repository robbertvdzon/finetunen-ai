"""Seriële MLX-proeven. Gebruik .venv/bin/python zeven_run.py --model PAD."""
import argparse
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
from zeven_data import MAP, ROOT, NAMEN, HAND, DOEL, lees
from plan_inlichtingen import AFDELINGEN, VARIANTEN
from exporteer_finetuning import handmatig_cijfer

sys.path.insert(0,str(ROOT/'docs/qwen'))
import router

W=ROOT/'proef/zeven'
CODES=dict(zip('ABCDEFG',NAMEN))
TERMS=[r[1] for r in AFDELINGEN]
DEFS=['algemene vraag over diensten, prijzen of voorwaarden','eerste reparatie of monteursbezoek aanvragen',
      'bestaande afspraak afstemmen, wijzigen of annuleren','probleem na een eerdere reparatie',
      'los onderdeel zoeken, kopen, volgen of ruilen','bestaande factuur, betaling of terugbetaling',
      'meerdere verzoeken waarvoor verschillende afdelingen nodig zijn']
METHODES={'B1':'classificatielaag','B2':'lora','B3':'volledig'}
BRON={f'C{i}':bron for i,(_,bron) in enumerate(VARIANTEN,1)}
TAKEN=['A1','A2','A3',*METHODES,'V1','V2','V3',*BRON]
router.AFDELINGEN=CODES
router.CODES={v:k for k,v in CODES.items()}


def schrijf(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(p)


def laad(p):
    return json.loads(p.read_text())


def encodeer(tok,records,*,training=False,letters=False):
    kop='\n'.join(f'{x} = {y}' for x,y in zip(CODES if letters else TERMS,DEFS))
    vraag='Kies de juiste letter uit de lijst.' if letters else 'Kies het juiste trefwoord uit de lijst.'
    eind='Letter:' if letters else 'Trefwoord:'
    chat=tok.apply_chat_template([{'role':'user','content':kop+'\n\nKlantmail:\n{bericht}\n\n'+vraag}],
                                 tokenize=False,add_generation_prompt=True)+eind
    opties=[tok.encode(' '+w,add_special_tokens=False) for w in (CODES if letters else TERMS)]
    assert all(len(o)==1 for o in opties)
    uit=[]
    for r in records:
        x=tok.encode(chat.replace('{bericht}',r['onderwerp']+'\n'+r['mail']),add_special_tokens=False)
        if training:
            y=opties[NAMEN.index(r['afdeling'])]
            if len(x)>509:
                raise ValueError(r['id'])
            uit.append((x+y+[tok.eos_token_id],len(x)))
        else:
            uit.append(x)
    return uit


def tellen(records,antwoorden,drempel=0):
    return router.tel(records,antwoorden,drempel,handmatig=True)


def kies(records,antwoorden):
    def rang(d):
        r=tellen(records,antwoorden,d)
        a=r['aantallen']
        return r['foutpunten'],a.get('verkeerde_specialist',0)+a.get('verkeerde_klantenservice',0),d
    d=min(range(101),key=rang)
    return d,tellen(records,antwoorden,d)


def logits(model,tok,reeksen,letters=False,kop=None):
    import mlx.core as mx
    import vergelijk as v
    ids=mx.array([tok.encode(' '+t,add_special_tokens=False)[0] for t in (CODES if letters else TERMS)])
    scores=np.empty((len(reeksen),7),dtype=np.float32)
    ms=np.empty(len(reeksen))
    for ix,x,n in v.batches(reeksen,grootte=8):
        start=time.perf_counter()
        h=model.model(x)
        laatste=h[mx.arange(len(ix)),n-1]
        if kop is None:
            z=model.model.embed_tokens.as_linear(laatste)[:,ids]
        else:
            masker=mx.arange(x.shape[1])[None,:]<n[:,None]
            gem=(h.astype(mx.float32)*masker[:,:,None]).sum(axis=1)/n[:,None]
            z=kop(mx.concatenate([gem,laatste.astype(mx.float32)],axis=1))
        scores[list(ix)]=np.array(z.astype(mx.float32))
        ms[list(ix)]=1000*(time.perf_counter()-start)/len(ix)
    assert np.isfinite(scores).all()
    return scores,ms


def kies_codes(z,ms):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    return [dict(code='ABCDEFG'[i],score=float(r[i]),ms=round(float(t),4)) for i,r,t in zip(p.argmax(1),p,ms)]


def meetdoelen(code):
    if code in BRON:
        return [code]
    bron=code.replace('V','B')
    doelen=[k for k,b in BRON.items() if b==bron]
    if not doelen:
        raise ValueError(code)
    return doelen


def taak(code,pad):
    import mlx.core as mx
    import vergelijk as v
    v.AFDELINGEN=CODES
    v.CODES=router.CODES
    v.encodeer=encodeer
    v.tel=tellen
    v.drempel_en_telling=kies
    v.cijfer=handmatig_cijfer
    v.uitkomsten=lambda q,t,r:kies_codes(*logits(q,t,r))
    bron=BRON.get(code,code.replace('V','B'))
    mapje=W/bron
    args=SimpleNamespace(model=pad,methode=METHODES.get(bron,'basis'),basisgewichten=None,
                         uitvoer=mapje,validatie=MAP/'validatie.jsonl',trainmails=MAP/'train.jsonl',max_stappen=50000)
    if code in METHODES:
        if (mapje/'validatiecurve.jsonl').exists():
            mapje.rename(W/(code+'-afgebroken-'+str(int(time.time()))))
        v.trainen(args)
        return
    if bron in METHODES:
        q,tok,_,_,kop=v.geladen(args)
    else:
        q,tok,_=v.bouw(pad,'basis')
        q.eval()
        kop=None
    test=code.startswith('C')
    letters=bron=='A1'
    if test:
        assert (W/'vast.json').exists()
    records=lees(MAP/('eindtest.jsonl' if test else 'validatie.jsonl'))
    assert Counter(r['afdeling'] for r in records)==DOEL
    reeksen=encodeer(tok,records,letters=letters)
    logits(q,tok,reeksen[:8],letters,kop)
    doelen=meetdoelen(code)
    correctie=[0.0]*7
    if not test and any(k in ('C3','C6','C8') for k in doelen):
        selectie=lees(args.trainmails)[:250]
        correctie=logits(q,tok,encodeer(tok,selectie))[0].mean(axis=0).tolist()
    mx.reset_peak_memory()
    start=time.perf_counter()
    z,ms=logits(q,tok,reeksen,letters,kop)
    for k in doelen:
        bias=laad(W/'vast.json')[k]['bias'] if test else correctie if k in ('C3','C6','C8') else [0.0]*7
        antwoorden=kies_codes(z-np.array(bias),ms)
        duur=time.perf_counter()-start
        d=laad(W/'vast.json')[k]['drempel'] if test else kies(records,antwoorden)[0]
        met=tellen(records,antwoorden,d)
        zonder=tellen(records,antwoorden)
        resultaat=dict(variant=k,code=code,drempel=d,bias=bias,met=met,zonder=zonder,
                       cijfer=handmatig_cijfer(met),ms=statistics.median(ms),duur=duur,gb=mx.get_peak_memory()/1e9)
        schrijf(W/(k+('.json' if test else '-validatie.json')),resultaat)
        print(k,d,resultaat['cijfer'],met['aantallen'],flush=True)


def klaar(code):
    if code in METHODES:
        return (W/code/'training.json').exists()
    if code in BRON:
        return (W/(code+'.json')).exists()
    return all((W/(k+'-validatie.json')).exists() for k in meetdoelen(code))


def run(pad):
    W.mkdir(exist_ok=True,parents=True)
    slot=(W/'slot').open('a')
    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for code in TAKEN:
        if klaar(code):
            continue
        if code=='C1' and not (W/'vast.json').exists():
            vast={}
            for k in BRON:
                v=laad(W/(k+'-validatie.json'))
                vast[k]={a:v[a] for a in ['drempel','bias']}
            schrijf(W/'vast.json',vast)
        schrijf(W/'status.json',dict(bezig=code,start=time.time()))
        with (W/(code+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'--model',str(pad),'--taak',code],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        assert klaar(code)
    schrijf(W/'status.json',dict(bezig='',klaar=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--taak',choices=TAKEN)
    args=parser.parse_args()
    if args.taak:
        taak(args.taak,args.model)
    else:
        run(args.model)
