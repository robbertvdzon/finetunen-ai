"""Vergelijk per opgeslagen model beide instructies met dezelfde MLX-runtime."""
import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace
import time
from meet_prompts import W, DATA, bewaar, beoordeel, router, instructie, nummer, tijd, handmatig_cijfer
from hermeet_finetuning import WERK, WERK_HERMETING, WACHTRIJ, EXTRA_PROEF


def checkpoint(model,m):
    import vergelijk as v
    if m=="basis":
        q,t,_=v.bouw(model,"basis")
        return q.eval(),t,None
    extra=m==EXTRA_PROEF
    args=SimpleNamespace(model=model,methode="classificatielaag" if extra else m,
        basisgewichten=WERK/"volledig"/"beste.safetensors" if extra else None,
        uitvoer=(WERK_HERMETING if extra else WERK)/m)
    q,t,_,_,kop=v.geladen(args)
    return q,t,kop


def meet(setup,mails,prompt):
    import vergelijk as v
    router.PROMPT=prompt
    q,t,kop=setup
    start=time.monotonic()
    reeks=v.encodeer(t,mails)
    antwoorden=v.uitkomsten(q,t,reeks) if kop is None else v.classificeer(kop,v.kenmerken(q,reeks))
    duur=time.monotonic()-start
    d=beoordeel(mails,antwoorden)
    d.update(prompt=prompt,testduur_seconden=duur)
    return d


def rij(d):
    met=d["met_drempel"]
    a=met["aantallen"]
    return dict(status="Klaar",drempel=str(d["drempel"])+"%",cijfer=nummer(handmatig_cijfer(met),2),
        automatisch_goed=a.get("goed_specialist",0)+a.get("goed_klantenservice",0),
        ongeldig=met["ongeldige_codes"],meetduur=tijd(d["testduur_seconden"]),training="Hergebruikt",
        **{k:a.get(k,0) for k in ("goed_specialist","goed_klantenservice","terecht_handmatig","verkeerde_specialist","verkeerde_klantenservice","onnodig_handmatig")})


def hoofd(model):
    slot=(W/"slot").open("a")
    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pad=W/"voortgang.json"
    status=json.loads(pad.read_text())
    mails=router.lees(DATA/"validatie-1000.jsonl")
    oud=router.PROMPT
    nieuw=instructie("voorbeelden")[0]
    for m in WACHTRIJ:
        key="model-"+m
        p=W/key
        p.mkdir(exist_ok=True)
        if status.get(key,{}).get("status")=="Klaar":
            continue
        status[key]={"status":"Bezig"}
        bewaar(pad,status)
        setup=checkpoint(model,m)
        for bestand,prompt in [("referentie.json",oud),("meting.json",nieuw)]:
            if not (p/bestand).exists():
                bewaar(p/bestand,meet(setup,mails,prompt))
        del setup
        status[key]=rij(json.loads((p/"meting.json").read_text()))
        bewaar(pad,status)
        print(key,status[key],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    hoofd(parser.parse_args().model)
