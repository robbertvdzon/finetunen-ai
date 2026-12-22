"""Start na meet_prompts.py met .venv/bin/python meet_vormen.py."""
import fcntl
import json
import re
import time
from math import exp
from urllib.request import Request, urlopen
from meet_prompts import W, DATA, bewaar, beoordeel, router, INSTRUCTIES, nummer, tijd, handmatig_cijfer

VORM = {"naam": "Geef uitsluitend de afdelingsnaam.",
        "json": 'Geef uitsluitend JSON met één veld, bijvoorbeeld {"afdeling":"Planning"}.',
        "reden": 'Geef uitsluitend JSON, bijvoorbeeld {"afdeling":"Planning","reden":"Afspraak wijzigen"}. Licht kort toe.'}


def lees_antwoord(tekst, logs, vorm):
    if vorm == "naam":
        naam = tekst.strip()
        begin = len(tekst)-len(tekst.lstrip())
    else:
        try:
            obj=json.loads(tekst)
        except ValueError:
            return "",0
        if not isinstance(obj,dict) or set(obj)!=({"afdeling"} if vorm=="json" else {"afdeling","reden"}):
            return "",0
        if vorm=="reden" and (not isinstance(obj["reden"],str) or not obj["reden"].strip()):
            return "",0
        naam=obj["afdeling"]
        match=re.search(r'"afdeling"\s*:\s*"([^"]+)"',tekst)
        if not match or match[1]!=naam:
            return "",0
        begin=match.start(1)
    code=router.CODES.get(naam.lower().replace(" ","_"),"")
    if not code:
        return "",0
    if "".join(t["token"] for t in logs)!=tekst:
        raise ValueError("Tokenposities komen niet overeen met antwoord")
    pos=0
    som=0
    for t in logs:
        einde=pos+len(t["token"])
        if einde>begin and pos<begin+len(naam):
            som+=t["logprob"]
        pos=einde
    return code,exp(som)


def vraag(mail,prompt,vorm):
    payload=router.verzoek("reparatiemail-basis",mail)
    payload["messages"][0]["content"]=prompt
    payload["options"]["num_predict"]=96
    start=time.monotonic()
    with urlopen(Request(router.URL,json.dumps(payload).encode(),{"Content-Type":"application/json"}),timeout=120) as r:
        antwoord=json.load(r)
    tekst=antwoord["message"]["content"]
    code,score=lees_antwoord(tekst,antwoord["logprobs"],vorm)
    return dict(id=mail["id"],code=code,score=score,tekst=tekst,ms=round(1000*(time.monotonic()-start),2))


def hoofd():
    slot=(W/"slot").open("a")
    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pad=W/"voortgang.json"
    status=json.loads(pad.read_text())
    mails=router.lees(DATA/"validatie-1000.jsonl")
    def rang(k):
        d=json.loads((W/k/"meting.json").read_text())
        a=d["zonder_drempel"]["aantallen"]
        return d["met_drempel"]["foutpunten"],-a.get("goed_specialist",0)-a.get("goed_klantenservice",0)
    winnaar=min((k for k in INSTRUCTIES if k!="huidig"),key=rang)
    assert winnaar=="voorbeelden"
    bron=json.loads((W/winnaar/"meting.json").read_text())
    for vorm in ["letter",*VORM]:
        key="vorm-"+vorm
        if status.get(key,{}).get("status")=="Klaar":
            continue
        p=W/key
        p.mkdir(exist_ok=True)
        if vorm=="letter":
            bewaar(p/"meting.json",bron)
            status[key]=dict(status[winnaar],meetduur="Hergebruikt")
            bewaar(pad,status)
            continue
        status[key]={"status":"Bezig"}
        bewaar(pad,status)
        prompt=bron["prompt"].replace("Antwoord met één letter.",VORM[vorm])
        for c,naam in router.AFDELINGEN.items():
            label=naam.replace("_"," ").capitalize()
            prompt=re.sub("^"+c+" ","",prompt,flags=re.M)
            prompt=re.sub(" "+c+"$"," "+label,prompt,flags=re.M)
        log=p/"antwoorden.jsonl"
        antwoorden=router.lees(log) if log.exists() else []
        assert [x["id"] for x in antwoorden]==[m["id"] for m in mails[:len(antwoorden)]]
        with log.open("a",buffering=1) as uit:
            for mail in mails[len(antwoorden):]:
                r=vraag(mail,prompt,vorm)
                uit.write(json.dumps(r,ensure_ascii=False)+"\n")
                antwoorden.append(r)
        d=beoordeel(mails,antwoorden)
        d.update(prompt=prompt,testduur_seconden=sum(r["ms"] for r in antwoorden)/1000)
        bewaar(p/"meting.json",d)
        met=d["met_drempel"]
        a=met["aantallen"]
        status[key]=dict(status="Klaar",drempel=str(d["drempel"])+"%",cijfer=nummer(handmatig_cijfer(met),2),
            automatisch_goed=a.get("goed_specialist",0)+a.get("goed_klantenservice",0),
            ongeldig=met["ongeldige_codes"],meetduur=tijd(d["testduur_seconden"]),
            **{k:a.get(k,0) for k in ("goed_specialist","goed_klantenservice","terecht_handmatig","verkeerde_specialist","verkeerde_klantenservice","onnodig_handmatig")})
        bewaar(pad,status)


if __name__=="__main__":
    hoofd()
