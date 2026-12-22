"""Nederlandstalige promptvergelijking. Start met .venv/bin/python meet_prompts.py."""
import fcntl
import json
import sys
import time
from math import exp
from urllib.request import Request, urlopen
from promptwachtrij import WERK_PROMPTS as W, INSTRUCTIES
from vergelijk_finetuning import SCRIPTS, DATA
from exporteer_finetuning import handmatig_cijfer, nummer, tijd

sys.path.insert(0, str(SCRIPTS))
import router

KORT = """Kies één afdeling. Geef alleen de letter.
A Klantenservice
B Nieuwe reparaties
C Planning
D Nazorg
E Onderdelen
F Facturatie"""
REGELS = """Kies de afdeling die het verzoek moet uitvoeren. Geef alleen de letter.
A Algemene informatie, onduidelijk verzoek of meerdere losse vragen.
B Eerste reparatie aanvragen voor een defect.
C Bestaande afspraak wijzigen of bevestigen.
D Klacht over een uitgevoerde reparatie.
E Los onderdeel bestellen, omruilen of navragen.
F Bestaande rekening of betaling bespreken.
Let op wat de klant vraagt. Het noemen van een apparaat maakt de vraag nog geen reparatieverzoek."""
VOORBEELDEN = """Kan ik met pin betalen? A
Ik heb hulp nodig. A
Mijn droger draait niet meer, kan er iemand komen? B
De koelkast koelt niet, graag een monteur. B
Kan mijn afspraak naar maandag? C
Hoe laat komt de monteur morgen? C
Na de reparatie lekt hij weer. D
De monteur is geweest maar de storing is terug. D
Ik wil een losse deurveer kopen. E
Wanneer komt mijn bestelde filter? E
Ik heb de nota dubbel betaald. F
Er staat een fout op mijn factuur. F"""


def instructie(key):
    tekst = router.PROMPT.strip()
    kop, *regels = tekst.splitlines()
    mapping = dict(zip("BCDEFA", "ABCDEF")) if key == "letters" else {c:c for c in "ABCDEF"}
    if key == "letters":
        regels = [dict(zip("ABCDEF", "BCDEFA"))[r[0]] + r[1:] for r in regels]
    if key == "volgorde":
        regels.reverse()
    prompt = {"kort": KORT, "regels": REGELS, "voorbeelden": tekst+"\nVoorbeelden\n"+VOORBEELDEN}.get(key, "\n".join([kop]+regels))
    return prompt, mapping


def bewaar(pad, data):
    tmp = pad.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(pad)


def voorspel(mail, prompt, mapping):
    vraag = router.verzoek("reparatiemail-basis", mail)
    vraag["messages"][0]["content"] = prompt
    vraag["options"]["num_predict"] = 32
    start = time.monotonic()
    with urlopen(Request(router.URL, json.dumps(vraag).encode(), {"Content-Type":"application/json"}),timeout=120) as r:
        antwoord = json.load(r)
    tekst = antwoord["message"]["content"]
    code = mapping.get(tekst.strip(), "")
    logs = antwoord.get("logprobs", [])
    token = next((t for t in logs if t["token"].strip()), None)
    if code and (not token or token["token"].strip()!=tekst.strip()):
        raise ValueError("Geen kans voor de gekozen letter")
    return dict(code=code, score=exp(token["logprob"]) if code else 0,
                ms=round(1000*(time.monotonic()-start),2), tekst=tekst)


def beoordeel(mails, antwoorden):
    voorstellen = [{k:r[k] for k in ("code","score","ms")} for r in antwoorden]
    def meet(p):
        return router.tel(mails, voorstellen, p, handmatig=True)
    def sleutel(p):
        d = meet(p)
        a = d["aantallen"]
        return d["foutpunten"], a.get("verkeerde_specialist",0)+a.get("verkeerde_klantenservice",0), p
    grens = min(range(101), key=sleutel)
    return dict(drempel=grens, zonder_drempel=meet(0), met_drempel=meet(grens))


def hoofd():
    W.mkdir(exist_ok=True, parents=True)
    slot = (W/"slot").open("a")
    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pad = W/"voortgang.json"
    status = json.loads(pad.read_text()) if pad.exists() else {}
    mails = router.lees(DATA/"validatie-1000.jsonl")
    assert len({m["id"] for m in mails})==len(mails)==1000
    for key in INSTRUCTIES:
        mapje = W/key
        mapje.mkdir(exist_ok=True)
        if status.get(key,{}).get("status")=="Klaar":
            continue
        prompt,mapping = instructie(key)
        status[key]={"status":"Bezig"}
        bewaar(pad,status)
        log = mapje/"antwoorden.jsonl"
        antwoorden = router.lees(log) if log.exists() else []
        assert [x["id"] for x in antwoorden]==[m["id"] for m in mails[:len(antwoorden)]]
        with log.open("a", buffering=1) as uit:
            for mail in mails[len(antwoorden):]:
                resultaat = dict(id=mail["id"], **voorspel(mail,prompt,mapping))
                uit.write(json.dumps(resultaat, ensure_ascii=False)+"\n")
                antwoorden.append(resultaat)
        d = beoordeel(mails, antwoorden)
        d.update(prompt=prompt,mapping=mapping,testduur_seconden=sum(r["ms"] for r in antwoorden)/1000)
        bewaar(mapje/"meting.json",d)
        met = d["met_drempel"]
        a = met["aantallen"]
        status[key]=dict(status="Klaar", drempel=str(d["drempel"])+"%", cijfer=nummer(handmatig_cijfer(met),2),
                         automatisch_goed=a.get("goed_specialist",0)+a.get("goed_klantenservice",0),
                         ongeldig=met["ongeldige_codes"], meetduur=tijd(d["testduur_seconden"]),
                         **{k:a.get(k,0) for k in ("goed_specialist","goed_klantenservice","terecht_handmatig","verkeerde_specialist","verkeerde_klantenservice","onnodig_handmatig")})
        bewaar(pad,status)
        print(key,status[key],flush=True)


if __name__ == "__main__":
    hoofd()
