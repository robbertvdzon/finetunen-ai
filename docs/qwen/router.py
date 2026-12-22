"""Maak LoRA-voorbeelden of meet de mailrouter via de lokale Ollama-API."""

import argparse
from collections import Counter
import json
from math import exp
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

AFDELINGEN = {
    "A": "klantenservice", "B": "nieuwe_reparaties", "C": "planning",
    "D": "nazorg", "E": "onderdelen", "F": "facturatie",
}
CODES = {afdeling: code for code, afdeling in AFDELINGEN.items()}
PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8").rstrip("\n")
URL = "http://127.0.0.1:11434/api/chat"
VOORBEELD = {
    "onderwerp": "Re: afspraak",
    "mail": "De monteur staat al geboekt voor vrijdag. Kunnen jullie die afspraak naar maandag verplaatsen?",
}


def lees(pad):
    return [json.loads(regel) for regel in Path(pad).read_text(encoding="utf-8").splitlines()]


def berichten(mail):
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"Onderwerp: {mail['onderwerp']}\n\n{mail['mail']}"},
    ]


def voorbereiden():
    data = Path("oefendata")
    data.mkdir(exist_ok=True)
    for bron, doel in (("train.jsonl", "train.jsonl"), ("validatie.jsonl", "valid.jsonl")):
        with (data / doel).open("w", encoding="utf-8") as bestand:
            for mail in lees(bron):
                antwoord = {"role": "assistant", "content": CODES[mail["afdeling"]]}
                regel = {"messages": [*berichten(mail), antwoord]}
                print(json.dumps(regel, ensure_ascii=False), file=bestand)


def verzoek(model, mail):
    return {
        "model": model, "messages": berichten(mail), "stream": False, "logprobs": True,
        "options": {"temperature": 0, "num_predict": 1, "num_ctx": 2048},
    }


def routeer(model, mail):
    aanvraag = Request(URL, json.dumps(verzoek(model, mail)).encode(),
                       {"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(aanvraag, timeout=120) as antwoord:
        resultaat = json.load(antwoord)
    duur_ms = (perf_counter() - start) * 1000
    code = resultaat["message"]["content"].strip()
    tokens = resultaat.get("logprobs", [])
    score = exp(tokens[0]["logprob"]) if tokens and code in AFDELINGEN else 0
    return {"code": code, "score": score, "ms": round(duur_ms, 2)}


def categorie(verwacht, gekozen, kenmerken, handmatig=False):
    if handmatig:
        if gekozen == "handmatig_uitzoeken":
            return "terecht_handmatig" if gekozen == verwacht else "onnodig_handmatig"
        if gekozen == "klantenservice":
            return "goed_klantenservice" if gekozen == verwacht else "verkeerde_klantenservice"
    if gekozen != "klantenservice":
        return "goed_specialist" if gekozen == verwacht else "verkeerde_specialist"
    if gekozen != verwacht:
        return "onnodig_klantenservice"
    return "terecht_twijfel" if "twijfel" in kenmerken else "goed_klantenservice"


def tel(records, voorstellen, drempel=0, *, handmatig=False):
    telling = Counter()
    resultaten = []
    terugval = "handmatig_uitzoeken" if handmatig else "klantenservice"
    for mail, voorstel in zip(records, voorstellen, strict=True):
        afdeling = AFDELINGEN.get(voorstel["code"], terugval)
        if voorstel["score"] < drempel / 100:
            afdeling = terugval
        groep = categorie(mail["afdeling"], afdeling, mail.get("kenmerken", []), handmatig)
        telling[groep] += 1
        resultaten.append({"id": mail["id"], "verwacht": mail["afdeling"],
                           "afdeling": afdeling, **voorstel})
    verkeerde_afdeling = telling["verkeerde_specialist"] + telling["verkeerde_klantenservice"]
    onnodige_terugval = telling["onnodig_klantenservice"] + telling["onnodig_handmatig"]
    fout = verkeerde_afdeling + onnodige_terugval
    foutpunten = 5 * verkeerde_afdeling + onnodige_terugval
    return {
        "goed": len(records) - fout, "totaal": len(records), "aantallen": dict(telling),
        "ongeldige_codes": sum(r["code"] not in AFDELINGEN for r in resultaten),
        "mediaan_ms": round(median(r["ms"] for r in resultaten), 1),
        "foutpunten": foutpunten,
        "foutpunten_per_100": round(100 * foutpunten / len(records), 1),
        "resultaten": resultaten,
    }


def meet(model):
    validatie = lees("validatie.jsonl")
    eindtest = lees("eindtest.jsonl")
    routeer(model, VOORBEELD)  # Laad het model vóór de tijdmeting.
    validatievoorstellen = [routeer(model, mail) for mail in validatie]
    drempel = min(range(101), key=lambda p: tel(validatie, validatievoorstellen, p)["foutpunten"])
    testvoorstellen = [routeer(model, mail) for mail in eindtest]
    return {"model": model, "drempel": drempel,
            "zonder_drempel": tel(eindtest, testvoorstellen),
            "met_drempel": tel(eindtest, testvoorstellen, drempel)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("voorbereiden", "verzoek", "meten"))
    parser.add_argument("model", nargs="?", default="reparatiemail-basis")
    args = parser.parse_args()
    if args.actie == "voorbereiden":
        voorbereiden()
    elif args.actie == "verzoek":
        print(json.dumps(verzoek(args.model, VOORBEELD), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(meet(args.model), ensure_ascii=False, indent=2))
