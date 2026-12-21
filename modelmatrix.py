"""Vergelijk zes lokale modellen in drie varianten op dezelfde eindtest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess
import sys
import time

import numpy as np

from grensmails import contrastmails
from proef import AFDELINGEN, DATA, WORK, lees
from robbertproef import lees_verbeterde_mails
from routeer_betrouwbaar import bepaal_temperatuur, voorspellingen
from routeverbetering import PROMPTS

QWEN = {
    "qwen35": ("0.8B", "da28692b5f139cb0ec58a356b437486b7dac7462"),
    "qwen35-2b": ("2B", "674aaa7240b91e8012fcad5d791b7dfe5ba90207"),
    "qwen35-4b": ("4B", "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"),
    "qwen35-9b": ("9B", "8b2b98c00a6b4d291155e4890773ca8f769aee53"),
}
MODELLEN = ("robbert", "robbert26", *QWEN)
VARIANTEN = ("prompt", "classificatielaag", "lora")
MAP = WORK / "modelmatrix"
KOLOMMEN = ("goed_specialist", "goed_klantenservice", "terecht_twijfel",
            "verkeerde_specialist", "onnodig_klantenservice")
SEED = 42
PER_AFDELING = 128
EPOCHS = 2
RANK = 8
BATCH = 8


def schrijf_json(pad, resultaat):
    tijdelijk = pad.with_suffix(".tmp")
    tijdelijk.write_text(json.dumps(resultaat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tijdelijk.replace(pad)


def datasets():
    generator = random.Random(SEED)
    origineel = lees("train")
    contrast = contrastmails()
    grens = lees_verbeterde_mails("nl")
    training = []
    for afdeling in AFDELINGEN:
        training.extend(generator.sample([r for r in origineel if r["afdeling"] == afdeling], 80))
        training.extend(generator.sample([r for r in contrast if r["afdeling"] == afdeling], 36))
        training.extend(r for r in grens if r["afdeling"] == afdeling)
    generator.shuffle(training)
    antwoorden = {r["id"]: r for r in lees("eindtest-antwoorden")}
    eindtest = [r | antwoorden[r["id"]] for r in lees("eindtest")]
    validatie = lees("validatie")
    sets = (training, validatie, eindtest)
    ids = [{r["id"] for r in rij} for rij in sets]
    if [len(rij) for rij in sets] != [768, 250, 300] or any(
        len(rij) != len(namen) for rij, namen in zip(sets, ids, strict=True)
    ) or ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("Train, validatie en eindtest moeten gescheiden en compleet zijn.")
    if Counter(r["afdeling"] for r in training) != dict.fromkeys(AFDELINGEN, PER_AFDELING):
        raise ValueError("De trainingsselectie moet per afdeling gebalanceerd zijn.")
    return sets


def labelindices(records):
    return np.array([AFDELINGEN.index(mail["afdeling"]) for mail in records])


def beslis(voorstel, kans, drempel):
    return voorstel if kans > drempel / 100 else "klantenservice"


def categoriseer(mail, afdeling):
    verwacht = mail["afdeling"]
    if afdeling != "klantenservice":
        return "goed_specialist" if afdeling == verwacht else "verkeerde_specialist"
    if verwacht != afdeling:
        return "onnodig_klantenservice"
    return "terecht_twijfel" if "twijfel" in mail["kenmerken"] else "goed_klantenservice"


def tel(records, voorstellen, drempel, details=False):
    aantallen = dict.fromkeys(KOLOMMEN, 0)
    resultaten = []
    for mail, (voorstel, kans) in zip(records, voorstellen, strict=True):
        afdeling = beslis(voorstel, kans, drempel)
        categorie = categoriseer(mail, afdeling)
        aantallen[categorie] += 1
        if details:
            resultaten.append({"id": mail["id"], "verwacht": mail["afdeling"], "voorstel": voorstel,
                               "score": kans, "afdeling": afdeling, "categorie": categorie})
    foutpunten = aantallen["onnodig_klantenservice"] + 5 * aantallen["verkeerde_specialist"]
    resultaat = {"aantallen": aantallen,
                 "percentages": {k: round(100 * n / len(records), 4) for k, n in aantallen.items()},
                 "kwaliteit_foutpunten_per_100": round(100 * foutpunten / len(records), 4)}
    if details:
        resultaat["resultaten"] = resultaten
    return resultaat


def kalibreer(logits, validatie):
    if logits.shape != (len(validatie), len(AFDELINGEN)) or not np.isfinite(logits).all():
        raise ValueError("Verwacht zes eindige scores per validatiemail.")
    temperatuur = bepaal_temperatuur(logits, validatie)
    voorstellen = voorspellingen(logits, temperatuur)
    keuzes = [(d, tel(validatie, voorstellen, d)) for d in range(101)]
    drempel, score = min(keuzes, key=lambda paren: (
        paren[1]["kwaliteit_foutpunten_per_100"],
        paren[1]["aantallen"]["verkeerde_specialist"],
        -paren[1]["aantallen"]["goed_specialist"],
        paren[0],
    ))
    return {"temperatuur": temperatuur, "drempel_pct": drempel, "validatie": score}


def kies_kalibratie(logits, validatie):
    return min(((naam, kalibreer(matrix, validatie)) for naam, matrix in logits.items()),
               key=lambda paar: paar[1]["validatie"]["kwaliteit_foutpunten_per_100"])


def selecteer_lineair(x, labels, val, validatie):
    centrum = x.mean(axis=0)
    schaal = np.maximum(x.std(axis=0), 0.001)
    x = (x - centrum) / schaal
    y = np.eye(len(AFDELINGEN), dtype=np.float32)[labels]
    bias = y.mean(axis=0)
    gram = x @ x.T
    doel = y - bias
    identiteit = np.eye(len(x), dtype=gram.dtype)
    gewichten = {str(r): x.T @ np.linalg.solve(gram + r * identiteit, doel)
                 for r in (16.0, 64.0, 256.0)}
    val = (val - centrum) / schaal
    keuze, beleid = kies_kalibratie({r: val @ w + bias for r, w in gewichten.items()}, validatie)
    return (centrum, schaal, gewichten[keuze], bias), keuze, beleid


def lineaire_scores(kenmerken, kop):
    centrum, schaal, gewichten, bias = kop
    return ((kenmerken - centrum) / schaal) @ gewichten + bias


def meet_snelheid(scorefunctie, eindtest, beleid):
    groepen = [[r for r in eindtest if r["afdeling"] == a] for a in AFDELINGEN]
    for groep in groepen:
        scorefunctie([groep[0]])
    tijden = []
    for i in range(1, 7):
        for groep in groepen:
            start = time.perf_counter()
            score = scorefunctie([groep[i]])
            voorstel, kans = voorspellingen(score, beleid["temperatuur"])[0]
            beslis(voorstel, kans, beleid["drempel_pct"])
            tijden.append((time.perf_counter() - start) * 1000)
    return {"mediaan_ms": round(median(tijden), 2),
            "p90_ms": round(quantiles(tijden, n=10, method="inclusive")[8], 2), "mails": len(tijden)}


def meet(model, variant):
    training, validatie, eindtest = datasets()
    map_ = MAP / model
    map_.mkdir(parents=True, exist_ok=True)
    if model in QWEN:
        from modelmatrix_qwen import bouw
    else:
        from modelmatrix_robbert import bouw
    start = time.perf_counter()
    scorefunctie, beleid, uitleg = bouw(model, variant, map_, training, validatie)
    voorbereidingsduur = time.perf_counter() - start
    logits = scorefunctie(eindtest)
    assert np.isfinite(logits).all()
    voorstellen = voorspellingen(logits, beleid["temperatuur"])
    resultaat = tel(eindtest, voorstellen, beleid["drempel_pct"], details=True)
    zonder = tel(eindtest, voorstellen, 0)
    snelheid = meet_snelheid(scorefunctie, eindtest, beleid)
    resultaat = {
        "model": model, "variant": variant, "instellingen": uitleg, "beleid": beleid,
        "voorbereiding_s": round(voorbereidingsduur, 2), "snelheid": snelheid,
        "eindtest": resultaat, "eindtest_zonder_drempel": zonder,
        "eindtest_sha256": hashlib.sha256((DATA / "eindtest.jsonl").read_bytes()).hexdigest(),
        "antwoorden_sha256": hashlib.sha256((DATA / "eindtest-antwoorden.jsonl").read_bytes()).hexdigest(),
    }
    schrijf_json(map_ / f"{variant}.json", resultaat)
    print(f"{model} {variant}: {snelheid['mediaan_ms']} ms; {resultaat['eindtest']['aantallen']}; "
          f"foutpunten/100 {resultaat['eindtest']['kwaliteit_foutpunten_per_100']}", flush=True)


def wachtrij():
    MAP.mkdir(parents=True, exist_ok=True)
    fouten = []
    for model in MODELLEN:
        for variant in VARIANTEN:
            map_ = MAP / model
            map_.mkdir(exist_ok=True)
            if (map_ / f"{variant}.json").exists():
                continue
            print(f"Start {model} {variant}", flush=True)
            opdracht = [sys.executable, "-u", str(Path(__file__).resolve()), "--model", model, "--variant", variant]
            with (map_ / f"{variant}.log").open("w", encoding="utf-8") as log:
                code = subprocess.run(opdracht, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
            print(f"Einde {model} {variant} ({code})", flush=True)
            if code:
                fouten.append((model, variant))
    if fouten:
        raise SystemExit(f"Te herstellen runs: {fouten}")


def hermeet_promptsnelheid(model):
    from modelmatrix_qwen import bouw

    training, validatie, eindtest = datasets()
    map_ = MAP / model
    pad = map_ / "prompt.json"
    resultaat = json.loads(pad.read_text(encoding="utf-8"))
    prompt = resultaat["instellingen"]["prompt"]
    scorefunctie, _, _ = bouw(model, "prompt", map_, training, validatie, vaste_prompt=prompt)
    if "snelheid_eerste_meting" not in resultaat:
        resultaat["snelheid_eerste_meting"] = resultaat["snelheid"]
    resultaat["snelheid"] = meet_snelheid(scorefunctie, eindtest, resultaat["beleid"])
    resultaat["snelheid"]["hermeting"] = "MLX-cache met 2 GiB limiet"
    schrijf_json(pad, resultaat)
    print(f"{model} prompt, hermeten mediaan: {resultaat['snelheid']['mediaan_ms']} ms", flush=True)


def routeer_robbert(model, onderwerp, mail):
    from modelmatrix_robbert import laad_router

    scores, beleid = laad_router(model, MAP / model)
    voorstel, kans = voorspellingen(scores([{"onderwerp": onderwerp, "mail": mail}]), beleid["temperatuur"])[0]
    drempel = beleid["drempel_pct"]
    print(json.dumps({
        "afdeling": beslis(voorstel, kans, drempel), "modelvoorstel": voorstel,
        "modelscore_pct": round(kans * 100, 2), "drempel_pct": drempel,
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELLEN)
    parser.add_argument("--variant", choices=VARIANTEN)
    parser.add_argument("--hermeet-promptsnelheid", action="store_true")
    parser.add_argument("--onderwerp", default="")
    parser.add_argument("--mail", help="Routeer één mail met de opgeslagen RobBERT-adapter.")
    args = parser.parse_args()
    if args.onderwerp and args.mail is None:
        parser.error("--onderwerp hoort bij --mail.")
    if args.mail is not None:
        if args.model not in ("robbert", "robbert26") or args.variant or args.hermeet_promptsnelheid:
            parser.error("Kies één RobBERT-model voor --mail.")
        if not args.mail.strip():
            parser.error("Geef een mailtekst op.")
        try:
            routeer_robbert(args.model, args.onderwerp, args.mail)
        except ValueError as fout:
            parser.error(str(fout))
    elif args.hermeet_promptsnelheid:
        if args.model not in QWEN or args.variant:
            parser.error("Kies één Qwen-model zonder --variant voor de hermeting.")
        hermeet_promptsnelheid(args.model)
    elif args.model and args.variant:
        meet(args.model, args.variant)
    elif not args.model and not args.variant:
        wachtrij()
    else:
        parser.error("Kies zowel --model als --variant, of start de hele wachtrij.")
