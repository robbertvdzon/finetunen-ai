"""Gebruik RobBERT als bevroren Nederlandse encoder met zes getrainde uitkomsten."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import batched
import json
import random
from statistics import median, quantiles
import time

import numpy as np

from proef import AFDELINGEN, DATA, MODELCATALOGUS, WORK, bewaar, lees, modelpad
from routekop import trainingset
from taalproef import lees_paren, mails

ROBERTA_BATCH = 32
RIDGE = (0.25, 2.0, 16.0, 64.0)
ENCODERS = ("robbert", "robbert26", "robbert26-retrieval")


def kenmerken(netwerk, tokenizer, apparaat, records):
    import torch

    groepen = []
    with torch.inference_mode():
        for i, groep in enumerate(batched(records, ROBERTA_BATCH), 1):
            batch = tokenizer(
                [f"{mail['onderwerp']}\n\n{mail['mail']}" for mail in groep],
                padding=True, truncation=True, max_length=256, return_tensors="pt",
            ).to(apparaat)
            verborgen = netwerk(**batch).last_hidden_state
            masker = batch.attention_mask.unsqueeze(-1)
            gemiddelde = (verborgen * masker).sum(dim=1) / masker.sum(dim=1).clamp(min=1)
            vector = torch.cat((gemiddelde, verborgen[:, 0]), dim=-1).to(torch.float32)
            groepen.append(vector.cpu().numpy())
            if i % 20 == 0:
                print(f"{min(i * ROBERTA_BATCH, len(records))}/{len(records)} representaties", flush=True)
    matrix = np.concatenate(groepen)
    if not np.isfinite(matrix).all():
        raise ValueError("De encoder gaf niet-eindige waarden terug.")
    return matrix


def bronhash(records):
    inhoud = json.dumps([(r["id"], r["onderwerp"], r["mail"]) for r in records], ensure_ascii=False)
    return hashlib.sha256(inhoud.encode("utf-8")).hexdigest()


def bewaar_kenmerken(cachemap, naam, records, laad_model):
    pad = cachemap / f"{naam}-{bronhash(records)[:16]}.npy"
    if pad.is_file():
        return np.load(pad)
    print(f"RobBERT encodeert {naam} ({len(records)} mails)", flush=True)
    matrix = kenmerken(*laad_model(), records)
    np.save(pad, matrix)
    return matrix


def labels(records):
    return np.array([AFDELINGEN.index(mail["afdeling"]) for mail in records])


def pas_uitkomstlaag_aan(matrix, records):
    richting = matrix.mean(axis=0)
    schaal = np.maximum(matrix.std(axis=0), 0.001)
    x = (matrix - richting) / schaal
    y = np.eye(len(AFDELINGEN), dtype=np.float32)[labels(records)]
    bias = y.mean(axis=0)
    return richting, schaal, bias, x.T @ x, x.T @ (y - bias)


def gewichten(kop, sterkte):
    _, _, _, gram, doel = kop
    identiteit = np.eye(gram.shape[0], dtype=gram.dtype)
    return np.linalg.solve(gram + sterkte * identiteit, doel)


def voorspel(kop, gewicht, matrix):
    richting, schaal, bias, *_ = kop
    scores = ((matrix - richting) / schaal) @ gewicht + bias
    return scores.argmax(axis=-1)


def evalueer(kop, gewicht, matrix, records):
    voorspellingen = voorspel(kop, gewicht, matrix)
    verwacht = labels(records)
    return {
        "juist": int((voorspellingen == verwacht).sum()),
        "totaal": len(records),
        "per_afdeling": {
            afdeling: {"juist": int(((voorspellingen == i) & (verwacht == i)).sum()),
                       "totaal": int((verwacht == i).sum())}
            for i, afdeling in enumerate(AFDELINGEN)
        },
        "resultaten": [
            {"id": mail["id"], "voorspeld": AFDELINGEN[i]}
            for mail, i in zip(records, voorspellingen, strict=True)
        ],
    }


def lees_verbeterde_mails(taal):
    with (DATA / "grensgevallen-v2.tsv").open(encoding="utf-8", newline="") as bestand:
        return [
            {"id": mail["id"], "afdeling": mail["afdeling"], "onderwerp": mail[f"onderwerp_{taal}"],
             "mail": mail[f"mail_{taal}"]}
            for mail in csv.DictReader(bestand, delimiter="\t")
        ]


def vervang_mails(basis, nieuwe):
    """Vervang even veel oorspronkelijke trainingsmails per afdeling."""
    aantal = Counter(mail["afdeling"] for mail in nieuwe)
    randomizer = random.Random(20270102)
    verwijderd = set()
    for afdeling, n in aantal.items():
        kandidaten = [r["id"] for r in basis if r["afdeling"] == afdeling and r["id"].startswith("train-")]
        verwijderd.update(randomizer.sample(kandidaten, n))
    behouden = [i for i, mail in enumerate(basis) if mail["id"] not in verwijderd]
    records = [basis[i] for i in behouden] + nieuwe
    if len(records) != len(basis) or Counter(r["afdeling"] for r in records) != Counter(r["afdeling"] for r in basis):
        raise ValueError("De vergelijking vereist dezelfde omvang en afdelingverdeling.")
    return behouden, records


def meet_inferentie(geladen, kop, gewicht, validatie):
    import torch

    netwerk, _, apparaat = geladen
    groepen = [[mail for mail in validatie if mail["afdeling"] == afdeling] for afdeling in AFDELINGEN]
    opwarming = [groep[0] for groep in groepen]
    meetmails = [groep[i] for i in range(1, 9) for groep in groepen]
    for mail in opwarming:
        voorspel(kop, gewicht, kenmerken(*geladen, [mail]))
    if apparaat.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    tijden = []
    geheugen = []
    for mail in meetmails:
        start = time.perf_counter()
        voorspel(kop, gewicht, kenmerken(*geladen, [mail]))
        tijden.append((time.perf_counter() - start) * 1000)
        if apparaat.type == "mps":
            geheugen.append(torch.mps.driver_allocated_memory())
    return {
        "apparaat": apparaat.type,
        "dtype": str(next(netwerk.parameters()).dtype),
        "encodergewicht_bytes": sum(p.numel() * p.element_size() for p in netwerk.parameters()),
        "mails": len(meetmails),
        "latentie_p50_ms": round(median(tijden), 2),
        "latentie_p90_ms": round(quantiles(tijden, n=10, method="inclusive")[8], 2),
        "mps_driver_max_gemeten_bytes": max(geheugen, default=None),
        "latenties": [{"id": mail["id"], "ms": round(ms, 2)} for mail, ms in zip(meetmails, tijden, strict=True)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ENCODERS, default="robbert")
    parser.add_argument("--verbeterd", action="store_true", help="Vergelijk de oude en de volume-gematchte nieuwe trainingsset")
    parser.add_argument("--meet", action="store_true", help="Meet ook de wachttijd en het geheugen voor één mail per keer")
    parser.add_argument("--apparaat", choices=("mps", "cpu"), help="Gebruik standaard MPS als dit beschikbaar is")
    args = parser.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer

    apparaat = torch.device(args.apparaat or ("mps" if torch.backends.mps.is_available() else "cpu"))
    revisie = MODELCATALOGUS[args.model][1]
    cachemap = WORK / args.model / f"kenmerken-{revisie[:8]}-{apparaat.type}-fp32"
    cachemap.mkdir(parents=True, exist_ok=True)
    geladen = None

    def laad_model():
        nonlocal geladen
        if geladen is None:
            neobert = args.model != "robbert"
            pad = modelpad(args.model, extra_bestanden=("model.py", "rotary.py") if neobert else ())
            tokenizer = AutoTokenizer.from_pretrained(pad, trust_remote_code=neobert)
            opties = {"trust_remote_code": True} if neobert else {"add_pooling_layer": False}
            netwerk = AutoModel.from_pretrained(pad, dtype=torch.float32, **opties).to(apparaat).eval()
            geladen = (netwerk, tokenizer, apparaat)
        return geladen

    training = trainingset()
    x = bewaar_kenmerken(cachemap, "train", training, laad_model)
    validatie = lees("validatie")
    val = bewaar_kenmerken(cachemap, "validatie", validatie, laad_model)
    paren = lees_paren()
    datasets = {"validatie": (validatie, val)}
    for taal in ("nl", "en"):
        records = mails(paren, taal)
        datasets[f"taalproef-{taal}"] = (records, bewaar_kenmerken(cachemap, f"taalproef-{taal}", records, laad_model))
    kop = pas_uitkomstlaag_aan(x, training)
    opties = {sterkte: gewichten(kop, sterkte) for sterkte in RIDGE}
    sterkte = max(RIDGE, key=lambda optie: evalueer(kop, opties[optie], val, validatie)["juist"])
    if args.verbeterd:
        with (DATA / "grensgevallen-v2-test.tsv").open(encoding="utf-8", newline="") as bestand:
            toets = list(csv.DictReader(bestand, delimiter="\t"))
        for taal in ("nl", "en"):
            records = mails(toets, taal)
            datasets[f"blindeproef-{taal}"] = (records, bewaar_kenmerken(cachemap, f"blindeproef-{taal}", records, laad_model))

    meting = meet_inferentie(laad_model(), kop, opties[sterkte], validatie) if args.meet else None

    varianten = {"basis": (kop, opties[sterkte], len(training))}
    if args.verbeterd:
        for taal in ("nl", "en"):
            nieuwe = lees_verbeterde_mails(taal)
            behouden, records = vervang_mails(training, nieuwe)
            aanvulling = bewaar_kenmerken(cachemap, f"grensgevallen-v2-{taal}", nieuwe, laad_model)
            nieuwe_kop = pas_uitkomstlaag_aan(np.concatenate((x[behouden], aanvulling)), records)
            varianten[f"verbeterd-{taal}"] = (nieuwe_kop, gewichten(nieuwe_kop, sterkte), len(records))

    uitkomsten = {}
    for variant, (kop, gewicht, aantal) in varianten.items():
        scores = {naam: evalueer(kop, gewicht, matrix, records)
                  for naam, (records, matrix) in datasets.items()}
        uitkomsten[variant] = {"trainingsmails": aantal, "scores": scores}
        for naam, score in scores.items():
            print(f"{args.model} {variant} {naam}: {score['juist']}/{score['totaal']}", flush=True)

    uitkomstnaam = "classificatie-verbeterd" if args.verbeterd else "classificatie-basis"
    bewaar(args.model, f"{uitkomstnaam}-meting" if args.meet else uitkomstnaam, {
        "methode": "bevroren RobBERT, mean- en CLS-pooling en een lineaire uitkomstlaag",
        "sterkte_gekozen_op_validatie": sterkte,
        "varianten": uitkomsten,
        **({"inferentie": meting} if meting else {}),
    })


if __name__ == "__main__":
    main()
