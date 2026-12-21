"""Gebruik RobBERT als bevroren Nederlandse encoder met zes getrainde uitkomsten."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import batched
import json
import random

import numpy as np

from proef import AFDELINGEN, DATA, WORK, bewaar, lees, modelpad
from routekop import trainingset
from taalproef import lees_paren, mails

ROBERTA_BATCH = 32
RIDGE = (0.25, 2.0, 16.0, 64.0)
MAP = WORK / "robbert"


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
                print(f"RobBERT: {min(i * ROBERTA_BATCH, len(records))}/{len(records)} representaties", flush=True)
    return np.concatenate(groepen)


def bronhash(records):
    inhoud = json.dumps([(r["id"], r["onderwerp"], r["mail"]) for r in records], ensure_ascii=False)
    return hashlib.sha256(inhoud.encode("utf-8")).hexdigest()


def bewaar_kenmerken(naam, records, laad_model):
    pad = MAP / f"{naam}-{bronhash(records)[:16]}.npy"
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


def evalueer(kop, gewicht, matrix, records):
    richting, schaal, bias, *_ = kop
    scores = ((matrix - richting) / schaal) @ gewicht + bias
    voorspellingen = scores.argmax(axis=-1)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbeterd", action="store_true", help="Vergelijk de oude en de volume-gematchte nieuwe trainingsset")
    args = parser.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer

    MAP.mkdir(parents=True, exist_ok=True)
    geladen = None

    def laad_model():
        nonlocal geladen
        if geladen is None:
            pad = modelpad("robbert")
            apparaat = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(pad)
            netwerk = AutoModel.from_pretrained(pad, add_pooling_layer=False).to(apparaat).eval()
            geladen = (netwerk, tokenizer, apparaat)
        return geladen

    training = trainingset()
    x = bewaar_kenmerken("train", training, laad_model)
    validatie = lees("validatie")
    val = bewaar_kenmerken("validatie", validatie, laad_model)
    paren = lees_paren()
    datasets = {"validatie": (validatie, val)}
    for taal in ("nl", "en"):
        records = mails(paren, taal)
        datasets[f"taalproef-{taal}"] = (records, bewaar_kenmerken(f"taalproef-{taal}", records, laad_model))
    kop = pas_uitkomstlaag_aan(x, training)
    opties = {sterkte: gewichten(kop, sterkte) for sterkte in RIDGE}
    sterkte = max(RIDGE, key=lambda optie: evalueer(kop, opties[optie], val, validatie)["juist"])
    if args.verbeterd:
        with (DATA / "grensgevallen-v2-test.tsv").open(encoding="utf-8", newline="") as bestand:
            toets = list(csv.DictReader(bestand, delimiter="\t"))
        for taal in ("nl", "en"):
            records = mails(toets, taal)
            datasets[f"blindeproef-{taal}"] = (records, bewaar_kenmerken(f"blindeproef-{taal}", records, laad_model))

    varianten = {"basis": (kop, opties[sterkte], len(training))}
    if args.verbeterd:
        for taal in ("nl", "en"):
            nieuwe = lees_verbeterde_mails(taal)
            behouden, records = vervang_mails(training, nieuwe)
            aanvulling = bewaar_kenmerken(f"grensgevallen-v2-{taal}", nieuwe, laad_model)
            nieuwe_kop = pas_uitkomstlaag_aan(np.concatenate((x[behouden], aanvulling)), records)
            varianten[f"verbeterd-{taal}"] = (nieuwe_kop, gewichten(nieuwe_kop, sterkte), len(records))

    uitkomsten = {}
    for variant, (kop, gewicht, aantal) in varianten.items():
        scores = {naam: evalueer(kop, gewicht, matrix, records)
                  for naam, (records, matrix) in datasets.items()}
        uitkomsten[variant] = {"trainingsmails": aantal, "scores": scores}
        for naam, score in scores.items():
            print(f"RobBERT {variant} {naam}: {score['juist']}/{score['totaal']}", flush=True)

    bewaar("robbert", "classificatie-verbeterd" if args.verbeterd else "classificatie-basis", {
        "methode": "bevroren RobBERT, mean- en CLS-pooling en een lineaire uitkomstlaag",
        "sterkte_gekozen_op_validatie": sterkte,
        "varianten": uitkomsten,
    })


if __name__ == "__main__":
    main()
