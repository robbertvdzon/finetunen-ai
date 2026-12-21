"""Vergelijk een lineaire uitkomstlaag op bevroren, bestaande LoRA-modellen."""

import argparse
from collections import Counter
import itertools
import time

import numpy as np

from grensmails import contrastmails
from proef import AFDELINGEN, MODELLEN, WORK, adapterpad, bewaar, lees, modelpad, tokenize
from routeverbetering import PREFIX

RIDGE = (0.25, 2.0, 16.0)


def trainingset():
    gebruikt = Counter()
    mails = []
    for mail in lees("train"):
        scenario = mail["scenario"]
        if gebruikt[scenario] < 16:
            mails.append(mail)
            gebruikt[scenario] += 1
    return mails + contrastmails()


def representaties(netwerk, tokenizer, records):
    import mlx.core as mx

    context = tokenizer.apply_chat_template(
        PREFIX, tokenize=True, return_dict=False, add_generation_prompt=False
    )
    groepen = []
    for groep in itertools.batched(records, 16):
        tokens = [tokenize(tokenizer, PREFIX, mail) for mail in groep]
        lengtes = [len(t) for t in tokens]
        breedte = max(lengtes)
        batch = mx.array([t + [0] * (breedte - len(t)) for t in tokens])
        verborgen = netwerk.model(batch).astype(mx.float32)
        posities = mx.arange(breedte)[None, :]
        masker = (posities >= len(context)) & (posities < mx.array(lengtes)[:, None])
        gemiddelde = (verborgen * masker[..., None]).sum(axis=1) / masker.sum(axis=1)[:, None]
        laatste = verborgen[mx.arange(len(tokens)), mx.array(lengtes) - 1]
        kenmerken = mx.concatenate((gemiddelde, laatste), axis=-1)
        groepen.append(np.asarray(kenmerken))
    return np.concatenate(groepen)


def normaliseer(kenmerken, richting, schaal):
    return (kenmerken - richting) / schaal


def pas_aan(model, netwerk, tokenizer):
    records = trainingset()
    x = representaties(netwerk, tokenizer, records)
    labels = np.array([AFDELINGEN.index(mail["afdeling"]) for mail in records])
    richting, schaal = x.mean(axis=0), np.maximum(x.std(axis=0), 0.001)
    x = normaliseer(x, richting, schaal)
    y = np.eye(len(AFDELINGEN), dtype=np.float32)[labels]
    bias = y.mean(axis=0)
    # Het grootste stelsel heeft de breedte van de representaties, niet het aantal mails.
    gram = x.T @ x
    doel = x.T @ (y - bias)
    identiteit = np.eye(x.shape[1], dtype=np.float32)
    gewichten = np.stack([np.linalg.solve(gram + sterkte * identiteit, doel) for sterkte in RIDGE])
    pad = WORK / model / "routekop.npz"
    np.savez(pad, gewichten=gewichten, richting=richting, schaal=schaal, bias=bias)
    print(f"Uitkomstlaag: {len(records)} trainingsmails · {x.shape[1]} kenmerken")


def main():
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELLEN, required=True)
    parser.add_argument("--set", choices=("validatie", "hertoets"), default="validatie")
    parser.add_argument("--sterkte", type=float, choices=RIDGE)
    args = parser.parse_args()
    if args.set == "hertoets" and args.sterkte is None:
        parser.error("Kies eerst een sterkte op validatie.")
    model = args.model
    mx.reset_peak_memory()
    netwerk, tokenizer = load(modelpad(model), adapter_path=adapterpad(model, "adapter"))
    if args.set == "validatie":
        pas_aan(model, netwerk, tokenizer)
    records = lees(args.set)
    start = time.perf_counter()
    x = representaties(netwerk, tokenizer, records)
    with np.load(WORK / model / "routekop.npz") as kop:
        x = normaliseer(x, kop["richting"], kop["schaal"])
        duur = time.perf_counter() - start
        opties = (args.sterkte,) if args.sterkte is not None else RIDGE
        for sterkte in opties:
            scores = x @ kop["gewichten"][RIDGE.index(sterkte)] + kop["bias"]
            keuze = [AFDELINGEN[i] for i in np.argmax(scores, axis=-1)]
            juist = sum(p == record["afdeling"] for p, record in zip(keuze, records, strict=True))
            bewaar(model, f"{args.set}-routekop-{sterkte}", {
                "set": args.set, "variant": "routekop", "sterkte": sterkte,
                "juist": juist, "totaal": len(records), "mails_per_seconde": len(records) / duur,
                "resultaten": [
                    {"id": record["id"], "voorspeld": afdeling}
                    for record, afdeling in zip(records, keuze, strict=True)
                ],
            })
            print(f"{model} routekop {sterkte}: {juist}/{len(records)} juist")


if __name__ == "__main__":
    main()
