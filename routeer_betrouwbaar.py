"""Stuur twijfelgevallen naar klantenservice en meet de kosten van routeringsfouten."""

import argparse
import json

import numpy as np

from proef import AFDELINGEN, WORK, bewaar, invoer, lees, modelpad
from routeverbetering import PREFIX

KLANTENSERVICE = "klantenservice"
DOELPRECISIES = (95, 98, 100)
STANDAARDPRECISIE = 98


def kansen(logits, temperatuur):
    relatief = (logits - logits.max(axis=1, keepdims=True)) / temperatuur
    exp = np.exp(relatief)
    return exp / exp.sum(axis=1, keepdims=True)


def bepaal_temperatuur(logits, records):
    labels = [AFDELINGEN.index(mail["afdeling"]) for mail in records]
    return float(min(
        np.geomspace(0.125, 8.0, 141),
        key=lambda t: -np.log(kansen(logits, t)[np.arange(len(labels)), labels].clip(1e-30)).mean(),
    ))


def voorspellingen(logits, temperatuur):
    return [
        (AFDELINGEN[int(rij.argmax())], float(rij.max()))
        for rij in kansen(logits, temperatuur)
    ]


def afdeling_met_drempel(afdeling, score, drempel):
    return afdeling if score > drempel / 100 else KLANTENSERVICE


def telling(records, voorspeld, drempel, *, details=False):
    uitkomst = {
        "onterecht_klantenservice": 0, "goed_andere_afdeling": 0,
        "onterecht_andere_afdeling": 0, "terecht_klantenservice": 0,
    }
    resultaten = []
    for mail, (voorstel, score) in zip(records, voorspeld, strict=True):
        verwacht = mail["afdeling"]
        afdeling = afdeling_met_drempel(voorstel, score, drempel)
        if afdeling == KLANTENSERVICE:
            sleutel = "terecht_klantenservice" if afdeling == verwacht else "onterecht_klantenservice"
        else:
            sleutel = "goed_andere_afdeling" if afdeling == verwacht else "onterecht_andere_afdeling"
        uitkomst[sleutel] += 1
        if details:
            resultaten.append({
                "id": mail["id"], "verwacht": verwacht, "voorstel": voorstel, "afdeling": afdeling,
                "zekerheid_pct": round(score * 100, 4), "categorie": sleutel,
            })
    doorgestuurd = uitkomst["goed_andere_afdeling"] + uitkomst["onterecht_andere_afdeling"]
    uitkomst.update({
        "totaal": len(records), "automatisch_doorgestuurd": doorgestuurd,
        "precisie_pct": round(100 * uitkomst["goed_andere_afdeling"] / doorgestuurd, 2) if doorgestuurd else None,
    })
    if details:
        uitkomst["resultaten"] = resultaten
    return uitkomst


def beleid(records, voorspeld):
    opties = {drempel: telling(records, voorspeld, drempel) for drempel in range(101)}
    gekozen = {}
    for doel in DOELPRECISIES:
        geldig = [
            drempel for drempel, score in opties.items()
            if 100 * score["goed_andere_afdeling"] >= doel * score["automatisch_doorgestuurd"]
        ]
        drempel = max(geldig, key=lambda d: (
            opties[d]["goed_andere_afdeling"], -opties[d]["onterecht_andere_afdeling"], -d,
        ))
        gekozen[str(doel)] = {"drempel_pct": drempel, "validatie": opties[drempel]}
    return gekozen


def meet_logits(tekstmodel, tokenizer, codes, records):
    from modelverkenning import labelscores, prompt_tokens

    tokens = [prompt_tokens(tokenizer, [*PREFIX, invoer(mail)]) for mail in records]
    logits = np.asarray(labelscores(tekstmodel, tokens, codes), dtype=np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Het model gaf niet-eindige scores terug.")
    return logits


def laad_router(model, adapter):
    from mlx_lm import load

    from routeverbetering import code_tokens

    netwerk, tokenizer = load(modelpad(model), adapter_path=str(WORK / model / adapter))
    return netwerk.language_model, tokenizer, code_tokens(tokenizer)


def meet_router(model, adapter):
    from finetune_router import toetssets

    geladen = laad_router(model, adapter)
    validatie = lees("validatie")
    val_logits = meet_logits(*geladen, validatie)
    temperatuur = bepaal_temperatuur(val_logits, validatie)
    val_voorspellingen = voorspellingen(val_logits, temperatuur)
    gekozen = beleid(validatie, val_voorspellingen)
    print(f"{model} {adapter} drempels: {gekozen}", flush=True)
    toets = {}
    for naam, records in toetssets().items():
        voorstel = voorspellingen(meet_logits(*geladen, records), temperatuur)
        toets[naam] = {
            "zonder_drempel": telling(records, voorstel, 0),
            "beleid": {
                doel: telling(records, voorstel, keuze["drempel_pct"], details=int(doel) == STANDAARDPRECISIE)
                for doel, keuze in gekozen.items()
            },
        }
        standaard = toets[naam]["beleid"][str(STANDAARDPRECISIE)]
        print(f"{naam}: {standaard['onterecht_klantenservice']} onterecht naar klantenservice, "
              f"{standaard['goed_andere_afdeling']} goed naar andere afdeling, "
              f"{standaard['onterecht_andere_afdeling']} naar verkeerde afdeling", flush=True)
    bewaar(model, f"{adapter}-routering", {
        "adapter": adapter, "temperatuur": temperatuur, "standaardprecisie_pct": STANDAARDPRECISIE,
        "gekozen_op_validatie": gekozen, "validatie_zonder_drempel": telling(validatie, val_voorspellingen, 0),
        "toets": toets,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("meet", "routeer"))
    parser.add_argument("--model", default="qwen35-2b", choices=("qwen35-2b", "qwen35"))
    parser.add_argument("--adapter", default="demo-adapter", choices=("demo-adapter", "risico-adapter"))
    parser.add_argument("--onderwerp", default="")
    parser.add_argument("--mail")
    args = parser.parse_args()
    if args.actie == "meet":
        meet_router(args.model, args.adapter)
        return
    if args.mail is None:
        parser.error("--mail is vereist bij routeer")
    pad = WORK / args.model / f"{args.adapter}-routering.json"
    if not pad.is_file():
        parser.error("Draai eerst meet voor deze adapter.")
    resultaat = json.loads(pad.read_text(encoding="utf-8"))
    drempel = resultaat["gekozen_op_validatie"][str(STANDAARDPRECISIE)]["drempel_pct"]
    logits = meet_logits(*laad_router(args.model, args.adapter), [{"onderwerp": args.onderwerp, "mail": args.mail}])
    voorstel, score = voorspellingen(logits, resultaat["temperatuur"])[0]
    print(json.dumps({
        "afdeling": afdeling_met_drempel(voorstel, score, drempel),
        "voorstel": voorstel, "zekerheid_pct": round(score * 100, 2), "drempel_pct": drempel,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
