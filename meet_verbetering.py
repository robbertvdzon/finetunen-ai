"""Kies varianten op validatie en meet de bevroren keuzes op de hertoets."""

import argparse
from collections import Counter
import hashlib
import json
import subprocess
import sys

from grensmails import contrastmails
from proef import DATA, MODELLEN, ROOT, WORK, lees
from routekop import RIDGE
from voorbeeldzoeker import RAG_VARIANTEN

MAP = WORK / "verbetering"
KEUZES = MAP / "keuzes.json"
STAPPEN = (125, 250, 375, None)


def resultaat(model, naam):
    pad = WORK / model / f"{naam}.json"
    inhoud = json.loads(pad.read_text(encoding="utf-8"))
    modelnaam, revisie = MODELLEN[model]
    if (inhoud["model"], inhoud["revisie"]) != (modelnaam, revisie):
        raise ValueError(f"Verkeerd model in {pad.relative_to(ROOT)}")
    return inhoud


def score(model, naam, setnaam="validatie"):
    meting = resultaat(model, naam)
    labels = {mail["id"]: mail["afdeling"] for mail in lees(setnaam)}
    voorspellingen = meting["resultaten"]
    if len(voorspellingen) != len(labels) or {r["id"] for r in voorspellingen} != labels.keys():
        raise ValueError(f"Onvolledige {setnaam} in {model}/{naam}")
    return sum(r["voorspeld"] == labels[r["id"]] for r in voorspellingen)


def aanroep(script, actie, model, setnaam, *opties):
    cmd = [sys.executable, "-u", script, *actie, "--model", model, "--set", setnaam, *opties]
    subprocess.run(cmd, check=True, cwd=ROOT)


def variante_args(stap, prompt, rag=None):
    opties = ["--prompt", prompt]
    if stap is not None:
        opties.extend(("--stap", str(stap)))
    if rag:
        opties.extend(("--rag", rag))
    return opties


def naam_keuze(setnaam, variant, stap=None, prompt="kort", rag=None):
    naam = f"{setnaam}-keuze-{variant}"
    if stap is not None:
        naam += f"-{stap}"
    if prompt != "kort":
        naam += f"-{prompt}"
    if rag:
        naam += f"-rag-{rag}"
    return naam


def keuze_model(model):
    stappen = resultaat(model, "keuze-training")["stappen"]
    kandidaten = [(stap, "kort") for stap in STAPPEN if stap is None or stap < stappen]
    kandidaten.append((None, "uitgebreid"))
    stap, prompt = max(
        kandidaten, key=lambda settings: score(model, naam_keuze("validatie", "adapter", *settings))
    )
    kop = max(RIDGE, key=lambda sterkte: score(model, f"validatie-routekop-{sterkte}"))
    return {"stap": stap, "prompt": prompt, "routekop": kop}


def kies(model_ids):
    """Gebruik uitsluitend de 250 validatiemails om keuzes te maken."""
    rag = max(
        RAG_VARIANTEN,
        key=lambda r: sum(score("smol135", naam_keuze("validatie", v, rag=r)) for v in ("basis", "adapter")),
    )
    keuzes = {model: keuze_model(model) for model in model_ids}
    inhoud = {
        "hertoets_sha256": hashlib.sha256((DATA / "hertoets.jsonl").read_bytes()).hexdigest(),
        "retrieval": rag,
        "retrieval_selectie": "Som van juist bij basis en adapter in de 135M-validatiepilot",
        "selectie": "Meeste juiste routes op validatie, vaste kandidaatvolgorde bij gelijke scores",
        "modellen": keuzes,
    }
    MAP.mkdir(parents=True, exist_ok=True)
    if KEUZES.exists():
        eerder = json.loads(KEUZES.read_text(encoding="utf-8"))
        eerdere_modellen = eerder.pop("modellen")
        if eerder != {k: v for k, v in inhoud.items() if k != "modellen"}:
            raise ValueError("De vastgelegde hertoets of zoekmethode wijkt af.")
        for model in eerdere_modellen.keys() & keuzes.keys():
            if eerdere_modellen[model] != keuzes[model]:
                raise ValueError(f"De vastgelegde keuze is gewijzigd voor {model}.")
        inhoud["modellen"] = eerdere_modellen | keuzes
    KEUZES.write_text(json.dumps(inhoud, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(inhoud, ensure_ascii=False, indent=2))


def toets(model, keuzes):
    keuze = keuzes["modellen"][model]
    stap, prompt, rag = keuze["stap"], keuze["prompt"], keuzes["retrieval"]
    setnaam = "hertoets"
    aanroep("proef.py", ("adapter",), model, setnaam)
    aanroep("routeverbetering.py", ("oude-prompt",), model, setnaam)
    aanroep("routekop.py", (), model, setnaam, "--sterkte", str(keuze["routekop"]))
    for variant, ckpt in (("basis", None), ("adapter", stap)):
        for zoekmodus in (None, rag):
            opties = variante_args(ckpt, prompt, zoekmodus)
            aanroep("routeverbetering.py", (variant,), model, setnaam, *opties)


def dossiermetingen(keuzes):
    proeven = ("dossier-basis", "dossier-basis-rag", "dossier-lora", "dossier-lora-rag")
    modellen = {}
    for model in keuzes["modellen"]:
        metingen = {naam: resultaat(model, naam) for naam in proeven}
        ids = {rij["id"] for rij in metingen["dossier-basis"]["resultaten"]}
        for meting in metingen.values():
            rijen = meting["resultaten"]
            if len(rijen) != meting["totaal"] or {rij["id"] for rij in rijen} != ids:
                raise ValueError(f"Ongelijke dossiers in {model}")
            if meting["ophalen"] and any(rij["opgehaald"] != rij["id"] for rij in rijen):
                raise ValueError(f"Verkeerd dossier opgehaald voor {model}")
        modellen[model] = metingen
        print(model, {naam: meting["juist"] for naam, meting in metingen.items()})
    return modellen



def retrievalmeting(modellen):
    labels = {mail["id"]: mail["afdeling"] for mail in lees("hertoets")}
    trainingslabels = {mail["id"]: mail["afdeling"] for mail in lees("train") + contrastmails()}
    opgevraagd = None
    for model in modellen.values():
        for variant in ("rag", "lora_met_rag"):
            ids = {rij["id"]: rij["opgehaalde_ids"] for rij in model[variant]["resultaten"]}
            if opgevraagd is not None and ids != opgevraagd:
                raise ValueError("De RAG-varianten kregen niet dezelfde voorbeelden.")
            opgevraagd = ids
    teller = Counter()
    for mail_id, voorbeelden in opgevraagd.items():
        gekozen_labels = [trainingslabels[voorbeeld] for voorbeeld in reversed(voorbeelden)]
        teller["beste"] += gekozen_labels[0] == labels[mail_id]
        teller["meerderheid"] += Counter(gekozen_labels).most_common(1)[0][0] == labels[mail_id]
        teller["dekking"] += labels[mail_id] in gekozen_labels
    print("Ophalen zonder model", dict(teller))
    return dict(teller)


def rapport(keuzes):
    setnaam = "hertoets"
    rag = keuzes["retrieval"]
    modellen = {}
    for model, keuze in keuzes["modellen"].items():
        stap, prompt, kop = keuze["stap"], keuze["prompt"], keuze["routekop"]
        varianten = {
            "oude_adapter": "hertoets-adapter",
            "oude_adapter_uitgebreid": "hertoets-adapter-uitgebreid",
            "routekop": f"hertoets-routekop-{kop}",
            "basis": naam_keuze(setnaam, "basis", prompt=prompt),
            "rag": naam_keuze(setnaam, "basis", prompt=prompt, rag=rag),
            "lora": naam_keuze(setnaam, "adapter", stap, prompt),
            "lora_met_rag": naam_keuze(setnaam, "adapter", stap, prompt, rag),
        }
        modellen[model] = {
            naam: {**resultaat(model, bestand), "juist": score(model, bestand, setnaam)}
            for naam, bestand in varianten.items()
        }
        print(model, {naam: meting["juist"] for naam, meting in modellen[model].items()})
    return {
        "keuzes": keuzes, "aantal_mails": len(lees(setnaam)), "modellen": modellen,
        "dossierproef": dossiermetingen(keuzes), "retrievalmeting": retrievalmeting(modellen),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("kies", "toets", "rapport"))
    parser.add_argument("--model", choices=MODELLEN, action="append")
    args = parser.parse_args()
    if args.actie == "kies":
        kies(args.model or MODELLEN)
        return
    keuzes = json.loads(KEUZES.read_text(encoding="utf-8"))
    digest = hashlib.sha256((DATA / "hertoets.jsonl").read_bytes()).hexdigest()
    if keuzes["hertoets_sha256"] != digest:
        raise ValueError("De hertoets is gewijzigd sinds de keuzes werden vastgelegd.")
    if args.actie == "toets":
        for model in args.model or MODELLEN:
            toets(model, keuzes)
            stap = keuzes["modellen"][model]["stap"]
            opties = ["--stap", str(stap)] if stap is not None else []
            subprocess.run(
                [sys.executable, "-u", "dossierproef.py", "--model", model, *opties],
                check=True, cwd=ROOT,
            )
    else:
        if keuzes["modellen"].keys() != MODELLEN.keys():
            raise ValueError("Leg eerst de keuze vast voor alle drie de modellen.")
        verslag = rapport(keuzes)
        (MAP / "hertoets-resultaten.json").write_text(
            json.dumps(verslag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
