"""Controleer en exporteer de gepaarde model- en taalvergelijking."""

from collections import Counter
import hashlib
import json

from proef import MODELCATALOGUS, ROOT, WORK, lees
from taalproef import CONDITIES, MODELLEN, PAAR_PAD, lees_paren

NAMEN = {"qwen35": "Qwen3.5 0,8B", "qwen": "Qwen2.5 0,5B", "smol360": "SmolLM2 360M"}


def controleer(score, labels):
    voorspellingen = score["resultaten"]
    uitkomsten = {r["id"]: r["voorspeld"] for r in voorspellingen}
    if len(voorspellingen) != len(labels) or uitkomsten.keys() != labels.keys():
        raise ValueError("De voorspellingen bevatten niet precies de volledige set.")
    if any(r["verwacht"] != labels[r["id"]] for r in voorspellingen):
        raise ValueError("De opgeslagen verwachte afdeling verschilt van de dataset.")
    correct = {id_: uitkomsten[id_] == label for id_, label in labels.items()}
    if score["juist"] != sum(correct.values()) or score["totaal"] != len(correct):
        raise ValueError("De opgeslagen score komt niet overeen met de voorspellingen.")
    return correct


def vergelijk(eerste, tweede):
    verschillen = Counter((eerste[id_], tweede[id_]) for id_ in eerste)
    return {
        "beide_juist": verschillen[True, True], "alleen_eerste": verschillen[True, False],
        "alleen_tweede": verschillen[False, True], "beide_onjuist": verschillen[False, False],
    }


def verzamel():
    labels = {paar["id"]: paar["afdeling"] for paar in lees_paren()}
    validatielabels = {mail["id"]: mail["afdeling"] for mail in lees("validatie")}
    controlegetal = hashlib.sha256(PAAR_PAD.read_bytes()).hexdigest()
    uitkomst = {}
    for model in MODELLEN:
        uitkomst[model] = {}
        for variant in ("basis", "adapter"):
            pad = WORK / model / f"taalproef-{variant}.json"
            resultaat = json.loads(pad.read_text(encoding="utf-8"))
            if (resultaat["model"], resultaat["revisie"]) != MODELCATALOGUS[model]:
                raise ValueError(f"Model of revisie wijkt af in {pad.relative_to(ROOT)}.")
            if resultaat["taalproef_sha256"] != controlegetal or resultaat["variant"] != variant:
                raise ValueError(f"De variant of taalset wijkt af in {pad.relative_to(ROOT)}.")
            controleer(resultaat["validatie"], validatielabels)
            correct = {c: controleer(resultaat["taalproef"][c], labels) for c in CONDITIES}
            resultaat["gepaarde_verschillen"] = {
                "alleen_mailtaal": vergelijk(correct["nl-mail_nl-prompt"], correct["en-mail_nl-prompt"]),
                "alleen_prompttaal": vergelijk(correct["en-mail_nl-prompt"], correct["en-mail_en-prompt"]),
                "mail_en_prompt": vergelijk(correct["nl-mail_nl-prompt"], correct["en-mail_en-prompt"]),
            }
            uitkomst[model][variant] = resultaat
    trainingen = {}
    for model in MODELLEN:
        training = json.loads((WORK / model / "keuze-training.json").read_text(encoding="utf-8"))
        velden = ["stappen", "batchgrootte", "trainingsmails"]
        if model == "qwen35":
            velden.extend(("trainingsduur_seconden", "mlx_piek_bytes"))
        trainingen[model] = {veld: training[veld] for veld in velden}
    return {
        "scenario_aantal": len(labels), "taalproef_sha256": controlegetal,
        "trainingen": trainingen, "modellen": uitkomst,
    }


def maak_tabellen(rapport):
    print("| Model | Variant | NL-validatie | NL-mail en NL-prompt | EN-mail en NL-prompt | EN-mail en EN-prompt |")
    print("|---|---|---:|---:|---:|---:|")
    for model, records in rapport["modellen"].items():
        for variant, record in records.items():
            validatie = record["validatie"]
            waarden = [f"{validatie['juist']}/{validatie['totaal']}"]
            waarden.extend(f"{record['taalproef'][c]['juist']}/{record['taalproef'][c]['totaal']}" for c in CONDITIES)
            print("| " + " | ".join((NAMEN[model], variant, *waarden)) + " |")
    print("\n| Model met LoRA | Mediane tijd NL | Mediane tijd EN | Actief MLX-piekgeheugen |")
    print("|---|---:|---:|---:|")
    for model, records in rapport["modellen"].items():
        record = records["adapter"]
        tijden = [f"{record['latentie'][taal]['p50_ms']:.0f} ms" for taal in ("nl", "en")]
        geheugen = f"{record['mlx_piek_enkele_mail_bytes'] / 1024**3:.2f} GiB".replace(".", ",")
        print("| " + " | ".join((NAMEN[model], *tijden, geheugen)) + " |")


def main():
    rapport = verzamel()
    map_ = ROOT / "onderzoek"
    map_.mkdir(exist_ok=True)
    (map_ / "taalproef.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    maak_tabellen(rapport)


if __name__ == "__main__":
    main()
