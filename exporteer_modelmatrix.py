"""Controleer en exporteer alle achttien uitslagen van de modelmatrix."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from modelmatrix import KOLOMMEN, MAP, MODELLEN, VARIANTEN, beslis, categoriseer, datasets, schrijf_json

NAMEN = {
    "robbert": "RobBERT-2023 Base", "robbert26": "RobBERT-2026",
    "qwen35": "Qwen3.5 0,8B", "qwen35-2b": "Qwen3.5 2B",
    "qwen35-4b": "Qwen3.5 4B", "qwen35-9b": "Qwen3.5 9B",
}
WERKWIJZEN = {"prompt": "Prompt", "classificatielaag": "Classificatielaag", "lora": "LoRA"}
ROOT = Path(__file__).parent


def lees_resultaten(eindtest):
    verwacht = {r["id"]: r for r in eindtest}
    einddata = ROOT / "data"
    mailhash = hashlib.sha256((einddata / "eindtest.jsonl").read_bytes()).hexdigest()
    antwoordhash = hashlib.sha256((einddata / "eindtest-antwoorden.jsonl").read_bytes()).hexdigest()
    resultaten = []
    for model in MODELLEN:
        for variant in VARIANTEN:
            pad = MAP / model / f"{variant}.json"
            resultaat = json.loads(pad.read_text(encoding="utf-8"))
            if (resultaat["model"], resultaat["variant"]) != (model, variant):
                raise ValueError(f"{pad}: verkeerde modelvariant.")
            if (resultaat["eindtest_sha256"], resultaat["antwoorden_sha256"]) != (mailhash, antwoordhash):
                raise ValueError(f"{pad}: verkeerde eindtest.")
            toets = resultaat["eindtest"]
            rijen = {r["id"]: r for r in toets["resultaten"]}
            if rijen.keys() != verwacht.keys() or len(toets["resultaten"]) != len(verwacht):
                raise ValueError(f"{pad}: ontbrekende of dubbele voorspellingen.")
            categorieen = Counter()
            for mail_id, rij in rijen.items():
                verwachte_mail = verwacht[mail_id]
                categorie = categoriseer(verwachte_mail, rij["afdeling"])
                afdeling = beslis(rij["voorstel"], rij["score"], resultaat["beleid"]["drempel_pct"])
                if rij["verwacht"] != verwachte_mail["afdeling"] or rij["categorie"] != categorie or rij["afdeling"] != afdeling:
                    raise ValueError(f"{pad}: onjuiste categorie voor {mail_id}.")
                categorieen[categorie] += 1
            if toets["aantallen"] != {k: categorieen[k] for k in KOLOMMEN}:
                raise ValueError(f"{pad}: telling komt niet overeen met de voorspellingen.")
            percentages = {k: round(100 * categorieen[k] / len(verwacht), 4) for k in KOLOMMEN}
            kosten = 100 * (categorieen["onnodig_klantenservice"] + 5 * categorieen["verkeerde_specialist"]) / len(verwacht)
            if toets["percentages"] != percentages or toets["kwaliteit_foutpunten_per_100"] != round(kosten, 4):
                raise ValueError(f"{pad}: percentages of foutkosten wijken af.")
            if resultaat["snelheid"]["mails"] != 36:
                raise ValueError(f"{pad}: verkeerde latentiesteekproef.")
            resultaten.append(resultaat)
    return resultaten


def getal(waarde):
    return f"{waarde:.1f}".replace(".", ",")


def exporteer():
    training, validatie, eindtest = datasets()
    resultaten = lees_resultaten(eindtest)
    ranglijst = sorted(resultaten, key=lambda r: r["eindtest"]["kwaliteit_foutpunten_per_100"])
    regels = [
        "# Zes modellen, achttien routeringsproeven",
        "",
        f"Alle rijen gebruiken dezelfde {len(eindtest)} eindtestmails. De 32 gewone klantvragen en 18 twijfelgevallen "
        "die bij klantenservice horen, zijn apart geteld. De overige 250 mails horen bij een specialistische afdeling.",
        "",
        "| Model | Proef | Mediaan per mail | Goed specialist | Terecht klantenservice | Terecht twijfel | Verkeerde specialist | Onnodig klantenservice | Foutpunten per 100 ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for resultaat in resultaten:
        snelheid = getal(resultaat["snelheid"]["mediaan_ms"])
        toets = resultaat["eindtest"]
        percentages = [f"{getal(toets['percentages'][k])}%" for k in KOLOMMEN]
        cellen = [NAMEN[resultaat["model"]], WERKWIJZEN[resultaat["variant"]], f"{snelheid} ms", *percentages,
                 getal(toets["kwaliteit_foutpunten_per_100"])]
        regels.append("| " + " | ".join(cellen) + " |")

    winnaar = ranglijst[0]
    aantallen = winnaar["eindtest"]["aantallen"]
    automatisch = aantallen["goed_specialist"] + aantallen["verkeerde_specialist"]
    doorverwijzingen = f"{aantallen['goed_specialist']} van de {automatisch} automatische doorverwijzingen"
    terugval = [r for r in winnaar["eindtest"]["resultaten"] if r["categorie"] == "onnodig_klantenservice"]
    goed_tegengehouden = sum(r["voorstel"] == r["verwacht"] for r in terugval)
    fout_tegengehouden = sum(r["voorstel"] not in (r["verwacht"], "klantenservice") for r in terugval)
    robbert = {r["variant"]: r["eindtest_zonder_drempel"]["aantallen"]
               for r in resultaten if r["model"] == "robbert"}
    correct = {variant: sum(aantallen[k] for k in KOLOMMEN[:3]) for variant, aantallen in robbert.items()}
    regels += [
        "",
        f"**Laagste foutkosten:** {NAMEN[winnaar['model']]} met {WERKWIJZEN[winnaar['variant']]}. "
        f"{doorverwijzingen} waren correct. "
        f"{aantallen['onnodig_klantenservice']} mails belandden onnodig bij klantenservice.",
        "",
        f"Bij {goed_tegengehouden} van die mails hield de drempel een juiste eerste keuze tegen. "
        f"Bij {fout_tegengehouden} hield de drempel een verkeerde eerste keuze tegen. "
        f"Bij de overige {len(terugval) - goed_tegengehouden - fout_tegengehouden} was klantenservice zelf de eerste keuze.",
        "",
        "## Wat finetuning toevoegde bij RobBERT-2023",
        "",
        f"Zonder routeringsdrempel scoorde de getrainde classificatielaag {correct['classificatielaag']}/300. "
        f"Na het verder trainen van de classificatielaag tegelijk met LoRA werd dat {correct['lora']}/300 "
        f"({getal(100 * correct['lora'] / len(eindtest))}%). "
        f"Verkeerde specialistische routes daalden daarbij van {robbert['classificatielaag']['verkeerde_specialist']} "
        f"naar {robbert['lora']['verkeerde_specialist']}. Dit is de vergelijking vóór de extra routeringsregel.",
        "",
        "## Hoe gemeten",
        "",
        "- Elke verkeerde doorverwijzing telt voor vijf foutpunten en elke onnodige mail bij klantenservice voor één. "
        "We delen de totale foutkosten door het aantal mails en vermenigvuldigen met 100. Lager is beter. "
        "Alles naar klantenservice sturen zou 83,3 foutpunten per 100 opleveren.",
        "- De promptvariant kiest uit een korte en een uitgebreide instructie. Qwen vergelijkt zes antwoordletters; "
        "RobBERT vult één maskertoken in en vergelijkt op validatie lettercodes met natuurlijke afdelingswoorden. "
        "Er staan geen trainingsvoorbeelden in de prompt.",
        f"- De getrainde varianten gebruiken dezelfde {len(training)} mails, {len(training) // 6} per afdeling. "
        "Per afdeling zijn dat 80 oorspronkelijke trainingsmails, 36 contrastmails en 12 handgeschreven grensgevallen. "
        "De lineaire classificatielaag leert op bevroren modelrepresentaties. "
        "Bij RobBERT start LoRA vanaf die classificatielaag en leert de laag samen met LoRA verder. "
        "Bij Qwen leert LoRA rechtstreeks de zes antwoordletters. Beide LoRA-proeven passen één encoder- of decoderblok aan, "
        "met rank 8 en twee trainingsrondes.",
        f"- De prompt, regularisatie, trainingsronde, temperatuur en routeringsdrempel zijn uitsluitend op {len(validatie)} "
        "validatiemails gekozen. Iedere configuratie krijgt een eigen drempel. Alles onder of op de drempel gaat naar "
        "klantenservice. De JSON bevat ook de resultaten zonder drempel.",
        "- De tijd is de mediaan van 36 vooraf gekozen eindtestmails, één mail per keer na zes opwarmmails. "
        "De meting omvat tokenisatie, modelberekening en routekeuze. Alle modellen draaiden na elkaar op een Apple M1 Max. "
        "RobBERT gebruikt PyTorch MPS in float32 en Qwen gebruikt MLX met 4-bit gewichten.",
    ]
    if any("snelheid_eerste_meting" in r for r in resultaten):
        regels.append("- De tijdmeting van Qwen 4B met prompt is herhaald met een begrensde MLX-cache nadat de "
                      "eerste meting onder geheugendruk draaide. De routeeruitslagen zijn van dezelfde modelversie en prompt.")
    regels += ["", "[Aantallen, P90, instellingen en voorspellingen per mail](modelmatrix.json)", ""]
    map_ = ROOT / "onderzoek"
    (map_ / "modelmatrix.md").write_text("\n".join(regels), encoding="utf-8")
    schrijf_json(map_ / "modelmatrix.json", {"training_ids": [r["id"] for r in training],
                                          "foutgewichten": {"verkeerde_specialist": 5, "onnodig_klantenservice": 1},
                                          "metingen": resultaten})


if __name__ == "__main__":
    exporteer()
