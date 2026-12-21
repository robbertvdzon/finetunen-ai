"""Vergelijk drie lokale varianten op dezelfde reparatiemails."""

import argparse
import json
from itertools import batched
from pathlib import Path
import subprocess
import sys
import time

from maak_dataset import AFDELINGEN, DATA

ROOT = Path(__file__).parent
WORK = ROOT / "proef"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
VARIANTEN = ("basis", "voorbeelden", "adapter")
PROMPT = """Routeer een Nederlandstalige e-mail voor een reparatiedienst. Kies één afdeling op basis van de eerstvolgende gevraagde actie van de afzender.
- klantenservice: algemene vragen over tarieven, werkgebied of voorwaarden, of onduidelijke mails waarvoor iemand moet doorvragen.
- nieuwe_reparaties: vraag om een apparaat voor het eerst te onderzoeken of repareren.
- planning: bestaande afspraak bevestigen, wijzigen, afzeggen of praktische toegangsinfo doorgeven.
- nazorg: vragen of de dienst uitgevoerd werk opnieuw kan beoordelen of een eerdere reparatie kan opvolgen.
- onderdelen: een los onderdeel zoeken, bestellen, omruilen of navragen.
- facturatie: een concrete factuur, betaling, creditnota of terugbetaling.
Een defect kan context zijn voor een vraag over een afspraak of rekening. Bij twee verzoeken zonder duidelijke hoofdvraag kies je klantenservice.
Geef uitsluitend een JSON-object met één veld "afdeling" en precies één van de bovenstaande waarden."""
AANTAL_STAPPEN = 750
BATCHGROOTTE = 4


def lees(naam):
    return [json.loads(regel) for regel in (DATA / f"{naam}.jsonl").read_text().splitlines()]


def invoer(mail):
    return {"role": "user", "content": f"Onderwerp: {mail['onderwerp']}\n\n{mail['mail']}"}


def uitvoer(afdeling):
    return {"role": "assistant", "content": json.dumps({"afdeling": afdeling})}


def modelpad():
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "*.txt"]
    )


def train():
    training = WORK / "data"
    training.mkdir(parents=True, exist_ok=True)
    for bron, doel in (("train", "train"), ("validatie", "valid")):
        with (training / f"{doel}.jsonl").open("w", encoding="utf-8") as bestand:
            for record in lees(bron):
                gesprek = [
                    {"role": "system", "content": PROMPT},
                    invoer(record),
                    uitvoer(record["afdeling"]),
                ]
                bestand.write(json.dumps({"messages": gesprek}, ensure_ascii=False) + "\n")

    subprocess.run(
        [
            sys.executable, "-m", "mlx_lm", "lora",
            "--model", modelpad(),
            "--train", "--data", str(training), "--mask-prompt",
            "--seed", "42", "--num-layers", "4", "--batch-size", str(BATCHGROOTTE),
            "--max-seq-length", "1024", "--learning-rate", "0.0001",
            "--iters", str(AANTAL_STAPPEN), "--steps-per-eval", "250",
            "--save-every", str(AANTAL_STAPPEN), "--adapter-path", str(WORK / "adapter"),
        ],
        check=True,
    )


def voorbeelden():
    """Kies één net, eenduidig trainingsvoorbeeld per afdeling."""
    trainset = lees("train")
    return [
        next(
            row for row in trainset
            if row["afdeling"] == afdeling and row["kenmerken"] == ["netjes"]
        )
        for afdeling in AFDELINGEN
    ]


def uitkomst(antwoord):
    try:
        dienst = json.loads(antwoord)
    except json.JSONDecodeError:
        return None
    if isinstance(dienst, dict) and set(dienst) == {"afdeling"} and dienst["afdeling"] in AFDELINGEN:
        return dienst["afdeling"]
    return None


def evalueer(variant, split):
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    prefix = [{"role": "system", "content": PROMPT}]
    gekozen = voorbeelden() if variant == "voorbeelden" else []
    for voorbeeld in gekozen:
        prefix.extend((invoer(voorbeeld), uitvoer(voorbeeld["afdeling"])))

    adapter = WORK / "adapter" if variant == "adapter" else None
    if adapter and not (adapter / "adapters.safetensors").is_file():
        raise SystemExit("Train de adapter eerst met uv run --locked python proef.py train")
    model, tokenizer = load(modelpad(), adapter_path=str(adapter) if adapter else None)
    if split == "eindtest":
        sleutel = {record["id"]: record for record in lees("eindtest-antwoorden")}
        records = [record | sleutel[record["id"]] for record in lees(split)]
    else:
        records = lees(split)

    sampler = make_sampler(temp=0)
    resultaten = []
    start = time.monotonic()
    for groep in batched(records, 24):
        prompts = [
            tokenizer.apply_chat_template(
                [*prefix, invoer(record)], tokenize=True, return_dict=False, add_generation_prompt=True
            )
            for record in groep
        ]
        batch = batch_generate(model, tokenizer, prompts, max_tokens=48, sampler=sampler)
        resultaten.extend(
            {"id": record["id"], "voorspeld": uitkomst(antwoord), "uitvoer": antwoord}
            for record, antwoord in zip(groep, batch.texts, strict=True)
        )
        print(f"{variant} {split} {len(resultaten)}/{len(records)}", flush=True)

    per_afdeling = {}
    for afdeling in AFDELINGEN:
        paren = [
            (record, resultaat) for record, resultaat in zip(records, resultaten, strict=True)
            if record["afdeling"] == afdeling
        ]
        per_afdeling[afdeling] = {
            "totaal": len(paren),
            "juist": sum(resultaat["voorspeld"] == afdeling for _, resultaat in paren),
            "geldig": sum(resultaat["voorspeld"] is not None for _, resultaat in paren),
        }

    scores = {
        "variant": variant, "set": split, "model": MODEL, "revisie": REVISION,
        "evaluatieduur_seconden": round(time.monotonic() - start, 1),
        "promptvoorbeelden": [row["id"] for row in gekozen],
        "per_afdeling": per_afdeling, "resultaten": resultaten,
    }
    WORK.mkdir(exist_ok=True)
    doel = WORK / f"{split}-{variant}.json"
    doel.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{variant}: {sum(row['juist'] for row in per_afdeling.values())}/{len(records)} juist")
    print(f"Resultaten: {doel.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", *VARIANTEN))
    parser.add_argument("--set", choices=("validatie", "eindtest"), default="validatie")
    args = parser.parse_args()
    if args.actie == "train":
        train()
    else:
        evalueer(args.actie, args.set)


if __name__ == "__main__":
    main()
