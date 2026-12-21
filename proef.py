"""Train, vergelijk en meet lokale modellen op dezelfde reparatiemails."""

import argparse
import json
from itertools import batched
from pathlib import Path
from statistics import median, quantiles
import time
from types import SimpleNamespace

from maak_dataset import AFDELINGEN, DATA

ROOT = Path(__file__).parent
WORK = ROOT / "proef"
MODELLEN = {
    "smol135": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "smol360": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
MODELCATALOGUS = MODELLEN | {
    "qwen35": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "qwen35-2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "schaapje": ("robinsmits/Schaapje-2B-Chat-SFT-V1.0", "07c41629ee783fdad1128d2fb66073077da4525e"),
    "robbert": ("DTAI-KULeuven/robbert-2023-dutch-base", "1164b2df6d3ceb1735900c839da8de9bad1a99f9"),
    "robbert26": ("pdelobelle/robbert-2026", "a406b1a3eabf41401293e2a096167729bbd4d479"),
    "robbert26-retrieval": ("pdelobelle/robbert-2026-retrieval", "259757a55f113358ee945d0e90785a01108a708d"),
    "eurollm": ("utter-project/EuroLLM-1.7B-Instruct-2512", "e8faa77eb3c5e3a24e7de936cac9debd591e52f4"),
}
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
GROEPSGROOTTE = 24
MAX_ANTWOORDTOKENS = 48
AANTAL_LATENTIEMAILS = 36


def lees(naam):
    return [json.loads(regel) for regel in (DATA / f"{naam}.jsonl").read_text().splitlines()]


def invoer(mail):
    return {"role": "user", "content": f"Onderwerp: {mail['onderwerp']}\n\n{mail['mail']}"}


def uitvoer(afdeling):
    return {"role": "assistant", "content": json.dumps({"afdeling": afdeling})}


def modelpad(model, *, extra_bestanden=()):
    from huggingface_hub import snapshot_download

    naam, revisie = MODELCATALOGUS[model]
    return snapshot_download(
        naam, revision=revisie, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", *extra_bestanden]
    )


def train(model):
    import mlx.core as mx
    from mlx_lm.lora import CONFIG_DEFAULTS, run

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

    configuratie = CONFIG_DEFAULTS | {
        "model": modelpad(model), "train": True, "data": str(training),
        "mask_prompt": True, "seed": 42, "num_layers": 4,
        "batch_size": BATCHGROOTTE, "max_seq_length": 1024, "learning_rate": 0.0001,
        "iters": AANTAL_STAPPEN, "steps_per_eval": 250, "save_every": AANTAL_STAPPEN,
        "adapter_path": str(WORK / model / "adapter"),
    }
    mx.reset_peak_memory()
    start = time.perf_counter()
    run(SimpleNamespace(**configuratie))
    bewaar(model, "training", {
        "stappen": AANTAL_STAPPEN, "batchgrootte": BATCHGROOTTE,
        "trainbare_lagen": configuratie["num_layers"], "rang": configuratie["lora_parameters"]["rank"],
        "trainingsduur_seconden": round(time.perf_counter() - start, 2),
        "mlx_piek_bytes": mx.get_peak_memory(),
    })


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


def adapterpad(model, variant):
    if variant != "adapter":
        return None
    pad = WORK / model / "adapter"
    if not (pad / "adapters.safetensors").is_file():
        raise SystemExit(f"Train eerst met: uv run --locked python proef.py train --model {model}")
    return str(pad)


def tokenize(tokenizer, prefix, record):
    return tokenizer.apply_chat_template(
        [*prefix, invoer(record)], tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False
    )


def bewaar(model, naam, scores):
    modelnaam, revisie = MODELCATALOGUS[model]
    doel = WORK / model / f"{naam}.json"
    doel.parent.mkdir(parents=True, exist_ok=True)
    inhoud = {"model": modelnaam, "revisie": revisie, **scores}
    doel.write_text(json.dumps(inhoud, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Resultaten: {doel.relative_to(ROOT)}")


def evalueer(model, variant, split, extra_instructie=""):
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    prefix = [{"role": "system", "content": PROMPT + extra_instructie}]
    gekozen = voorbeelden() if variant == "voorbeelden" else []
    for voorbeeld in gekozen:
        prefix.extend((invoer(voorbeeld), uitvoer(voorbeeld["afdeling"])))

    pad = modelpad(model)
    adapter = adapterpad(model, variant)
    mx.reset_peak_memory()
    netwerk, tokenizer = load(pad, adapter_path=adapter)
    if split == "eindtest":
        sleutel = {record["id"]: record for record in lees("eindtest-antwoorden")}
        records = [record | sleutel[record["id"]] for record in lees(split)]
    else:
        records = lees(split)

    sampler = make_sampler(temp=0)
    resultaten = []
    start = time.monotonic()
    for groep in batched(records, GROEPSGROOTTE):
        prompts = [tokenize(tokenizer, prefix, record) for record in groep]
        batch = batch_generate(netwerk, tokenizer, prompts, max_tokens=MAX_ANTWOORDTOKENS, sampler=sampler)
        resultaten.extend(
            {"id": record["id"], "voorspeld": uitkomst(antwoord), "uitvoer": antwoord}
            for record, antwoord in zip(groep, batch.texts, strict=True)
        )
        print(f"{variant} {split} {len(resultaten)}/{len(records)}", flush=True)

    duur = time.monotonic() - start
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

    achtervoegsel = "-uitgebreid" if extra_instructie else ""
    bewaar(model, f"{split}-{variant}{achtervoegsel}", {
        "variant": variant, "set": split, "extra_instructie": extra_instructie,
        "evaluatieduur_seconden": round(duur, 2),
        "mails_per_seconde": round(len(records) / duur, 3),
        "groepsgrootte": GROEPSGROOTTE, "max_antwoordtokens": MAX_ANTWOORDTOKENS,
        "mlx_piek_bytes": mx.get_peak_memory(),
        "promptvoorbeelden": [row["id"] for row in gekozen],
        "per_afdeling": per_afdeling, "resultaten": resultaten,
    })
    print(f"{model} {variant}: {sum(row['juist'] for row in per_afdeling.values())}/{len(records)} juist")


def meet_latentie(model):
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    pad = modelpad(model)
    adapter = adapterpad(model, "adapter")
    mx.reset_peak_memory()
    netwerk, tokenizer = load(pad, adapter_path=adapter)
    sampler = make_sampler(temp=0)
    prefix = [{"role": "system", "content": PROMPT}]
    opwarming, *records = lees("eindtest")[: AANTAL_LATENTIEMAILS + 1]
    generate(netwerk, tokenizer, prompt=tokenize(tokenizer, prefix, opwarming),
             max_tokens=MAX_ANTWOORDTOKENS, sampler=sampler)
    metingen = []
    for record in records:
        start = time.perf_counter()
        prompt = tokenize(tokenizer, prefix, record)
        generate(netwerk, tokenizer, prompt=prompt, max_tokens=MAX_ANTWOORDTOKENS, sampler=sampler)
        metingen.append({"id": record["id"], "milliseconden": round((time.perf_counter() - start) * 1000, 2)})

    tijden = [meting["milliseconden"] for meting in metingen]
    bewaar(model, "latentie-adapter", {
        "variant": "adapter", "set": "eindtest", "opwarming": opwarming["id"],
        "max_antwoordtokens": MAX_ANTWOORDTOKENS,
        "p50_ms": round(median(tijden), 2), "p90_ms": round(quantiles(tijden, n=10, method="inclusive")[8], 2),
        "mlx_piek_bytes": mx.get_peak_memory(), "metingen": metingen,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", "latentie", *VARIANTEN))
    parser.add_argument("--model", choices=MODELLEN, default="qwen")
    parser.add_argument("--set", choices=("validatie", "eindtest", "hertoets"), default="validatie")
    args = parser.parse_args()
    if args.actie == "train":
        train(args.model)
    elif args.actie == "latentie":
        meet_latentie(args.model)
    else:
        evalueer(args.model, args.actie, args.set)


if __name__ == "__main__":
    main()
