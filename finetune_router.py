"""Meet hoeveel LoRA toevoegt aan dezelfde lokale router met zes antwoordtokens."""

import argparse
import csv
from itertools import batched
import json
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from grensmails import contrastmails
from modelverkenning import meet, prompt_tokens
from proef import AFDELINGEN, DATA, WORK, bewaar, invoer, lees, modelpad
from robbertproef import lees_verbeterde_mails
from routeverbetering import PREFIX, code_tokens
from taalproef import lees_paren, mails

BATCH = 8
SEED = 42
LAGEN = 4
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
LEERTEMPO = 0.0001
MEETINTERVAL = 50


def trainingsbatches(records, tokenizer, seed):
    voorbeelden = [
        (prompt_tokens(tokenizer, [*PREFIX, invoer(mail)]), AFDELINGEN.index(mail["afdeling"]))
        for mail in records
    ]
    generator = random.Random(seed)
    while True:
        generator.shuffle(voorbeelden)
        groepen = list(batched(sorted(voorbeelden, key=lambda paar: len(paar[0])), BATCH))
        generator.shuffle(groepen)
        for groep in groepen:
            tokens, labels = zip(*groep, strict=True)
            breedte = max(map(len, tokens))
            yield (
                mx.array([t + [0] * (breedte - len(t)) for t in tokens]),
                mx.array([len(t) - 1 for t in tokens]),
                mx.array(labels),
            )


def toetssets():
    antwoorden = {mail["id"]: mail["afdeling"] for mail in lees("eindtest-antwoorden")}
    eindtest = [mail | {"afdeling": antwoorden[mail["id"]]} for mail in lees("eindtest")]
    with (DATA / "grensgevallen-v2-test.tsv").open(encoding="utf-8", newline="") as bestand:
        grensgevallen = mails(list(csv.DictReader(bestand, delimiter="\t")), "nl")
    return {
        "eindtest": eindtest,
        "hertoets": lees("hertoets"),
        "taalproef-nl": mails(lees_paren(), "nl"),
        "grensgevallen-v2": grensgevallen,
    }


def train(model, stappen, risico=False):
    seed = SEED + int(risico)
    mx.random.seed(seed)
    mx.reset_peak_memory()
    vorige = WORK / model / "demo-adapter" if risico else None
    netwerk, tokenizer = load(modelpad(model))
    if vorige:
        netwerk.freeze()
        linear_to_lora_layers(netwerk, LAGEN, LORA)
        netwerk.load_weights(str(vorige / "adapters.safetensors"), strict=False)
    tekstmodel = netwerk.language_model
    codes = code_tokens(tokenizer)
    validatie = lees("validatie")
    toets = toetssets()

    def toets_model(records):
        return meet(tekstmodel, tokenizer, codes, PREFIX, records)

    def toets_alle_sets():
        uitkomsten = {naam: toets_model(records) for naam, records in toets.items()}
        for naam, score in uitkomsten.items():
            print(f"{model} {naam}: {score['juist']}/{score['totaal']}", flush=True)
        return uitkomsten

    basis = toets_model(validatie)
    print(f"{model} basis validatie: {basis['juist']}/{basis['totaal']}", flush=True)
    basis_toets = {} if risico else toets_alle_sets()
    uitvoer = WORK / model / ("risico-adapter" if risico else "demo-adapter")
    uitvoer.mkdir(parents=True, exist_ok=True)
    if not risico:
        netwerk.freeze()
        linear_to_lora_layers(netwerk, LAGEN, LORA)
    adapterconfig = {"fine_tune_type": "lora", "num_layers": LAGEN, "lora_parameters": LORA}
    (uitvoer / "adapter_config.json").write_text(json.dumps(adapterconfig, indent=2) + "\n", encoding="utf-8")
    laag = tekstmodel.model.embed_tokens if tekstmodel.args.tie_word_embeddings else tekstmodel.lm_head
    antwoordgewichten = laag.weight[mx.array(codes)]
    klantenservice = AFDELINGEN.index("klantenservice")
    strafmatrix = mx.array([
        [float(keuze != klantenservice and keuze != label) for keuze in range(len(AFDELINGEN))]
        for label in range(len(AFDELINGEN))
    ])

    def verlies(n, tokens, eindposities, labels):
        verborgen = n.language_model.model(tokens)[mx.arange(tokens.shape[0]), eindposities]
        logits = (verborgen @ antwoordgewichten.T).astype(mx.float32)
        routeverlies = nn.losses.cross_entropy(logits, labels, reduction="mean")
        if risico:
            routeverlies += (mx.softmax(logits, axis=-1) * strafmatrix[labels]).sum(axis=-1).mean()
        return routeverlies

    def selectiemeting():
        if not risico:
            score = toets_model(validatie)
            return score, (score["juist"],)
        from routeer_betrouwbaar import STANDAARDPRECISIE, bepaal_temperatuur, beleid, meet_logits, voorspellingen

        logits = meet_logits(tekstmodel, tokenizer, codes, validatie)
        temperatuur = bepaal_temperatuur(logits, validatie)
        voorstellen = voorspellingen(logits, temperatuur)
        gekozen = beleid(validatie, voorstellen)[str(STANDAARDPRECISIE)]
        score = gekozen["validatie"]
        return gekozen, (score["goed_andere_afdeling"], -score["onterecht_andere_afdeling"])

    optimizer = optim.Adam(learning_rate=LEERTEMPO)
    leer = nn.value_and_grad(netwerk, verlies)
    records = lees("train") + contrastmails() + lees_verbeterde_mails("nl")
    batches = trainingsbatches(records, tokenizer, seed)
    selectie = []
    beste_score = (-1,)
    beste_stap = None
    duur = 0.0
    verlieswaarden = []
    interval = MEETINTERVAL // 2 if risico else MEETINTERVAL
    for stap in range(1, stappen + 1):
        start = time.perf_counter()
        if risico:
            for laag in netwerk.layers[-LAGEN:]:
                laag.train()
        else:
            netwerk.train()
        waarde, grad = leer(netwerk, *next(batches))
        optimizer.update(netwerk, grad)
        mx.eval(netwerk.state, optimizer.state, waarde)
        duur += time.perf_counter() - start
        verlieswaarden.append(float(waarde.item()))
        if stap == 1 or stap % 10 == 0:
            print(f"Stap {stap}/{stappen}, verlies {sum(verlieswaarden)/len(verlieswaarden):.3f}, training {duur:.1f} s", flush=True)
            verlieswaarden.clear()
        if stap % interval == 0 or stap == stappen:
            netwerk.eval()
            score, vergelijk = selectiemeting()
            selectie.append({"stap": stap, "score": score})
            if risico:
                print(f"{model} stap {stap} validatie: {score['validatie']}", flush=True)
            else:
                print(f"{model} stap {stap} validatie: {score['juist']}/{score['totaal']}", flush=True)
            if vergelijk > beste_score:
                beste_score = vergelijk
                beste_stap = stap
                tijdelijk = uitvoer / "tussenstand.safetensors"
                mx.save_safetensors(str(tijdelijk), dict(tree_flatten(netwerk.trainable_parameters())))
                tijdelijk.replace(uitvoer / "adapters.safetensors")

    netwerk.load_weights(str(uitvoer / "adapters.safetensors"), strict=False)
    netwerk.eval()
    scores = {} if risico else toets_alle_sets()
    bewaar(model, "finetuning-risico" if risico else "finetuning-demo", {
        "trainingsmails": len(records), "stappen": stappen, "seed": seed, "batchgrootte": BATCH,
        "leertempo": LEERTEMPO, "adapterconfig": adapterconfig, "risicostraf": 1.0 if risico else 0.0,
        "trainingsduur_seconden": round(duur, 2), "mlx_piek_bytes": mx.get_peak_memory(),
        "basis": {"validatie": basis, **basis_toets}, "checkpointkeuze": selectie,
        "gekozen_stap": beste_stap, "adapter": {"validatie": toets_model(validatie), **scores},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen35-2b", choices=("qwen35-2b", "qwen35"))
    parser.add_argument("--stappen", default=200, type=int)
    parser.add_argument("--risico", action="store_true", help="Train verder met een extra straf op een verkeerde automatische route")
    args = parser.parse_args()
    if args.stappen < 1:
        parser.error("--stappen moet positief zijn")
    if args.risico and not (WORK / args.model / "demo-adapter" / "adapters.safetensors").is_file():
        parser.error("Train de gewone LoRA-adapter eerst.")
    train(args.model, args.stappen, args.risico)
