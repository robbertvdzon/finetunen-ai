"""Gebruik dezelfde zes antwoordtokens voor de Qwen-prompt en QLoRA."""

from itertools import batched
import json
import random

from huggingface_hub import snapshot_download
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.tuner.utils import linear_to_lora_layers
import numpy as np

from modelmatrix import (
    BATCH, EPOCHS, PROMPTS, QWEN, RANK, SEED,
    kalibreer, kies_kalibratie, labelindices, lineaire_scores, selecteer_lineair,
)
from modelverkenning import prompt_tokens
from proef import invoer
from routeverbetering import code_tokens


def bouw(model, variant, map_, training, validatie, *, vaste_prompt=None):
    mx.set_cache_limit(2 * 1024**3)
    grootte, revisie = QWEN[model]
    bron = f"mlx-community/Qwen3.5-{grootte}-4bit"
    pad = snapshot_download(bron, revision=revisie, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    netwerk, tokenizer = load(pad)
    tekstmodel = netwerk.language_model
    kern = tekstmodel.model
    uitvoer = kern.embed_tokens if tekstmodel.args.tie_word_embeddings else tekstmodel.lm_head
    ids = mx.array(code_tokens(tokenizer))
    antwoordgewicht = uitvoer.weight[ids]
    if isinstance(uitvoer, (nn.QuantizedEmbedding, nn.QuantizedLinear)):
        biases = None if uitvoer.biases is None else uitvoer.biases[ids]
        antwoordgewicht = mx.dequantize(
            antwoordgewicht, uitvoer.scales[ids], biases, group_size=uitvoer.group_size,
            bits=uitvoer.bits, mode=uitvoer.mode,
        )
    uitleg = {"bron": bron, "revisie": revisie, "precisie": "4-bit MLX", "apparaat": "metal"}

    def encodeer(records, prompt=None):
        if prompt is None:
            return [tokenizer.encode(invoer(mail)["content"], add_special_tokens=False) for mail in records]
        prefix = [{"role": "system", "content": PROMPTS[prompt]}]
        return [prompt_tokens(tokenizer, [*prefix, invoer(r)]) for r in records]

    def vorm_batch(groep):
        breedte = max(map(len, groep))
        invoerbatch = mx.array([t + [0] * (breedte - len(t)) for t in groep])
        lengte = mx.array([len(t) for t in groep])
        return invoerbatch, lengte

    def scores_of_kenmerken(records, prompt, kenmerken=False):
        tokens = encodeer(records, prompt)
        volgorde = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        batchgrootte = 8 if model == "qwen35-9b" and not kenmerken else 16
        groepen = []
        for i, groep in enumerate(batched(volgorde, batchgrootte), 1):
            invoerbatch, lengte = vorm_batch([tokens[i] for i in groep])
            verborgen = kern(invoerbatch)
            laatste = verborgen[mx.arange(len(groep)), lengte - 1]
            if kenmerken:
                masker = mx.arange(invoerbatch.shape[1])[None, :] < lengte[:, None]
                gemiddelde = (verborgen.astype(mx.float32) * masker[..., None]).sum(axis=1) / lengte[:, None]
                uitkomst = mx.concatenate((gemiddelde, laatste.astype(mx.float32)), axis=-1)
            else:
                uitkomst = laatste @ antwoordgewicht.T
            groepen.append(np.asarray(uitkomst.astype(mx.float32)))
            if i % 16 == 0:
                print(f"{min(i * batchgrootte, len(records))}/{len(records)} modelscores", flush=True)
        return np.concatenate(groepen)[np.argsort(volgorde)]

    prompt = "kort"
    if variant == "prompt":
        if vaste_prompt is not None:
            return lambda r: scores_of_kenmerken(r, vaste_prompt), None, uitleg | {"prompt": vaste_prompt}
        kandidaten = {}
        for p in PROMPTS:
            print(f"Validatieprompt {p}", flush=True)
            kandidaten[p] = scores_of_kenmerken(validatie, p)
        naam, beleid = kies_kalibratie(kandidaten, validatie)
        print(f"Eindtest met de {naam}e prompt", flush=True)
        return lambda r: scores_of_kenmerken(r, naam), beleid, uitleg | {"prompt": naam}

    if variant == "classificatielaag":
        x = scores_of_kenmerken(training, None, kenmerken=True)
        print(f"{len(training)} trainingsrepresentaties klaar", flush=True)
        val = scores_of_kenmerken(validatie, None, kenmerken=True)
        kop, sterkte, beleid = selecteer_lineair(x, labelindices(training), val, validatie)
        np.savez(map_ / "qwen-classificatielaag.npz", centrum=kop[0], schaal=kop[1], gewichten=kop[2], bias=kop[3])
        return (lambda r: lineaire_scores(scores_of_kenmerken(r, None, kenmerken=True), kop)), beleid, uitleg | {"ridge": sterkte}

    vorige = map_ / "prompt.json"
    if vorige.is_file():
        prompt = json.loads(vorige.read_text(encoding="utf-8"))["instellingen"]["prompt"]
    mx.random.seed(SEED)
    laatste_laag = netwerk.layers[-1]
    if laatste_laag.is_linear:
        raise ValueError("De voorwaartse splitsing verwacht een aandachtlaag als laatste laag.")

    def voorlaatste(invoerbatch):
        verborgen = kern.embed_tokens(invoerbatch)
        aandachtmasker = create_attention_mask(verborgen)
        for laag in netwerk.layers[:-1]:
            verborgen = laag(verborgen, mask=None if laag.is_linear else aandachtmasker)
        return verborgen

    def bevroren_batches(records):
        tokens = encodeer(records, prompt)
        volgorde = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        batches = []
        vooruit_batch = 2 * BATCH if model == "qwen35-9b" else BATCH
        for i, groep in enumerate(batched(volgorde, vooruit_batch), 1):
            invoerbatch, lengte = vorm_batch([tokens[j] for j in groep])
            verborgen = voorlaatste(invoerbatch)
            masker = create_attention_mask(verborgen)
            if i == 1:
                volledig = kern(invoerbatch)
                gesplitst = kern.norm(laatste_laag(verborgen, mask=masker))
                verschil = mx.max(mx.abs(volledig.astype(mx.float32) - gesplitst.astype(mx.float32))).item()
                if verschil > 0.02:
                    raise ValueError(f"Ongelijke bevroren prefix: {verschil}")
            mx.eval(verborgen, lengte)
            labels = mx.array(labelindices([records[j] for j in groep]))
            for start in range(0, len(groep), BATCH):
                deel = slice(start, start + BATCH)
                batches.append((verborgen[deel], lengte[deel], labels[deel]))
            if (i * vooruit_batch) % 192 == 0:
                print(f"{min(i * vooruit_batch, len(records))}/{len(records)} voorbereide trainings- of validatiemails", flush=True)
        return batches, np.argsort(volgorde)

    trein, _ = bevroren_batches(training)
    val, volgorde = bevroren_batches(validatie)
    netwerk.freeze()
    configuratie = {"rank": RANK, "scale": 20.0, "dropout": 0.0}
    linear_to_lora_layers(netwerk, 1, configuratie)
    laatste_laag = netwerk.layers[-1]

    def eindscores(laag, verborgen, lengte):
        eind = kern.norm(laag(verborgen, mask=create_attention_mask(verborgen)))
        return (eind[mx.arange(len(lengte)), lengte - 1] @ antwoordgewicht.T).astype(mx.float32)

    def verlies(laag, verborgen, lengte, labels):
        return nn.losses.cross_entropy(eindscores(laag, verborgen, lengte), labels, reduction="mean")

    leer = nn.value_and_grad(laatste_laag, verlies)
    optimizer = optim.Adam(learning_rate=0.00015)
    generator = random.Random(SEED)
    beste = None
    checkpoints = []
    for epoch in range(1, EPOCHS + 1):
        laatste_laag.train()
        generator.shuffle(trein)
        for i, batch in enumerate(trein, 1):
            waarde, gradiënt = leer(laatste_laag, *batch)
            optimizer.update(laatste_laag, gradiënt)
            mx.eval(laatste_laag.state, optimizer.state, waarde)
            if i % 24 == 0:
                print(f"Epoch {epoch}, minibatch {i}/{len(trein)}: {float(waarde.item()):.3f}", flush=True)
        laatste_laag.eval()
        val_scores = np.concatenate([np.asarray(eindscores(laatste_laag, x, n)) for x, n, _ in val])[volgorde]
        beleid = kalibreer(val_scores, validatie)
        kosten = beleid["validatie"]["kwaliteit_foutpunten_per_100"]
        checkpoints.append({"epoch": epoch, "validatie": kosten})
        print(f"Epoch {epoch}: {kosten} foutpunten/100 op validatie", flush=True)
        if beste is None or kosten < beste[0]:
            beste = kosten, epoch, beleid, dict(tree_flatten(netwerk.trainable_parameters()))
    _, epoch, beleid, gewichten = beste
    netwerk.load_weights(list(gewichten.items()), strict=False)
    mx.save_safetensors(str(map_ / "adapters.safetensors"), gewichten)
    (map_ / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": 1, "lora_parameters": configuratie,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Eindtest met de adapter na epoch {epoch}", flush=True)
    return lambda r: scores_of_kenmerken(r, prompt), beleid, uitleg | {
        "prompt": prompt, "rank": RANK, "epoch": epoch, "checkpoints": checkpoints,
    }
