"""Vergelijk finetunemethoden met hetzelfde Qwen-model en dezelfde mails."""

import argparse
from itertools import batched
import json
from math import ceil
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models.base import create_causal_mask
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import dequantize_model, quantize_model, save
import numpy as np

from router import AFDELINGEN, CODES, berichten, lees, tel

METHODEN = {
    "lora": 1e-4, "qlora": 1e-4, "laatste-lagen": 2e-5, "volledig": 2e-5,
    "bitfit": 5e-4, "classificatielaag": 1e-3, "adapterlagen": 3e-4,
    "ia3": 3e-4, "prompt-tuning": 3e-3, "prefix-tuning": 3e-3,
}
LOKALE_SERVER = {"classificatielaag", "adapterlagen", "prefix-tuning"}
BATCH = 8
STAPGROOTTE = 100
GEDULD = 5
ZAAD = 42
RANG = 8
PROMPTMARKERINGEN = (
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
)


class Adapter(nn.Module):
    """Een kleine niet-lineaire restverbinding na een bestaand blok."""

    def __init__(self, blok, breedte, dtype):
        super().__init__()
        self.blok = blok
        self.omlaag = nn.Linear(breedte, 32, bias=False)
        self.omhoog = nn.Linear(32, breedte, bias=False)
        self.omlaag.weight = self.omlaag.weight.astype(dtype)
        self.omhoog.weight = mx.zeros((breedte, 32), dtype=dtype)

    def __call__(self, x, mask=None, cache=None):
        uit = self.blok(x, mask, cache)
        return uit + self.omhoog(nn.gelu(self.omlaag(uit)))


class Schaal(nn.Module):
    def __init__(self, basis, op_invoer):
        super().__init__()
        self.basis = basis
        self.op_invoer = op_invoer
        self.factor = mx.ones(basis.weight.shape[int(op_invoer)], dtype=basis.weight.dtype)

    def __call__(self, x):
        if self.op_invoer:
            return self.basis(x * self.factor)
        return self.basis(x) * self.factor

    def fuse(self):
        factor = self.factor.astype(mx.float32)
        gewicht = self.basis.weight
        schaal = factor[None, :] if self.op_invoer else factor[:, None]
        self.basis.weight = (gewicht.astype(mx.float32) * schaal).astype(gewicht.dtype)
        if not self.op_invoer and "bias" in self.basis:
            bias = self.basis.bias
            self.basis.bias = (bias.astype(mx.float32) * factor).astype(bias.dtype)
        return self.basis


class VoorloopCache:
    def __init__(self, keys, values):
        self.keys = keys
        self.values = values
        self.offset = keys.shape[2]

    def make_mask(self, lengte, *, return_array=False, window_size=None):
        return create_causal_mask(lengte, offset=self.offset, window_size=window_size)

    def update_and_fetch(self, keys, values):
        return mx.concatenate([self.keys, keys], axis=2), mx.concatenate([self.values, values], axis=2)


class Prefix(nn.Module):
    def __init__(self, basis):
        super().__init__()
        self.basis = basis
        config = basis.args
        dtype = basis.model.embed_tokens.weight.dtype
        vorm = (len(basis.layers), config.num_key_value_heads, 8, config.hidden_size // config.num_attention_heads)
        self.prefix_keys = (mx.random.normal(vorm) * .02).astype(dtype)
        self.prefix_values = (mx.random.normal(vorm) * .02).astype(dtype)

    def verborgen(self, tokens):
        caches = []
        for i in range(len(self.basis.layers)):
            vorm = (tokens.shape[0], *self.prefix_keys.shape[1:])
            caches.append(VoorloopCache(mx.broadcast_to(self.prefix_keys[i][None], vorm),
                                        mx.broadcast_to(self.prefix_values[i][None], vorm)))
        return self.basis.model(tokens, cache=caches)

    def __call__(self, tokens):
        return self.basis.model.embed_tokens.as_linear(self.verborgen(tokens))


class ZachtePrompt(nn.Module):
    def __init__(self, basis):
        super().__init__()
        self.basis = basis
        gewicht = basis.model.embed_tokens.weight
        self.prompt = (mx.random.normal((8, gewicht.shape[1])) * .02).astype(gewicht.dtype)

    def verborgen(self, tokens):
        embeddings = self.basis.model.embed_tokens(tokens)
        voorloop = mx.broadcast_to(self.prompt, (tokens.shape[0], *self.prompt.shape))
        verborgen = self.basis.model(tokens, input_embeddings=mx.concatenate([voorloop, embeddings], axis=1))
        return verborgen[:, len(self.prompt):]

    def __call__(self, tokens):
        return self.basis.model.embed_tokens.as_linear(self.verborgen(tokens))


def bouw(pad, methode, basisgewichten=None):
    model, tokenizer, config = load(pad, return_config=True)
    if basisgewichten is not None:
        if methode != "classificatielaag":
            raise ValueError("Een bestaand checkpoint als basis is alleen bedoeld voor de classificatielaag.")
        model.load_weights(list(mx.load(str(basisgewichten)).items()))
    if methode == "qlora":
        model, config = quantize_model(model, config, group_size=64, bits=4)
    model.freeze()
    if methode in {"lora", "qlora"}:
        linear_to_lora_layers(model, 4, {"rank": RANG, "scale": 20.0, "dropout": 0.0})
    elif methode == "volledig":
        model.unfreeze()
    elif methode == "laatste-lagen":
        for laag in model.layers[-4:]:
            laag.unfreeze()
    elif methode == "bitfit":
        for _, laag in model.named_modules():
            if "bias" in laag:
                laag.unfreeze(keys=["bias"], recurse=False)
    elif methode == "adapterlagen":
        for i in range(len(model.layers) - 4, len(model.layers)):
            laag = model.layers[i]
            model.model.layers[i] = Adapter(laag, model.args.hidden_size, model.model.embed_tokens.weight.dtype)
    elif methode == "ia3":
        for laag in model.layers:
            laag.self_attn.k_proj = Schaal(laag.self_attn.k_proj, op_invoer=False)
            laag.self_attn.v_proj = Schaal(laag.self_attn.v_proj, op_invoer=False)
            laag.mlp.down_proj = Schaal(laag.mlp.down_proj, op_invoer=True)
    elif methode == "prefix-tuning":
        model = Prefix(model)
    elif methode == "prompt-tuning":
        model = ZachtePrompt(model)
    return model, tokenizer, config


def encodeer(tokenizer, records, *, training=False):
    uit = []
    for mail in records:
        invoer = berichten(mail)
        prompt = tokenizer.apply_chat_template(invoer, tokenize=True, add_generation_prompt=True, return_dict=False)
        if training:
            antwoord = {"role": "assistant", "content": CODES[mail["afdeling"]]}
            compleet = tokenizer.apply_chat_template([*invoer, antwoord], tokenize=True, return_dict=False)
            if compleet[:len(prompt)] != prompt or len(compleet) > 512:
                raise ValueError(f"Ongeldig formaat of te lange trainingsmail: {mail['id']}")
            uit.append((compleet, len(prompt)))
        else:
            uit.append(prompt)
    return uit


def batches(reeksen, grootte=8):
    volgorde = sorted(range(len(reeksen)), key=lambda i: len(reeksen[i]))
    for groep in batched(volgorde, grootte):
        lengtes = [len(reeksen[i]) for i in groep]
        tokens = [reeksen[i] + [0] * (max(lengtes) - lengte)
                  for i, lengte in zip(groep, lengtes, strict=True)]
        yield groep, mx.array(tokens), mx.array(lengtes)


def verborgen(model, tokens):
    return model.verborgen(tokens) if isinstance(model, (Prefix, ZachtePrompt)) else model.model(tokens)


def uitkomsten(model, tokenizer, reeksen):
    voorspellingen = [None] * len(reeksen)
    basis = model.basis if isinstance(model, (Prefix, ZachtePrompt)) else model
    voorlaag = basis.model.embed_tokens.as_linear if basis.args.tie_word_embeddings else basis.lm_head
    for indices, tokens, lengtes in batches(reeksen):
        start = time.perf_counter()
        laatste = verborgen(model, tokens)[mx.arange(len(indices)), lengtes - 1]
        scores = voorlaag(laatste).astype(mx.float32)
        keuze = mx.argmax(scores, axis=-1)
        kansen = mx.exp(mx.max(scores, axis=-1) - mx.logsumexp(scores, axis=-1))
        ids, probs = keuze.tolist(), kansen.tolist()
        ms = round(1000 * (time.perf_counter() - start) / len(indices), 2)
        for i, token, score in zip(indices, ids, probs, strict=True):
            code = tokenizer.decode([token]).strip()
            voorspellingen[i] = {"code": code, "score": score if code in AFDELINGEN else 0, "ms": ms}
    return voorspellingen


def drempel_en_telling(records, voorspeld):
    def beoordeel(drempel):
        waarde = tel(records, voorspeld, drempel)
        fout = waarde["aantallen"].get("verkeerde_specialist", 0)
        return (waarde["foutpunten"], fout, drempel), waarde

    sleutel, waarde = min((beoordeel(drempel) for drempel in range(101)), key=lambda x: x[0])
    return sleutel[-1], waarde


def cijfer(waarde):
    return round(10 * (1 - waarde["foutpunten"] / (5 * waarde["totaal"])), 3)


def schrijf_json(pad, resultaat):
    tijdelijk = pad.with_suffix(".tmp")
    tijdelijk.write_text(json.dumps(resultaat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tijdelijk.replace(pad)


def bewaar_gewichten(pad, model):
    tijdelijk = pad.with_name(pad.stem + ".tmp.safetensors")
    mx.save_safetensors(str(tijdelijk), dict(tree_flatten(model.trainable_parameters())))
    tijdelijk.replace(pad)


class StopOpValidatie(Exception):
    pass


class Checkpoints(TrainingCallback):
    def __init__(self, model, records, voorspel, pad, min_stappen):
        self.model = model
        self.records = records
        self.voorspel = voorspel
        self.pad = pad
        self.min_stappen = min_stappen
        self.beste = None
        self.stilstand = 0

    def controleer(self, stap, train_info=None):
        training = self.model.training
        self.model.eval()
        try:
            voorspeld = self.voorspel()
            drempel, met = drempel_en_telling(self.records, voorspeld)
            zonder = tel(self.records, voorspeld)
            # Bij gelijke foutkosten telt de veiligheid, daarna de kwaliteit zonder vangnet.
            rang = (met["foutpunten"], met["aantallen"].get("verkeerde_specialist", 0), zonder["foutpunten"])
            punt = {
                "stap": stap, "drempel": drempel, "cijfer": cijfer(met),
                "cijfer_zonder_drempel": cijfer(zonder),
                "goed_zonder_drempel": zonder["goed"], "foutpunten": met["foutpunten"],
                "aantallen": met["aantallen"], "aantallen_zonder_drempel": zonder["aantallen"],
                "train_loss": None if train_info is None else train_info["train_loss"],
            }
            if self.beste is None or rang < self.beste:
                self.beste = rang
                self.stilstand = 0
                bewaar_gewichten(self.pad / "beste.safetensors", self.model)
                schrijf_json(self.pad / "beste.json", punt)
            elif stap:
                self.stilstand += 1
            punt["stilstand"] = self.stilstand
            with (self.pad / "validatiecurve.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(punt, ensure_ascii=False) + "\n")
            print(f"Stap {stap}: {punt['cijfer']:.3f}/10, {zonder['goed']}/{zonder['totaal']} eerste keuzes juist, "
                  f"{met['foutpunten']} foutpunten, drempel {drempel}%", flush=True)
            if stap >= self.min_stappen and self.stilstand >= GEDULD:
                raise StopOpValidatie()
        finally:
            self.model.train(training)

    def on_train_loss_report(self, train_info):
        self.controleer(train_info["iteration"], train_info)


def trainen(args):
    args.uitvoer.mkdir(parents=True, exist_ok=True)
    curve = args.uitvoer / "validatiecurve.jsonl"
    if curve.exists():
        raise ValueError("Gebruik een nieuwe uitvoermap voor een nieuwe trainingsrun.")
    records = lees(args.trainmails)
    valid = lees(args.validatie)
    if not valid or {r["id"] for r in records} & {r["id"] for r in valid}:
        raise ValueError("Verwacht een aparte, niet-lege validatieset.")
    min_stappen = ceil(len(records) / BATCH)
    mx.random.seed(ZAAD)
    np.random.seed(ZAAD)
    start = time.perf_counter()
    model, tokenizer, _ = bouw(args.model, args.methode, args.basisgewichten)
    valid_tokens = encodeer(tokenizer, valid)
    if args.methode == "classificatielaag":
        return train_kop(args, model, tokenizer, records, valid, valid_tokens, min_stappen, start)
    training = encodeer(tokenizer, records, training=True)
    print(f"{len(records)} trainingsmails, {len(valid)} validatiemails, "
          f"{sum(x.size for _, x in tree_flatten(model.trainable_parameters()))} trainbare parameters", flush=True)
    controle = Checkpoints(model, valid, lambda: uitkomsten(model, tokenizer, valid_tokens),
                           args.uitvoer, min_stappen)
    controle.controleer(0)
    try:
        train(model=model, optimizer=optim.Adam(METHODEN[args.methode]), train_dataset=training,
              args=TrainingArgs(batch_size=BATCH, iters=args.max_stappen, steps_per_report=STAPGROOTTE,
                                steps_per_save=args.max_stappen + 1, max_seq_length=512,
                                adapter_file=args.uitvoer / "laatste.safetensors"),
              training_callback=controle)
        reden = "stappenlimiet"
    except StopOpValidatie:
        reden = "vijf controles zonder verbetering"
    rond_af(args, len(records), min_stappen, start, reden)


def rond_af(args, aantal, min_stappen, start, reden):
    curve = lees(args.uitvoer / "validatiecurve.jsonl")
    beste = json.loads((args.uitvoer / "beste.json").read_text())
    schrijf_json(args.uitvoer / "training.json", {
        "methode": args.methode, "trainingsmails": aantal,
        "stappen_per_ronde": min_stappen, "beste_stap": beste["stap"],
        "uitgevoerde_stappen": curve[-1]["stap"], "reden_stop": reden,
        "seconden": round(time.perf_counter() - start, 2),
        "mlx_piek_gb": round(mx.get_peak_memory() / 1e9, 2),
    })


def kenmerken(model, reeksen):
    uit = np.empty((len(reeksen), 2 * model.args.hidden_size), dtype=np.float32)
    for indices, tokens, lengtes in batches(reeksen, grootte=16):
        h = model.model(tokens).astype(mx.float32)
        masker = mx.arange(tokens.shape[1])[None, :] < lengtes[:, None]
        gem = (h * masker[..., None]).sum(axis=1) / lengtes[:, None]
        laatste = h[mx.arange(len(indices)), lengtes - 1]
        uit[list(indices)] = np.array(mx.concatenate([gem, laatste], axis=1))
    return mx.array(uit)


class Classificatielaag(nn.Module):
    def __init__(self, breedte):
        super().__init__()
        self.laag = nn.Linear(breedte, len(AFDELINGEN))
        self.gemiddelde = mx.zeros((breedte,))
        self.spreiding = mx.ones((breedte,))
        self.freeze(keys=["gemiddelde", "spreiding"], recurse=False)

    def __call__(self, x):
        return self.laag((x - self.gemiddelde) / self.spreiding)


def classificeer(kop, x, tijden=None):
    probs = mx.softmax(kop(x), axis=-1)
    codes = tuple(AFDELINGEN)
    if tijden is None:
        tijden = [0.0] * len(x)
    return [{"code": codes[code], "score": score, "ms": ms}
            for code, score, ms in zip(mx.argmax(probs, axis=1).tolist(), mx.max(probs, axis=1).tolist(), tijden, strict=True)]


def train_kop(args, model, tokenizer, records, valid, valid_tokens, min_stappen, start):
    print("Bouw representaties voor de classificatielaag.", flush=True)
    x = kenmerken(model, encodeer(tokenizer, records))
    val = kenmerken(model, valid_tokens)
    y = mx.array([tuple(AFDELINGEN).index(CODES[r["afdeling"]]) for r in records])
    kop = Classificatielaag(x.shape[1])
    kop.gemiddelde = x.mean(axis=0)
    kop.spreiding = mx.maximum(x.std(axis=0), .01)
    mx.save_safetensors(str(args.uitvoer / "normalisatie.safetensors"), {
        "gemiddelde": kop.gemiddelde, "spreiding": kop.spreiding,
    })
    opt = optim.Adam(METHODEN[args.methode])
    controle = Checkpoints(kop, valid, lambda: classificeer(kop, val), args.uitvoer, min_stappen)
    controle.controleer(0)

    def verlies(kop, invoer, labels):
        return nn.losses.cross_entropy(kop(invoer), labels, reduction="mean")

    leer = nn.value_and_grad(kop, verlies)
    rng = np.random.default_rng(ZAAD)
    reden = "stappenlimiet"
    try:
        for i in range(1, args.max_stappen + 1):
            positie = (i - 1) % min_stappen
            if positie == 0:
                volgorde = rng.permutation(len(records))
            batch = mx.array(volgorde[positie * BATCH:(positie + 1) * BATCH])
            loss, gradiënt = leer(kop, x[batch], y[batch])
            opt.update(kop, gradiënt)
            mx.eval(kop.state, opt.state, loss)
            if i % STAPGROOTTE == 0 or i == args.max_stappen:
                controle.controleer(i, {"train_loss": loss.item()})
    except StopOpValidatie:
        reden = "vijf controles zonder verbetering"
    rond_af(args, len(records), min_stappen, start, reden)


def geladen(args):
    model, tokenizer, config = bouw(args.model, args.methode, args.basisgewichten)
    beste = json.loads((args.uitvoer / "beste.json").read_text())
    if args.methode == "classificatielaag":
        kop = Classificatielaag(2 * model.args.hidden_size)
        kop.load_weights(list(mx.load(str(args.uitvoer / "beste.safetensors")).items()), strict=False)
        kop.load_weights(list(mx.load(str(args.uitvoer / "normalisatie.safetensors")).items()), strict=False)
        return model.eval(), tokenizer, config, beste, kop.eval()
    model.load_weights(list(mx.load(str(args.uitvoer / "beste.safetensors")).items()), strict=False)
    return model.eval(), tokenizer, config, beste, None


def exporteren(args):
    if args.methode in LOKALE_SERVER:
        raise SystemExit("Deze aanpassing draait via de lokale Python-REST-server; ze is geen standaard GGUF-model.")
    model, tokenizer, config, _, _ = geladen(args)
    if args.methode == "prompt-tuning":
        ids = tokenizer.encode("".join(PROMPTMARKERINGEN), add_special_tokens=False)
        if len(set(ids)) != len(PROMPTMARKERINGEN):
            raise ValueError("De promptmarkeringen moeten afzonderlijke tokens zijn.")
        basis = model.basis
        gewichten = basis.model.embed_tokens.weight
        # Met een losse uitvoerlaag blijven de originele uitvoergewichten gelijk.
        uitvoerlaag = nn.Linear(gewichten.shape[1], gewichten.shape[0], bias=False)
        uitvoerlaag.weight = gewichten
        basis.lm_head = uitvoerlaag
        basis.args.tie_word_embeddings = False
        config["tie_word_embeddings"] = False
        basis.model.embed_tokens.weight = gewichten.at[mx.array(ids)].add(model.prompt - gewichten[mx.array(ids)])
        model = basis
    fusies = []
    for naam, module in model.named_modules():
        if isinstance(module, Schaal):
            fusies.append((naam, module.fuse()))
        elif hasattr(module, "fuse"):
            fusies.append((naam, module.fuse(dequantize=True)))
    if fusies:
        model.update_modules(tree_unflatten(fusies))
    if args.methode == "qlora":
        model = dequantize_model(model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)
    save(args.uitvoer / "model", args.model, model, tokenizer, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", "exporteer"))
    parser.add_argument("methode", choices=METHODEN)
    parser.add_argument("--model", default="./basis")
    parser.add_argument("--basisgewichten", type=Path)
    parser.add_argument("--trainmails", type=Path, default=Path("train-20000.jsonl"))
    parser.add_argument("--validatie", type=Path, default=Path("validatie.jsonl"))
    parser.add_argument("--uitvoer", type=Path, required=True)
    parser.add_argument("--max-stappen", type=int, default=50_000)
    args = parser.parse_args()
    {"train": trainen, "exporteer": exporteren}[args.actie](args)


if __name__ == "__main__":
    main()
