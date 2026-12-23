import json
import sys
from itertools import batched
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load

mapje = Path(methode)
bestand = mapje / "beste.safetensors"
mx.random.seed(42)
np.random.seed(42)
q, tok, config = load("qwen", return_config=True)
chat = [{"role": "system", "content": systeem}, {"role": "user", "content": vraag}]
sjabloon = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
sjabloon += "Trefwoord:"
encode = lambda s: tok.encode(s, add_special_tokens=False)
opties = [encode(" " + w) for w in woorden]
assert all(len(o) == 1 for o in opties)
ids = mx.array([o[0] for o in opties])

def tekst(r):
    return sjabloon.replace("{bericht}", r["onderwerp"] + "\n" + r["mail"])

def lees(naam):
    return [json.loads(s) for s in Path(naam + ".jsonl").read_text().splitlines()]

def batches(mails, grootte):
    reeks = [encode(tekst(r)) for r in mails]
    for groep in batched(sorted(range(len(reeks)), key=lambda i: len(reeks[i])), grootte):
        lengtes = [len(reeks[i]) for i in groep]
        tokens = [reeks[i] + [0] * (max(lengtes) - len(reeks[i])) for i in groep]
        yield list(groep), mx.array(tokens), mx.array(lengtes)

def basis(model, mails):
    keuzes = np.empty(len(mails), dtype=int)
    for ix, x, n in batches(mails, 8):
        laatste = model.model(x)[mx.arange(len(ix)), n - 1]
        scores = model.model.embed_tokens.as_linear(laatste)[:, ids]
        keuzes[ix] = np.array(scores.astype(mx.float32)).argmax(axis=1)
    return keuzes

def tel(mails, keuzes):
    return sum(r["afdeling"] == namen[i] for r, i in zip(mails, keuzes, strict=True))
