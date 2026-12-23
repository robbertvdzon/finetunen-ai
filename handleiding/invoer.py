import json
from itertools import batched
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load

parser.add_argument("onderwerp", nargs="?")
parser.add_argument("tekst", nargs="?")
args = parser.parse_args()
kort = getattr(args, "kort", False)
if args.actie == "mail" and args.tekst is None:
    parser.error("Geef het onderwerp en de mailtekst elk tussen aanhalingstekens.")
if args.actie != "mail" and args.onderwerp is not None:
    parser.error("Alleen de opdracht mail verwacht een onderwerp en een tekst.")

mapje = Path(methode + ("-kort" if kort else ""))
bestand = mapje / "beste.safetensors"
if args.actie == "train" and mapje.exists():
    raise SystemExit(f"{mapje} bestaat al. Je resultaten blijven bewaard. Geef de map een andere naam om opnieuw te trainen.")
if methode != "basis" and args.actie in ("meet", "mail", "getrainde-mail") and not bestand.is_file():
    keuze = 2 if kort else 3
    raise SystemExit(f"Train eerst deze variant met keuze {keuze}.")
mx.random.seed(42)
np.random.seed(42)
q, tok, config = load("qwen", return_config=True)
q.eval()
chat = [{"role": "system", "content": systeem}, {"role": "user", "content": vraag}]
sjabloon = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
sjabloon += "Trefwoord:"
encode = lambda s: tok.encode(s, add_special_tokens=False)
opties = [encode(" " + w) for w in woorden]
assert all(len(o) == 1 for o in opties)
ids = mx.array([o[0] for o in opties])

def tekst(r):
    bericht = r["onderwerp"] + "\n" + r["mail"] if r["onderwerp"] else r["mail"]
    return sjabloon.replace("{bericht}", bericht)

def lees(naam):
    mails = [json.loads(s) for s in Path(naam + ".jsonl").read_text().splitlines()]
    assert len(mails) == (20000 if naam == "train" else 1000)
    if kort:
        aantal = 400 if naam == "train" else 100
        indices = np.random.default_rng(42).permutation(len(mails))[:aantal]
        return [mails[i] for i in indices]
    return mails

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

def toon(label, mails, keuzes):
    if args.actie == "mail":
        print(label, namen[keuzes[0]])
    else:
        print(f"{label} {tel(mails, keuzes)} van {len(mails)} goed")

def afdeling(keuzes):
    print("Afdeling:", namen[keuzes[0]].replace("_", " ").capitalize())

if args.actie in ("basis-mail", "getrainde-mail"):
    mails = [{"onderwerp": "", "mail": sys.stdin.read()}]
    if args.actie == "basis-mail":
        afdeling(basis(q, mails))
        raise SystemExit(0)

# Eerst de ongewijzigde Qwen gebruiken, vóór we de getrainde gewichten laden.
if args.actie == "mail":
    mails = [{"onderwerp": args.onderwerp, "mail": args.tekst}]
elif args.actie in ("meet", "zonder"):
    if methode == "basis":
        valid = lees("validatie")
        toon("Validatie:", valid, basis(q, valid))
    mails = lees("eindtest")
if args.actie not in ("train", "getrainde-mail"):
    toon("Zonder training:", mails, basis(q, mails))
    if methode == "basis" or args.actie == "zonder":
        raise SystemExit(0)
