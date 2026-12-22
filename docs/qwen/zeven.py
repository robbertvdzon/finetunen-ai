"""Eén lokale vergelijking met zeven afdelingen. Gebruik start.sh in een nieuwe map."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import router

NAMEN = [
    "inlichtingen",
    "nieuwe_reparaties",
    "planning",
    "nazorg",
    "onderdelen",
    "facturatie",
    "klantenservice",
]
CODES = dict(zip("ABCDEFG", NAMEN))
TERMS = [
    "informatie",
    "storing",
    "planning",
    "controle",
    "bestellen",
    "geld",
    "service",
]
HAND = "handmatig_uitzoeken"
DOEL = dict.fromkeys(NAMEN, 165) | {"inlichtingen": 55, "klantenservice": 55, HAND: 65}
DEFS = [
    "algemene vraag over diensten, prijzen of voorwaarden",
    "eerste reparatie of monteursbezoek aanvragen",
    "bestaande afspraak afstemmen, wijzigen of annuleren",
    "probleem na een eerdere reparatie",
    "los onderdeel zoeken, kopen, volgen of ruilen",
    "bestaande factuur, betaling of terugbetaling",
    "meerdere verzoeken waarvoor verschillende afdelingen nodig zijn",
]

router.AFDELINGEN = CODES
router.CODES = {v: k for k, v in CODES.items()}


def vraag(bericht):
    kop = "\n".join(f"{term} = {definitie}" for term, definitie in zip(TERMS, DEFS))
    return f"{kop}\n\nKlantmail:\n{bericht}\n\nKies het juiste trefwoord uit de lijst."


def encodeer(tok, records, *, training=False):
    chat = (
        tok.apply_chat_template(
            [{"role": "user", "content": vraag("{bericht}")}],
            tokenize=False,
            add_generation_prompt=True,
        )
        + "Trefwoord:"
    )
    opties = [tok.encode(" " + w, add_special_tokens=False) for w in TERMS]
    assert all(len(o) == 1 for o in opties)
    uit = []
    for r in records:
        x = tok.encode(
            chat.replace("{bericht}", r["onderwerp"] + "\n" + r["mail"]),
            add_special_tokens=False,
        )
        if training:
            y = opties[NAMEN.index(r["afdeling"])]
            if len(x) > 509:
                raise ValueError(r["id"])
            uit.append((x + y + [tok.eos_token_id], len(x)))
        else:
            uit.append(x)
    return uit


def tellen(records, antwoorden, drempel=0):
    return router.tel(records, antwoorden, drempel, handmatig=True)


def kies(records, antwoorden):
    def rang(d):
        r = tellen(records, antwoorden, d)
        a = r["aantallen"]
        return (
            r["foutpunten"],
            a.get("verkeerde_specialist", 0) + a.get("verkeerde_klantenservice", 0),
            d,
        )

    d = min(range(101), key=rang)
    return d, tellen(records, antwoorden, d)


def logits(model, tok, reeksen, kop=None):
    import mlx.core as mx
    import vergelijk as v

    ids = mx.array([tok.encode(" " + t, add_special_tokens=False)[0] for t in TERMS])
    scores = np.empty((len(reeksen), 7), dtype=np.float32)
    ms = np.empty(len(reeksen))
    for ix, x, n in v.batches(reeksen, grootte=8):
        start = time.perf_counter()
        h = model.model(x)
        laatste = h[mx.arange(len(ix)), n - 1]
        if kop is None:
            z = model.model.embed_tokens.as_linear(laatste)[:, ids]
        else:
            masker = mx.arange(x.shape[1])[None, :] < n[:, None]
            gem = (h.astype(mx.float32) * masker[:, :, None]).sum(axis=1) / n[:, None]
            z = kop(mx.concatenate([gem, laatste.astype(mx.float32)], axis=1))
        scores[list(ix)] = np.array(z.astype(mx.float32))
        ms[list(ix)] = 1000 * (time.perf_counter() - start) / len(ix)
    assert np.isfinite(scores).all()
    return scores, ms


def kies_codes(z, ms):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return [
        {"code": "ABCDEFG"[i], "score": float(r[i]), "ms": round(float(t), 4)}
        for i, r, t in zip(p.argmax(1), p, ms)
    ]


def cijfer(meting):
    basis = sum(r["verwacht"] != HAND for r in meting["resultaten"])
    return max(0.0, 10 * (basis - meting["foutpunten"]) / basis)


def koppel():
    # Gebruik de trainer uit de methodenvergelijking met de zeven nieuwe doelen.
    import vergelijk as v

    v.AFDELINGEN = CODES
    v.CODES = router.CODES
    v.encodeer = encodeer
    v.tel = tellen
    v.drempel_en_telling = kies
    v.cijfer = cijfer
    v.uitkomsten = lambda q, t, r: kies_codes(*logits(q, t, r))
    return v


def meet(args, validatie):
    v = koppel()
    if args.methode == "basis":
        q, tok, _ = v.bouw(args.model, "basis")
        q.eval()
        kop = None
    else:
        q, tok, _, _, kop = v.geladen(args)
    grenspad = args.uitvoer / "drempel.json"
    if not validatie:
        grens = json.loads(grenspad.read_text())["drempel"]
    mails = router.lees(args.validatie if validatie else "eindtest.jsonl")
    assert Counter(m["afdeling"] for m in mails) == DOEL
    reeksen = encodeer(tok, mails)
    logits(q, tok, reeksen[:8], kop)
    scores, ms = logits(q, tok, reeksen, kop)
    antwoorden = kies_codes(scores.astype(np.float64), ms)
    if validatie:
        grens, _ = kies(mails, antwoorden)
        v.schrijf_json(grenspad, {"drempel": grens})
    met = tellen(mails, antwoorden, grens)
    zonder = tellen(mails, antwoorden)
    v.schrijf_json(
        args.uitvoer / ("validatie.json" if validatie else "eindtest.json"),
        {"zonder": zonder, "met": met, "drempel": grens, "cijfer": cijfer(met)},
    )
    print(args.methode, "validatie" if validatie else "eindtest", "klaar")


def samenvatting(methode):
    info = json.loads(Path(methode, "training.json").read_text())
    print(
        f"Beste stap {info['beste_stap']} van {info['uitgevoerde_stappen']} na {info['seconden']:.0f} s training"
    )
    for versie in ("basis", methode):
        d = json.loads(Path(versie, "eindtest.json").read_text())
        a = Counter(d["met"]["aantallen"])
        goed = a["goed_specialist"] + a["goed_klantenservice"]
        fout = a["verkeerde_specialist"] + a["verkeerde_klantenservice"]
        print(f"\n{versie}  |  eerste keuze {d['zonder']['goed']}/935 goed")
        print(f"Drempel {d['drempel']}%  |  cijfer {d['cijfer']:.2f}/10")
        print(
            f"Van 1.000 mails  |  automatisch goed {goed}  |  fout {fout}  |  handmatig {1000 - goed - fout}"
        )
        print(
            f"Handmatig terecht {a['terecht_handmatig']}  |  onnodig {a['onnodig_handmatig']}"
        )


def verzoek(model, mail):
    # Ollama is een losse demonstratie. De tabellen komen uit MLX.
    system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
        f"{vraag(mail)}<|im_end|>\n<|im_start|>assistant\nTrefwoord:"
    )
    return {
        "model": model,
        "raw": True,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 1, "num_ctx": 2048},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "actie",
        choices=[
            "train",
            "valideer",
            "test",
            "exporteer",
            "resultaat",
            "verzoek",
            "mail",
        ],
    )
    p.add_argument(
        "methode", choices=["basis", "lora", "volledig", "classificatielaag"]
    )
    p.add_argument("--stappen", type=int, choices=[300, 50000], default=50000)
    p.add_argument(
        "--mail", default="Afspraak\nDe monteur komt vrijdag. Kan dat ook maandag?"
    )
    a = p.parse_args()
    args = SimpleNamespace(
        model=Path("qwen"),
        methode=a.methode,
        basisgewichten=None,
        uitvoer=Path(a.methode),
        validatie=Path("validatie.jsonl"),
        trainmails=Path("train.jsonl"),
        max_stappen=a.stappen,
    )
    args.uitvoer.mkdir(exist_ok=True)
    if a.actie == "train":
        koppel().trainen(args)
    elif a.actie in ("valideer", "test"):
        meet(args, a.actie == "valideer")
    elif a.actie == "exporteer":
        koppel().exporteren(args)
    elif a.actie == "resultaat":
        samenvatting(a.methode)
    elif a.actie == "verzoek":
        naam = Path(a.methode + ".naam").read_text().strip()
        print(json.dumps(verzoek(naam, a.mail), ensure_ascii=False))
    elif a.actie == "mail":
        v = koppel()
        if a.methode == "basis":
            model, tok, _ = v.bouw(args.model, "basis")
            model.eval()
            kop = None
        else:
            model, tok, _, _, kop = v.geladen(args)
        onderwerp, _, tekst = a.mail.partition("\n")
        reeks = encodeer(tok, [{"onderwerp": onderwerp, "mail": tekst}])
        scores, ms = logits(model, tok, reeks, kop)
        antwoord = kies_codes(scores.astype(np.float64), ms)[0]
        grens = json.loads((args.uitvoer / "drempel.json").read_text())["drempel"]
        eerste = CODES[antwoord["code"]]
        print("Eerste keuze", eerste, f"({antwoord['score']:.2%})")
        print("Bestemming", HAND if antwoord["score"] < grens / 100 else eerste)
