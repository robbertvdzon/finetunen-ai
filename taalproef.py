"""Vergelijk lokale modellen op dezelfde nieuwe Nederlands-Engelse mailparen."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import batched
from statistics import median, quantiles
import time

from proef import AFDELINGEN, DATA, bewaar, lees, modelpad
from routeverbetering import PREFIX, adaptermap, code_tokens, voorspellingen

ENGLISH_PREFIX = [{
    "role": "system",
    "content": """Choose the next action requested in a customer email. Answer with a single letter.
A Customer service: general information or clarification if the request is unclear or contains two unrelated requests.
B New repairs: arrange a new visit to resolve a fault.
C Scheduling: coordinate, change or cancel an existing booking.
D Aftercare: review previously completed repair work.
E Parts: find, order, exchange or enquire about a specific spare part.
F Billing: handle an existing invoice, payment or refund.""",
}]
CONDITIES = {
    "nl-mail_nl-prompt": ("nl", PREFIX),
    "en-mail_nl-prompt": ("en", PREFIX),
    "en-mail_en-prompt": ("en", ENGLISH_PREFIX),
}
MODELLEN = ("qwen", "qwen35", "smol360")
PAAR_PAD = DATA / "taalproef.tsv"


def lees_paren():
    with PAAR_PAD.open(encoding="utf-8", newline="") as bestand:
        paren = list(csv.DictReader(bestand, delimiter="\t"))
    aantallen = Counter(paar["afdeling"] for paar in paren)
    if len(paren) != len({paar["id"] for paar in paren}) or aantallen != dict.fromkeys(AFDELINGEN, 12):
        raise ValueError("Verwacht 72 unieke scenario's, gelijk verdeeld over zes afdelingen")
    return paren


def mails(paren, taal):
    return [
        {"id": paar["id"], "onderwerp": paar[f"onderwerp_{taal}"],
         "mail": paar[f"mail_{taal}"], "afdeling": paar["afdeling"]}
        for paar in paren
    ]


def meet(netwerk, tokenizer, codes, records, prefix):
    uitkomsten = []
    for groep in batched(records, 16):
        uitkomsten.extend(voorspellingen(netwerk, tokenizer, groep, codes, [prefix] * len(groep)))
    rijen = [
        {"id": mail["id"], "verwacht": mail["afdeling"], "voorspeld": afdeling}
        for mail, afdeling in zip(records, uitkomsten, strict=True)
    ]
    return {
        "juist": sum(rij["verwacht"] == rij["voorspeld"] for rij in rijen),
        "totaal": len(rijen), "resultaten": rijen,
    }


def meet_latentie(netwerk, tokenizer, codes, paren):
    groepen = {
        afdeling: [paar for paar in paren if paar["afdeling"] == afdeling]
        for afdeling in AFDELINGEN
    }
    steekproef = [groep[i] for i in range(1, 4) for groep in groepen.values()]
    # Werk in afwisselende taalvolgorde om opwarmen niet aan één taal toe te schrijven.
    if len(steekproef) != 18:
        raise ValueError("Verwacht 18 gematchte metingen per taal")
    resultaten = {"nl": [], "en": []}
    for taal, prefix in (("nl", PREFIX), ("en", ENGLISH_PREFIX)):
        opwarming = mails([paren[0]], taal)
        voorspellingen(netwerk, tokenizer, opwarming, codes, [prefix])
    for i, paar in enumerate(steekproef):
        volgorde = (("nl", PREFIX), ("en", ENGLISH_PREFIX))
        if i % 2:
            volgorde = volgorde[::-1]
        for taal, prefix in volgorde:
            record = mails([paar], taal)
            start = time.perf_counter()
            voorspellingen(netwerk, tokenizer, record, codes, [prefix])
            duur = (time.perf_counter() - start) * 1000
            resultaten[taal].append({"id": paar["id"], "duur_ms": round(duur, 2)})
    return {
        taal: {
            "p50_ms": round(median(waarden), 2),
            "p90_ms": round(quantiles(waarden, n=10, method="inclusive")[8], 2),
            "resultaten": resultaten[taal],
        }
        for taal, waarden in (
            (taal, [meting["duur_ms"] for meting in metingen])
            for taal, metingen in resultaten.items()
        )
    }


def main():
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELLEN, required=True)
    parser.add_argument("--variant", choices=("basis", "adapter"), required=True)
    args = parser.parse_args()
    paren = lees_paren()
    pad = modelpad(args.model)
    adapter = adaptermap(args.model) if args.variant == "adapter" else None
    mx.reset_peak_memory()
    netwerk, tokenizer = load(pad, adapter_path=str(adapter) if adapter else None)
    codes = code_tokens(tokenizer)
    latentie = meet_latentie(netwerk, tokenizer, codes, paren) if adapter else None
    piek_enkel = mx.get_peak_memory() if latentie else None
    validatie = meet(netwerk, tokenizer, codes, lees("validatie"), PREFIX)
    print(f"{args.model} {args.variant} validatie: {validatie['juist']}/{validatie['totaal']}", flush=True)

    scores = {}
    for conditie, (taal, prefix) in CONDITIES.items():
        score = meet(netwerk, tokenizer, codes, mails(paren, taal), prefix)
        scores[conditie] = score
        print(f"{args.model} {args.variant} {conditie}: {score['juist']}/{score['totaal']}", flush=True)
    bewaar(args.model, f"taalproef-{args.variant}", {
        "variant": args.variant, "trainingstaal": "nl" if adapter else None,
        "taalproef_sha256": hashlib.sha256(PAAR_PAD.read_bytes()).hexdigest(),
        "validatie": validatie, "taalproef": scores, "latentie": latentie,
        "mlx_piek_enkele_mail_bytes": piek_enkel,
    })


if __name__ == "__main__":
    main()
