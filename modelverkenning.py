"""Verken generatieve modellen lokaal, met een vaste validatieproef."""

import argparse
from itertools import batched
import json

import mlx.core as mx
from mlx_lm import load

from proef import AFDELINGEN, MODELCATALOGUS, WORK, invoer, lees, modelpad, voorbeelden
from routeverbetering import CODES, PREFIX, prefix_met_voorbeelden
from taalproef import ENGLISH_PREFIX, lees_paren, mails

KANDIDATEN = {model: model for model in ("qwen35", "eurollm", "qwen35-2b", "schaapje")} | {"qwen25": "qwen"}


def prompt_tokens(tokenizer, dialoog):
    return tokenizer.apply_chat_template(
        dialoog, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    )


def labelscores(netwerk, tokens, indices):
    """Geef de logits voor de zes antwoordtokens op de laatste invoerpositie."""
    laag = netwerk.model.embed_tokens if netwerk.args.tie_word_embeddings else netwerk.lm_head
    gewicht = laag.weight[mx.array(indices)]
    scores = []
    for groep in batched(tokens, 12):
        breedte = max(map(len, groep))
        batch = mx.array([t + [0] * (breedte - len(t)) for t in groep])
        eindposities = mx.array([len(t) - 1 for t in groep])
        verborgen = netwerk.model(batch)[mx.arange(len(groep)), eindposities, :]
        scores.extend((verborgen @ gewicht.T).astype(mx.float32).tolist())
    return scores


def meet(netwerk, tokenizer, indices, prefix, data):
    tokens = [prompt_tokens(tokenizer, [*prefix, invoer(mail)]) for mail in data]
    labels = [AFDELINGEN[max(range(len(scores)), key=scores.__getitem__)]
              for scores in labelscores(netwerk, tokens, indices)]
    return {
        "juist": sum(p == mail["afdeling"] for p, mail in zip(labels, data, strict=True)),
        "totaal": len(data),
        "resultaten": [
            {"id": mail["id"], "voorspeld": afdeling}
            for mail, afdeling in zip(data, labels, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=KANDIDATEN, required=True)
    parser.add_argument("--taalparen", action="store_true", help="Toets de vooraf gekozen validatievariant op de 72 taalparen")
    args = parser.parse_args()
    kandidaat = KANDIDATEN[args.model]
    naam, revisie = MODELCATALOGUS[kandidaat]
    netwerk, tokenizer = load(modelpad(kandidaat))
    if netwerk.model_type == "qwen3_5":
        netwerk = netwerk.language_model
    data = lees("validatie")
    testdialoog = [*PREFIX, invoer(data[0])]
    voorvoegsel = prompt_tokens(tokenizer, testdialoog)
    tekst = tokenizer.apply_chat_template(
        testdialoog, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    indices = []
    for code in CODES.values():
        compleet = tokenizer.encode(tekst + code, add_special_tokens=False)
        if compleet[:-1] != voorvoegsel:
            raise ValueError(f"{code!r} is geen enkel los antwoordtoken voor {naam}")
        indices.append(compleet[-1])
    if len(set(indices)) != len(CODES):
        raise ValueError(f"{naam} heeft overlappende antwoordtokens")
    resultaten = {}
    vaste_voorbeelden = voorbeelden()
    for variant, prefix in (
        ("instructie", PREFIX),
        ("zes_voorbeelden", prefix_met_voorbeelden(PREFIX, vaste_voorbeelden)),
    ):
        score = meet(netwerk, tokenizer, indices, prefix, data)
        resultaten[variant] = score
        print(f"{naam} {variant}: {score['juist']}/{score['totaal']} juist", flush=True)
    rapport = {"model": naam, "revisie": revisie, "validatie": resultaten}
    if args.taalparen:
        geselecteerd = max(resultaten, key=lambda variant: resultaten[variant]["juist"])
        vaste_voorbeelden = vaste_voorbeelden if geselecteerd == "zes_voorbeelden" else []
        paren = lees_paren()
        rapport["geselecteerd"] = geselecteerd
        rapport["taalproef"] = {}
        for taal, basis in (("nl", PREFIX), ("en", ENGLISH_PREFIX)):
            prefix = prefix_met_voorbeelden(basis, vaste_voorbeelden)
            score = meet(netwerk, tokenizer, indices, prefix, mails(paren, taal))
            rapport["taalproef"][taal] = score
            print(f"{naam} {geselecteerd} {taal}: {score['juist']}/{score['totaal']} juist", flush=True)
    uitvoer = WORK / "verbetering" / f"modelpilot-{args.model}.json"
    uitvoer.parent.mkdir(parents=True, exist_ok=True)
    uitvoer.write_text(json.dumps(rapport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
