"""Verken twee meertalige modellen zonder training of toegang tot de hertoets."""

import argparse
from itertools import batched
import json

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load

from proef import AFDELINGEN, MODELLEN, WORK, invoer, lees, voorbeelden
from routeverbetering import CODES, PREFIX, prefix_met_voorbeelden

KANDIDATEN = {
    "qwen25": MODELLEN["qwen"],
    "qwen35": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "eurollm": ("utter-project/EuroLLM-1.7B-Instruct-2512", "e8faa77eb3c5e3a24e7de936cac9debd591e52f4"),
}


def prompt_tokens(tokenizer, dialoog):
    return tokenizer.apply_chat_template(
        dialoog, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=KANDIDATEN, required=True)
    args = parser.parse_args()
    naam, revisie = KANDIDATEN[args.model]
    pad = snapshot_download(
        naam, revision=revisie, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
    )
    netwerk, tokenizer = load(pad)
    if args.model == "qwen35":
        netwerk = netwerk.language_model
    laag = netwerk.model.embed_tokens if netwerk.args.tie_word_embeddings else netwerk.lm_head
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
    gewicht = laag.weight[mx.array(indices)]
    resultaten = {}
    for variant, prefix in (
        ("instructie", PREFIX),
        ("zes_voorbeelden", prefix_met_voorbeelden(PREFIX, voorbeelden())),
    ):
        labels = []
        for groep in batched(data, 12):
            tokens = [prompt_tokens(tokenizer, [*prefix, invoer(mail)]) for mail in groep]
            breedte = max(map(len, tokens))
            batch = mx.array([t + [0] * (breedte - len(t)) for t in tokens])
            eindposities = mx.array([len(t) - 1 for t in tokens])
            verborgen = netwerk.model(batch)[mx.arange(len(tokens)), eindposities, :]
            labels.extend(AFDELINGEN[i] for i in mx.argmax(verborgen @ gewicht.T, axis=-1).tolist())
        juist = sum(p == mail["afdeling"] for p, mail in zip(labels, data, strict=True))
        resultaten[variant] = {
            "juist": juist, "totaal": len(data),
            "resultaten": [
                {"id": mail["id"], "voorspeld": afdeling}
                for mail, afdeling in zip(data, labels, strict=True)
            ],
        }
        print(f"{naam} {variant}: {juist}/{len(data)} juist", flush=True)
    uitvoer = WORK / "verbetering" / f"modelpilot-{args.model}.json"
    uitvoer.parent.mkdir(parents=True, exist_ok=True)
    uitvoer.write_text(json.dumps({"model": naam, "revisie": revisie, "validatie": resultaten},
                                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
