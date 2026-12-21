"""Leer zes korte routecodes met LoRA en kies tussen de zes antwoordtokens."""

import argparse
from itertools import batched
import json
import time
from types import SimpleNamespace

from grensmails import contrastmails
from proef import AFDELINGEN, MODELLEN, WORK, bewaar, invoer, lees, modelpad, tokenize
from proef import evalueer as evalueer_oude_adapter
from voorbeeldzoeker import RAG_VARIANTEN, Voorbeeldzoeker

CODES = dict(zip(AFDELINGEN, "ABCDEF", strict=True))
PROMPT = """Kies de eerstvolgende actie bij de klantmail. Antwoord met één letter.
A Klantenservice: algemene info of doorvragen bij onduidelijkheid of twee losstaande verzoeken.
B Nieuwe reparaties: nieuw bezoek aanvragen om een defect te verhelpen.
C Planning: een al geboekt bezoek afstemmen, wijzigen of annuleren.
D Nazorg: eerder reparatiewerk opnieuw beoordelen.
E Onderdelen: specifiek los onderdeel zoeken, bestellen, omruilen of navragen.
F Facturatie: een bestaande nota, betaling of terugbetaling behandelen."""
ROUTE_UITLEG = """
Lees in de nieuwste mail vooral wat de klant wil dat wij doen. Oude citaten en
genoemde defecten zijn achtergrond.
- Al een bezoek geboekt en wil de klant iets met datum, tijd, annulering of toegang? C.
- Heeft ons eerdere herstel niet geholpen en moet het werk opnieuw bekeken worden? D.
- Wil de klant voor dit defect voor het eerst dat we komen kijken of herstellen? B.
- Vraagt de klant om een los onderdeel te leveren of een onderdelenzending na te gaan? E.
  Alleen de naam van een onderdeel noemen is geen bestelling.
- Gaat de vraag over een concrete nota, een betaling of een terugbetaling? F.
  Algemene tarieven en voorwaarden gaan naar A.
- Ontbreekt de klantvraag of zijn er twee losse vragen zonder hoofdzaak? A."""
JSON_UITLEG = ROUTE_UITLEG
for afdeling, code in CODES.items():
    JSON_UITLEG = JSON_UITLEG.replace(f"? {code}.", f"? {afdeling}.").replace(f"naar {code}.", f"naar {afdeling}.")
PROMPTS = {"kort": PROMPT, "uitgebreid": PROMPT + ROUTE_UITLEG + "\nAntwoord alleen met de letter."}
PREFIX = [{"role": "system", "content": PROMPT}]
BATCH = 8
STAPPEN = 425
MEETGROEP = 16


def adaptermap(model):
    return WORK / model / "keuze-adapter"


def training_bestanden():
    map_ = WORK / "keuze-data"
    map_.mkdir(parents=True, exist_ok=True)
    trein = lees("train") + contrastmails()
    for bestandsnaam, records in (("train", trein), ("valid", lees("validatie"))):
        with (map_ / f"{bestandsnaam}.jsonl").open("w", encoding="utf-8") as bestand:
            for record in records:
                antwoord = {"role": "assistant", "content": CODES[record["afdeling"]]}
                gesprek = [*PREFIX, invoer(record), antwoord]
                bestand.write(json.dumps({"messages": gesprek}, ensure_ascii=False) + "\n")
    return map_, len(trein)


def train(model, stappen):
    import mlx.core as mx
    from mlx_lm.lora import CONFIG_DEFAULTS, run

    map_, aantal = training_bestanden()
    configuratie = CONFIG_DEFAULTS | {
        "model": modelpad(model), "train": True, "data": str(map_),
        "mask_prompt": True, "seed": 42, "num_layers": 4,
        "batch_size": BATCH, "max_seq_length": 512, "learning_rate": 0.0001,
        "iters": stappen, "steps_per_eval": 125, "save_every": 125,
        "adapter_path": str(adaptermap(model)),
    }
    mx.reset_peak_memory()
    start = time.perf_counter()
    run(SimpleNamespace(**configuratie))
    bewaar(model, "keuze-training", {
        "stappen": stappen, "batchgrootte": BATCH, "trainingsmails": aantal,
        "trainingsduur_seconden": round(time.perf_counter() - start, 2),
        "mlx_piek_bytes": mx.get_peak_memory(),
    })


def code_tokens(tokenizer):
    voorbeeld = {"onderwerp": "Vraag", "mail": "Hoe werkt dit?"}
    prefix = tokenize(tokenizer, PREFIX, voorbeeld)
    tokens = []
    for code in CODES.values():
        compleet = tokenizer.apply_chat_template(
            [*PREFIX, invoer(voorbeeld), {"role": "assistant", "content": code}],
            tokenize=True, return_dict=False, add_generation_prompt=False, enable_thinking=False,
        )
        code_ids = tokenizer.encode(code, add_special_tokens=False)
        if len(code_ids) != 1 or compleet[:len(prefix) + 1] != prefix + code_ids:
            raise ValueError(f"{code!r} is geen apart antwoordtoken bij dit chattemplate")
        tokens.extend(code_ids)
    if len(set(tokens)) != len(CODES):
        raise ValueError("De routecodes hebben geen unieke tokens")
    return tokens


def voorspellingen(netwerk, tokenizer, records, codes, prefixes):
    import mlx.core as mx

    invoertokens = [tokenize(tokenizer, prefix, record) for record, prefix in zip(records, prefixes, strict=True)]
    lengte = max(map(len, invoertokens))
    einde = mx.array([len(tokens) - 1 for tokens in invoertokens])
    invoerbatch = mx.array([tokens + [0] * (lengte - len(tokens)) for tokens in invoertokens])
    taalmodel = netwerk.language_model if netwerk.model_type == "qwen3_5" else netwerk
    eindposities = taalmodel.model(invoerbatch)[mx.arange(len(records)), einde, :]
    uitvoerlaag = taalmodel.model.embed_tokens if taalmodel.args.tie_word_embeddings else taalmodel.lm_head
    scores = eindposities @ uitvoerlaag.weight[mx.array(codes)].T
    return [AFDELINGEN[index] for index in mx.argmax(scores, axis=-1).tolist()]


def prefix_met_voorbeelden(prefix, gevonden):
    dialoog = list(prefix)
    for record in gevonden:
        dialoog.extend((invoer(record), {"role": "assistant", "content": CODES[record["afdeling"]]}))
    return dialoog


def evalueer(model, split, stap, variant, prompt, rag):
    import mlx.core as mx
    from mlx_lm import load

    pad = modelpad(model)
    map_ = adaptermap(model)
    adapter = str(map_) if variant == "adapter" else None
    mx.reset_peak_memory()
    netwerk, tokenizer = load(pad, adapter_path=adapter)
    if stap is not None:
        netwerk.load_weights(str(map_ / f"{stap:07}_adapters.safetensors"), strict=False)
    codes = code_tokens(tokenizer)
    records = lees(split)
    prefix = [{"role": "system", "content": PROMPTS[prompt]}]

    zoeker = Voorbeeldzoeker() if rag else None
    voorspelling = []
    voorbeeld_ids = []
    start = time.perf_counter()
    for groep in batched(records, MEETGROEP):
        gevonden = [zoeker.zoek(record, rag) if zoeker else [] for record in groep]
        prefixes = [prefix_met_voorbeelden(prefix, voorbeelden) for voorbeelden in gevonden]
        voorspelling.extend(voorspellingen(netwerk, tokenizer, groep, codes, prefixes))
        voorbeeld_ids.extend([[voorbeeld["id"] for voorbeeld in voorbeelden] for voorbeelden in gevonden])
    duur = time.perf_counter() - start
    labels = [record["afdeling"] for record in records]
    juist = sum(p == l for p, l in zip(voorspelling, labels, strict=True))
    per_afdeling = {
        label: {
            "totaal": labels.count(label),
            "juist": sum(p == l == label for p, l in zip(voorspelling, labels, strict=True)),
        }
        for label in AFDELINGEN
    }
    naam = f"{split}-keuze-{variant}-{stap}" if stap is not None else f"{split}-keuze-{variant}"
    if prompt != "kort":
        naam += f"-{prompt}"
    if rag:
        naam += f"-rag-{rag}"
    bewaar(model, naam, {
        "set": split, "variant": variant, "stap": stap, "prompt": prompt, "rag": rag, "juist": juist,
        "totaal": len(records), "per_afdeling": per_afdeling,
        "mails_per_seconde": round(len(records) / duur, 3), "mlx_piek_bytes": mx.get_peak_memory(),
        "resultaten": [
            {"id": record["id"], "voorspeld": afdeling, "opgehaalde_ids": ids}
            for record, afdeling, ids in zip(records, voorspelling, voorbeeld_ids, strict=True)
        ],
    })
    print(f"{model} {naam}: {juist}/{len(records)} juist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", "basis", "adapter", "oude-prompt"))
    parser.add_argument("--model", choices=(*MODELLEN, "qwen35"), required=True)
    parser.add_argument("--set", choices=("validatie", "hertoets"), default="validatie")
    parser.add_argument("--prompt", choices=PROMPTS, default="kort")
    parser.add_argument("--rag", choices=RAG_VARIANTEN)
    parser.add_argument("--stappen", type=int, choices=(250, STAPPEN), help="Aantal updates voor train")
    parser.add_argument("--stap", type=int, choices=(125, 250, 375))
    args = parser.parse_args()
    if args.stap is not None and args.actie != "adapter":
        parser.error("--stap hoort bij adapter")
    if args.stappen is not None and args.actie != "train":
        parser.error("--stappen hoort bij train")
    if args.rag and args.actie not in ("basis", "adapter"):
        parser.error("--rag hoort bij basis of adapter")
    if args.actie == "train":
        train(args.model, args.stappen or STAPPEN)
    elif args.actie == "oude-prompt":
        evalueer_oude_adapter(args.model, "adapter", args.set, JSON_UITLEG)
    else:
        evalueer(args.model, args.set, args.stap, args.actie, args.prompt, args.rag)


if __name__ == "__main__":
    main()
