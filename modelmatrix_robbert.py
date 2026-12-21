"""RobBERT voor de drie varianten in de modelmatrix."""

from hashlib import sha256
from itertools import batched
import json
import random

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from modelmatrix import (
    BATCH, EPOCHS, PROMPTS, RANK, SEED,
    kalibreer, kies_kalibratie, labelindices, lineaire_scores, selecteer_lineair,
)
from proef import AFDELINGEN, MODELCATALOGUS, modelpad


class LoRALineair(nn.Module):
    def __init__(self, laag):
        super().__init__()
        self.laag = laag
        self.a = nn.Linear(laag.in_features, RANK, bias=False, device=laag.weight.device)
        self.b = nn.Linear(RANK, laag.out_features, bias=False, device=laag.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.laag(x) + 2.5 * self.b(self.a(x))


def laad_robbert(model, *, invulmodel=False):
    apparaat = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    neo = model == "robbert26"
    pad = modelpad(model, extra_bestanden=("model.py", "rotary.py") if neo else ())
    tokenizer = AutoTokenizer.from_pretrained(pad, trust_remote_code=neo)
    if invulmodel:
        netwerk = AutoModelForMaskedLM.from_pretrained(pad, trust_remote_code=neo, dtype=torch.float32)
    else:
        opties = {"trust_remote_code": True} if neo else {"add_pooling_layer": False}
        netwerk = AutoModel.from_pretrained(pad, dtype=torch.float32, **opties)
    return netwerk.to(apparaat).eval(), tokenizer, apparaat


def invoer(tokenizer, apparaat, records, prompt=None):
    teksten = [f"Onderwerp: {r['onderwerp']}\n\n{r['mail']}" for r in records]
    if prompt:
        teksten = [f"{prompt}\n\n{tekst}\n\nAfdeling: {tokenizer.mask_token}." for tekst in teksten]
    return tokenizer(teksten, padding=True, truncation=True, max_length=512 if prompt else 256,
                     return_tensors="pt").to(apparaat)


def kenmerken(encoder, batch):
    output = encoder(**batch).last_hidden_state
    masker = batch.attention_mask.unsqueeze(-1)
    gemiddelde = (output * masker).sum(dim=1) / masker.sum(dim=1)
    return torch.cat((gemiddelde, output[:, 0]), dim=-1)


def voeg_lora_toe(encoder, model):
    encoder.requires_grad_(False)
    if model == "robbert26":
        laag = encoder.transformer_encoder[-1]
        laag.qkv = LoRALineair(laag.qkv)
    else:
        aandacht = encoder.encoder.layer[-1].attention.self
        aandacht.query = LoRALineair(aandacht.query)
        aandacht.value = LoRALineair(aandacht.value)


def trainbare_parameters(encoder, classifier):
    parameters = {f"encoder.{naam}": p for naam, p in encoder.named_parameters() if p.requires_grad}
    return parameters | {f"classifier.{naam}": p for naam, p in classifier.named_parameters()}


def laad_gewichten(parameters, gewichten):
    if parameters.keys() != gewichten.keys():
        raise ValueError("Het checkpoint hoort bij een andere modelopbouw.")
    with torch.no_grad():
        for naam, parameter in parameters.items():
            gewicht = gewichten[naam]
            if parameter.shape != gewicht.shape:
                raise ValueError(f"Ongeldige afmetingen van {naam} in het checkpoint.")
            parameter.copy_(gewicht)


def laad_router(model, map_):
    checkpoint = map_ / "robbert-lora.pt"
    resultaatpad = map_ / "lora.json"
    if not checkpoint.is_file() or not resultaatpad.is_file():
        raise ValueError("Train eerst met modelmatrix.py --model " + model + " --variant lora.")
    resultaat = json.loads(resultaatpad.read_text(encoding="utf-8"))
    bron, revisie = MODELCATALOGUS[model]
    if (resultaat["model"], resultaat["variant"]) != (model, "lora") or (
        resultaat["instellingen"]["bron"], resultaat["instellingen"]["revisie"]
    ) != (bron, revisie):
        raise ValueError("De drempel hoort bij een andere modelrevisie of proef.")
    verwacht = resultaat["instellingen"].get("checkpoint_sha256")
    if verwacht and sha256(checkpoint.read_bytes()).hexdigest() != verwacht:
        raise ValueError("Het checkpoint hoort bij een andere drempelmeting. Herhaal de LoRA-proef.")
    staat = torch.load(checkpoint, weights_only=True, map_location="cpu")
    encoder, tokenizer, apparaat = laad_robbert(model)
    voeg_lora_toe(encoder, model)
    centrum, schaal = staat["centrum"].to(apparaat), staat["schaal"].to(apparaat)
    classifier = nn.Linear(len(centrum), len(AFDELINGEN), device=apparaat).eval()
    laad_gewichten(trainbare_parameters(encoder, classifier), staat["gewichten"])

    def scores(records):
        with torch.inference_mode():
            batch = invoer(tokenizer, apparaat, records)
            return classifier((kenmerken(encoder, batch) - centrum) / schaal).cpu().numpy()

    return scores, resultaat["beleid"]


def bouw(model, variant, map_, training, validatie):
    torch.manual_seed(SEED)
    netwerk, tokenizer, apparaat = laad_robbert(model, invulmodel=variant == "prompt")
    neo = model == "robbert26"
    naam, revisie = MODELCATALOGUS[model]
    uitleg = {"bron": naam, "revisie": revisie, "precisie": "float32", "apparaat": apparaat.type}

    if variant == "prompt":
        encoder, hoofd = (netwerk.model, netwerk.decoder) if neo else (netwerk.roberta, netwerk.lm_head)
        labels = ("klantenservice", "reparatie", "planning", "nazorg", "onderdelen", "facturatie")
        soorten = {"letter": tuple("ABCDEF"), "woord": labels}
        kandidaten = {}
        for soort, woorden in soorten.items():
            tokenlijsten = [tokenizer.encode(f" {woord}", add_special_tokens=False) for woord in woorden]
            if any(len(tokens) != 1 for tokens in tokenlijsten):
                raise ValueError(f"{naam} ondersteunt niet alle antwoordtokens voor {soort}.")
            code_ids = [tokens[0] for tokens in tokenlijsten]
            for naam_prompt, inhoud in PROMPTS.items():
                if soort == "woord":
                    inhoud = inhoud.replace("Antwoord met één letter.", "Vul de afdelingsnaam in.")
                    inhoud = inhoud.replace("Antwoord alleen met de letter.", "Vul alleen de afdelingsnaam in.")
                    for letter, woord in zip("ABCDEF", labels, strict=True):
                        inhoud = inhoud.replace(f"\n{letter} ", f"\n{woord}: ")
                        inhoud = inhoud.replace(f"? {letter}.", f"? {woord}.").replace(f"naar {letter}.", f"naar {woord}.")
                kandidaten[f"{soort}-{naam_prompt}"] = inhoud, code_ids

        def scores(records, kandidaat):
            uitkomsten = []
            prompt, code_ids = kandidaten[kandidaat]
            with torch.inference_mode():
                for groep in batched(records, 12):
                    batch = invoer(tokenizer, apparaat, groep, prompt)
                    masker = batch.input_ids == tokenizer.mask_token_id
                    if not torch.all(masker.sum(dim=1) == 1):
                        raise ValueError("Elke invulzin moet precies één masker bevatten.")
                    verborgen = encoder(**batch).last_hidden_state
                    uitkomsten.append(hoofd(verborgen[masker])[:, code_ids].cpu().numpy())
            return np.concatenate(uitkomsten)

        gekozen, beleid = kies_kalibratie({p: scores(validatie, p) for p in kandidaten}, validatie)
        return lambda r: scores(r, gekozen), beleid, uitleg | {"prompt": gekozen, "methode": "invulzin"}

    encoder = netwerk

    def kenmerkmatrix(records):
        with torch.inference_mode():
            return np.concatenate([kenmerken(encoder, invoer(tokenizer, apparaat, groep)).cpu().numpy()
                                   for groep in batched(records, 24)])

    cache = map_ / "robbert-fp32-kenmerken.npz"
    if cache.exists():
        with np.load(cache) as bestand:
            x, val = bestand["train"], bestand["validatie"]
    else:
        x, val = kenmerkmatrix(training), kenmerkmatrix(validatie)
        np.savez(cache, train=x, validatie=val)

    kop, sterkte, beleid = selecteer_lineair(x, labelindices(training), val, validatie)
    if variant == "classificatielaag":
        return lambda r: lineaire_scores(kenmerkmatrix(r), kop), beleid, uitleg | {"ridge": sterkte}

    voeg_lora_toe(encoder, model)
    centrum, schaal, gewichten, bias = [torch.as_tensor(a, device=apparaat) for a in kop]
    classifier = nn.Linear(len(centrum), len(bias), device=apparaat)
    with torch.no_grad():
        classifier.weight.copy_(gewichten.T)
        classifier.bias.copy_(bias)
    trainbaar = trainbare_parameters(encoder, classifier)
    optimizer = torch.optim.AdamW(trainbaar.values(), lr=0.00015)

    def genormaliseerde_kenmerken(groep):
        batch = invoer(tokenizer, apparaat, groep)
        return (kenmerken(encoder, batch) - centrum) / schaal

    def scores(records):
        with torch.inference_mode():
            return np.concatenate([classifier(genormaliseerde_kenmerken(groep)).cpu().numpy()
                                   for groep in batched(records, 24)])

    generator = random.Random(SEED)
    records = list(training)
    beste = None
    checkpoints = []
    for epoch in range(1, EPOCHS + 1):
        generator.shuffle(records)
        for groep in batched(records, BATCH):
            labels = torch.as_tensor(labelindices(groep), device=apparaat)
            logits = classifier(genormaliseerde_kenmerken(groep))
            verlies = nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            verlies.backward()
            optimizer.step()
        beleid = kalibreer(scores(validatie), validatie)
        kosten = beleid["validatie"]["kwaliteit_foutpunten_per_100"]
        checkpoints.append({"epoch": epoch, "validatie": kosten})
        print(f"Epoch {epoch}: {kosten} foutpunten/100 op validatie", flush=True)
        if beste is None or kosten < beste[0]:
            beste = kosten, epoch, beleid, {naam: p.detach().cpu().clone() for naam, p in trainbaar.items()}
    _, epoch, beleid, gewichten = beste
    laad_gewichten(trainbaar, gewichten)
    checkpoint = map_ / "robbert-lora.pt"
    tijdelijk = checkpoint.with_suffix(".tmp")
    torch.save({"gewichten": gewichten, "centrum": centrum.cpu(), "schaal": schaal.cpu()}, tijdelijk)
    tijdelijk.replace(checkpoint)
    return scores, beleid, uitleg | {
        "rank": RANK, "epoch": epoch, "checkpoints": checkpoints,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
