"""RobBERT voor de drie varianten in de modelmatrix."""

from itertools import batched
import random

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from modelmatrix import (
    BATCH, EPOCHS, PROMPTS, RANK, SEED,
    kalibreer, kies_kalibratie, labelindices, lineaire_scores, selecteer_lineair,
)
from proef import MODELCATALOGUS, modelpad


class LoRALineair(nn.Module):
    def __init__(self, laag):
        super().__init__()
        self.laag = laag
        self.a = nn.Linear(laag.in_features, RANK, bias=False, device=laag.weight.device)
        self.b = nn.Linear(RANK, laag.out_features, bias=False, device=laag.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.laag(x) + 2.5 * self.b(self.a(x))


def bouw(model, variant, map_, training, validatie):
    torch.manual_seed(SEED)
    apparaat = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    neo = model == "robbert26"
    pad = modelpad(model, extra_bestanden=("model.py", "rotary.py") if neo else ())
    tokenizer = AutoTokenizer.from_pretrained(pad, trust_remote_code=neo)
    naam, revisie = MODELCATALOGUS[model]
    uitleg = {"bron": naam, "revisie": revisie, "precisie": "float32", "apparaat": apparaat.type}

    def invoer(records, prompt=None):
        teksten = [f"Onderwerp: {r['onderwerp']}\n\n{r['mail']}" for r in records]
        if prompt:
            teksten = [f"{prompt}\n\n{tekst}\n\nAfdeling: {tokenizer.mask_token}." for tekst in teksten]
        return tokenizer(teksten, padding=True, truncation=True, max_length=512 if prompt else 256,
                         return_tensors="pt").to(apparaat)

    if variant == "prompt":
        model_ = AutoModelForMaskedLM.from_pretrained(pad, trust_remote_code=neo, dtype=torch.float32).to(apparaat).eval()
        encoder, hoofd = (model_.model, model_.decoder) if neo else (model_.roberta, model_.lm_head)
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
                    batch = invoer(groep, prompt)
                    masker = batch.input_ids == tokenizer.mask_token_id
                    if not torch.all(masker.sum(dim=1) == 1):
                        raise ValueError("Elke invulzin moet precies één masker bevatten.")
                    verborgen = encoder(**batch).last_hidden_state
                    uitkomsten.append(hoofd(verborgen[masker])[:, code_ids].cpu().numpy())
            return np.concatenate(uitkomsten)

        gekozen, beleid = kies_kalibratie({p: scores(validatie, p) for p in kandidaten}, validatie)
        return lambda r: scores(r, gekozen), beleid, uitleg | {"prompt": gekozen, "methode": "invulzin"}

    opties = {"trust_remote_code": True} if neo else {"add_pooling_layer": False}
    encoder = AutoModel.from_pretrained(pad, dtype=torch.float32, **opties).to(apparaat).eval()

    def kenmerken(batch):
        output = encoder(**batch).last_hidden_state
        masker = batch.attention_mask.unsqueeze(-1)
        gemiddelde = (output * masker).sum(dim=1) / masker.sum(dim=1)
        return torch.cat((gemiddelde, output[:, 0]), dim=-1)

    def kenmerkmatrix(records):
        with torch.inference_mode():
            return np.concatenate([kenmerken(invoer(groep)).cpu().numpy() for groep in batched(records, 24)])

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

    encoder.requires_grad_(False)
    if neo:
        laag = encoder.transformer_encoder[-1]
        laag.qkv = LoRALineair(laag.qkv)
    else:
        aandacht = encoder.encoder.layer[-1].attention.self
        aandacht.query = LoRALineair(aandacht.query)
        aandacht.value = LoRALineair(aandacht.value)
    centrum, schaal, gewichten, bias = [torch.as_tensor(a, device=apparaat) for a in kop]
    classifier = nn.Linear(len(centrum), len(bias), device=apparaat)
    with torch.no_grad():
        classifier.weight.copy_(gewichten.T)
        classifier.bias.copy_(bias)
    trainbaar = {f"encoder.{naam}": p for naam, p in encoder.named_parameters() if p.requires_grad}
    trainbaar |= {f"classifier.{naam}": p for naam, p in classifier.named_parameters()}
    optimizer = torch.optim.AdamW(trainbaar.values(), lr=0.00015)

    def scores(records):
        with torch.inference_mode():
            return np.concatenate([classifier((kenmerken(invoer(groep)) - centrum) / schaal).cpu().numpy()
                                   for groep in batched(records, 24)])

    generator = random.Random(SEED)
    records = list(training)
    beste = None
    checkpoints = []
    for epoch in range(1, EPOCHS + 1):
        generator.shuffle(records)
        for groep in batched(records, BATCH):
            labels = torch.as_tensor(labelindices(groep), device=apparaat)
            logits = classifier((kenmerken(invoer(groep)) - centrum) / schaal)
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
    with torch.no_grad():
        for naam, parameter in trainbaar.items():
            parameter.copy_(gewichten[naam])
    torch.save({"gewichten": gewichten, "centrum": centrum.cpu(), "schaal": schaal.cpu()}, map_ / "robbert-lora.pt")
    return scores, beleid, uitleg | {"rank": RANK, "epoch": epoch, "checkpoints": checkpoints}
