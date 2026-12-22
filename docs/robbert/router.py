"""Train RobBERT met LoRA en gebruik het opgeslagen checkpoint."""

import argparse
from itertools import batched
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

MODEL = "DTAI-KULeuven/robbert-2023-dutch-base"
REVISIE = "1164b2df6d3ceb1735900c839da8de9bad1a99f9"
AFDELINGEN = (
    "klantenservice", "nieuwe_reparaties", "planning",
    "nazorg", "onderdelen", "facturatie",
)
CHECKPOINT = Path("adapter.pt")
APPARAAT = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class LoRALaag(nn.Module):
    def __init__(self, origineel):
        super().__init__()
        self.origineel = origineel
        self.a = nn.Linear(origineel.in_features, 8, bias=False, device=APPARAAT)
        self.b = nn.Linear(8, origineel.out_features, bias=False, device=APPARAAT)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.origineel(x) + 2.5 * self.b(self.a(x))


def laad_basis():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISIE)
    encoder = AutoModel.from_pretrained(
        MODEL, revision=REVISIE, add_pooling_layer=False, dtype=torch.float32,
    ).to(APPARAAT).eval()
    encoder.requires_grad_(False)
    return tokenizer, encoder


def voeg_lora_toe(encoder):
    aandacht = encoder.encoder.layer[-1].attention.self
    aandacht.query = LoRALaag(aandacht.query)
    aandacht.value = LoRALaag(aandacht.value)


def kenmerken(tokenizer, encoder, mails):
    tekst = [f"Onderwerp: {mail['onderwerp']}\n\n{mail['mail']}" for mail in mails]
    batch = tokenizer(tekst, padding=True, truncation=True, max_length=256,
                      return_tensors="pt").to(APPARAAT)
    tokens = encoder(**batch).last_hidden_state
    masker = batch.attention_mask.unsqueeze(-1)
    gemiddelde = (tokens * masker).sum(dim=1) / masker.sum(dim=1)
    return torch.cat((gemiddelde, tokens[:, 0]), dim=1)


def labels(mails):
    return np.array([AFDELINGEN.index(mail["afdeling"]) for mail in mails])


def lees(naam):
    return [json.loads(regel) for regel in Path(f"{naam}.jsonl").read_text(encoding="utf-8").splitlines()]


def kansen(scores, temperatuur):
    exp = np.exp((scores - scores.max(axis=1, keepdims=True)) / temperatuur)
    return exp / exp.sum(axis=1, keepdims=True)


def tel(verwacht, gekozen):
    verkeerd = np.sum((gekozen != 0) & (gekozen != verwacht))
    onnodig = np.sum((gekozen == 0) & (verwacht != 0))
    goed = np.sum((gekozen != 0) & (gekozen == verwacht))
    return int(5 * verkeerd + onnodig), int(verkeerd), int(onnodig), int(goed)


def kalibreer(scores, verwacht):
    temperatuur = float(min(
        np.geomspace(0.125, 8.0, 141),
        key=lambda t: -np.log(kansen(scores, t)[np.arange(len(scores)), verwacht].clip(1e-30)).mean(),
    ))
    p = kansen(scores, temperatuur)
    voorstel = p.argmax(axis=1)

    def kosten(drempel):
        gekozen = np.where(p.max(axis=1) > drempel / 100, voorstel, 0)
        totaal, verkeerd, _, goed = tel(verwacht, gekozen)
        return totaal, verkeerd, -goed, drempel

    drempel = min(range(101), key=kosten)
    return kosten(drempel)[0], temperatuur, drempel


def meet(naam, scores, verwacht, temperatuur, drempel):
    p = kansen(scores, temperatuur)
    voorstel = p.argmax(axis=1)
    gekozen = np.where(p.max(axis=1) > drempel / 100, voorstel, 0)
    totaal, verkeerd, onnodig, goed = tel(verwacht, gekozen)
    print(f"{naam}: {sum(voorstel == verwacht)}/{len(verwacht)} goed zonder drempel")
    print(f"  Drempel {drempel}%: {goed} goed naar een specialist, "
          f"{verkeerd} verkeerd, {onnodig} onnodig naar klantenservice")
    print(f"  {100 * totaal / len(verwacht):.1f} foutpunten per 100 mails")


def train():
    torch.manual_seed(42)
    training, validatie, eindtest = (lees(naam) for naam in ("train", "validatie", "eindtest"))
    tokenizer, encoder = laad_basis()

    @torch.inference_mode()
    def meet_reeks(mails, functie):
        return np.concatenate([functie(groep).cpu().numpy() for groep in batched(mails, 24)])

    def lees_mail(mails):
        return kenmerken(tokenizer, encoder, mails)

    # Train eerst een lineaire classificatielaag op bevroren kenmerken.
    x = meet_reeks(training, lees_mail)
    v = meet_reeks(validatie, lees_mail)
    centrum, schaal = x.mean(axis=0), np.maximum(x.std(axis=0), 0.001)
    x, v = (x - centrum) / schaal, (v - centrum) / schaal
    y = np.eye(len(AFDELINGEN), dtype=np.float32)[labels(training)]
    bias = y.mean(axis=0)
    gram = x @ x.T
    ident = np.eye(len(x), dtype=gram.dtype)
    kandidaten = []
    for sterkte in (16.0, 64.0, 256.0):
        gewicht = x.T @ np.linalg.solve(gram + sterkte * ident, y - bias)
        beleid = kalibreer(v @ gewicht + bias, labels(validatie))
        kandidaten.append((gewicht, beleid))
    gewicht, (_, temperatuur, drempel) = min(kandidaten, key=lambda k: k[1][0])
    scores_basis = ((meet_reeks(eindtest, lees_mail) - centrum) / schaal) @ gewicht + bias
    meet("Alleen classificatielaag", scores_basis, labels(eindtest), temperatuur, drempel)

    # Voeg A en B toe aan twee berekeningen in het laatste encoderblok.
    voeg_lora_toe(encoder)
    kop = nn.Linear(len(centrum), len(AFDELINGEN), device=APPARAAT)
    centrum, schaal, gewicht, bias = [
        torch.as_tensor(x, device=APPARAAT) for x in (centrum, schaal, gewicht, bias)
    ]
    with torch.no_grad():
        kop.weight.copy_(gewicht.T)
        kop.bias.copy_(bias)
    params = trainbare_gewichten(encoder, kop)
    optimizer = torch.optim.AdamW(params.values(), lr=0.00015)

    def voorspelling(mails):
        return kop((lees_mail(mails) - centrum) / schaal)

    generator = random.Random(42)
    beste = None
    for ronde in (1, 2):
        generator.shuffle(training)
        for groep in batched(training, 8):
            doel = torch.as_tensor(labels(groep), device=APPARAAT)
            verlies = nn.functional.cross_entropy(voorspelling(groep), doel)
            optimizer.zero_grad(set_to_none=True)
            verlies.backward()
            optimizer.step()
        beleid = kalibreer(meet_reeks(validatie, voorspelling), labels(validatie))
        print(f"Ronde {ronde}: {beleid[0]} foutpunten op validatie")
        if beste is None or beleid[0] < beste[0][0]:
            beste = beleid, {naam: p.detach().cpu().clone() for naam, p in params.items()}

    (_, temperatuur, drempel), gewichten = beste
    herstel(params, gewichten)
    meet("Classificatielaag plus LoRA", meet_reeks(eindtest, voorspelling),
         labels(eindtest), temperatuur, drempel)
    torch.save({
        "gewichten": gewichten, "centrum": centrum.cpu(), "schaal": schaal.cpu(),
        "temperatuur": temperatuur, "drempel": drempel, "revisie": REVISIE,
    }, CHECKPOINT)
    print(f"Opgeslagen: {CHECKPOINT}")


def trainbare_gewichten(encoder, kop):
    return {f"encoder.{naam}": p for naam, p in encoder.named_parameters() if p.requires_grad} | {
        f"kop.{naam}": p for naam, p in kop.named_parameters()
    }


@torch.no_grad()
def herstel(params, gewichten):
    for naam, parameter in params.items():
        parameter.copy_(gewichten[naam])


def routeer(onderwerp, mail, staat):
    tokenizer, encoder = laad_basis()
    voeg_lora_toe(encoder)
    centrum, schaal = staat["centrum"].to(APPARAAT), staat["schaal"].to(APPARAAT)
    kop = nn.Linear(len(centrum), len(AFDELINGEN), device=APPARAAT).eval()
    herstel(trainbare_gewichten(encoder, kop), staat["gewichten"])
    with torch.inference_mode():
        x = kenmerken(tokenizer, encoder, [{"onderwerp": onderwerp, "mail": mail}])
        scores = kop((x - centrum) / schaal).cpu().numpy()
    p = kansen(scores, staat["temperatuur"])[0]
    voorstel = int(p.argmax())
    keuze = voorstel if p[voorstel] > staat["drempel"] / 100 else 0
    print(json.dumps({"afdeling": AFDELINGEN[keuze], "modelvoorstel": AFDELINGEN[voorstel],
                      "score_pct": round(float(p[voorstel]) * 100, 2),
                      "drempel_pct": staat["drempel"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actie", choices=("train", "inspecteer", "routeer"))
    parser.add_argument("--onderwerp", default="")
    parser.add_argument("--mail")
    args = parser.parse_args()
    if args.actie == "train":
        train()
    else:
        if not CHECKPOINT.is_file():
            parser.error("Draai eerst: python router.py train")
        staat = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        if staat["revisie"] != REVISIE:
            parser.error("Dit checkpoint gebruikt een andere modelrevisie.")
        if args.actie == "inspecteer":
            for naam, tensor in staat["gewichten"].items():
                print(naam, tuple(tensor.shape))
        elif args.mail:
            routeer(args.onderwerp, args.mail, staat)
        else:
            parser.error("Geef de mailtekst mee met --mail.")
