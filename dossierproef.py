"""Simuleer dossier-RAG wanneer de gevraagde actie alleen in de werkbon staat."""

import argparse
from itertools import batched
import random
import re

from proef import MODELLEN, bewaar, modelpad
from routeverbetering import PREFIX, adaptermap, code_tokens, voorspellingen

NOTITIES = {
    "klantenservice": (
        "De afzender wil onze voorwaarden voor herstel aan huurders kennen. Er is geen toestel aangemeld.",
        "Oriëntatie op onderzoekskosten. Wil eerst weten of er ook bij afzien van herstel kosten zijn.",
        "Vraag of wij onderhoud doen bij kleine verenigingen. Er is nog geen defect of klus gemeld.",
        "Wil weten of wij apparaten uit de buurlanden aannemen. Wil nog geen bezoek boeken.",
        "Contactpersoon wil uitzoeken wat ze moet aanleveren om überhaupt een aanvraag te kunnen doen.",
        "Afzender meldt een onbekend probleem namens iemand anders. Toestel en klacht ontbreken.",
    ),
    "nieuwe_reparaties": (
        "De ijsmachine blaast lauwe lucht. Nog geen aanvraag. Klant heeft nu toestemming gegeven om het defect te laten verhelpen.",
        "De luchtbevochtiger schakelt direct uit. Klant wil een eerste bezoek voor onderzoek en herstel.",
        "Klant wil de eigen waterdispenser laten herstellen. De aanvraag in het formulier is mislukt.",
        "De keukenweegschaal verspringt zonder belasting. Klant ging akkoord met onderzoek op de werkplaats.",
        "De slowcooker wordt nauwelijks warm. Er is nog niemand langs geweest. Klant vraagt om herstel aan huis.",
        "De lader klikt en valt uit. Winkel heeft alleen doorverwezen. De klant vraagt een eerste herstelopdracht aan.",
    ),
    "planning": (
        "Bevestigd bezoek op donderdag om tien uur. De klant vroeg te schuiven naar de middag.",
        "Deur van de bevestigde serviceafspraak op maandag is niet toegankelijk. Klant wil de reeds geboekte afspraak afzeggen.",
        "De boeking is vastgelegd. De voorkant is dicht vanwege schilderwerk. Klant wil dat de monteur achterom komt.",
        "Per sms en per mail twee tijdvakken voor één bevestigde boeking. Klant wil weten welk tijdvak geldt.",
        "Tweede bezoek staat al voor volgende week. Klant is dan afwezig en vraagt om een andere datum.",
        "De storing is spontaan opgehouden. Klant wil de eerder vastgelegde huisafspraak schrappen.",
    ),
    "nazorg": (
        "Werkbon vorige week afgesloten. Het apparaat lekt opnieuw vlak naast het door ons gemonteerde stuk. Klant wil dat we ons herstel beoordelen.",
        "De klacht keerde terug zodra het apparaat na onze ingreep voor het eerst vol werd gebruikt. Verzoek om de afgeronde klus te heropenen.",
        "Toestel gerepareerd teruggegeven. Sindsdien blijft de nieuwe knop hangen. Klant wil het uitgevoerde werk laten nalopen.",
        "De reparateur zei dat klant moest melden als dezelfde fout opnieuw optrad. Dat is gisteren gebeurd. Klant vraagt om een vervolg op de bon.",
        "Het onderdeel hoefde niet los opgestuurd te worden. Klant vraagt controle van de montage door onze monteur van eergisteren.",
        "Werk vorige maand gereed gemeld. De test bij de monteur liep goed, thuis viel het apparaat opnieuw uit. Klant meldt dit onder het oude dossier.",
    ),
    "onderdelen": (
        "De aanvraag gaat over het opsturen van één losse borgclip. De klant plaatst hem zelf.",
        "Klant bestelde een filterschijf. Verkeerde uitvoering ontvangen. Wil die voor de goede uitvoering omruilen.",
        "Gevraagd naar een tweedehands aandrijfriempje. Er is iemand anders die het toestel gaat repareren.",
        "Bestelde thermostaathouder volgens vervoerder retour. De klant wil het losse artikel opnieuw opgestuurd krijgen.",
        "Vraagt of het houten handvat los op voorraad is en op het oudere type past.",
        "Bij de levering ontbrak één van twee klemmetjes. Klant vraagt om de tweede los na te sturen.",
    ),
    "facturatie": (
        "Klant heeft betaald voor het bezoek en kreeg een herinnering. Vraagt of de betaling aan de nota is gekoppeld.",
        "Op de bestaande nota staan twee gelijke posten arbeid. Klant wil dat we die afrekening controleren.",
        "Bij de betaling ontbreekt een kenmerk. Klant stuurt het betalingsbewijs en wil dat de goede nota wordt gesloten.",
        "De naam op de factuur moet gecorrigeerd worden. Het reeds ingeplande bezoek blijft op dezelfde datum.",
        "Klant heeft de terugboeking die bij de creditnota hoort nog niet ontvangen. Vraagt om controle.",
        "Klant wil voor de verzekeraar een uitsplitsing van de reeds gefactureerde materiaal- en arbeidskosten.",
    ),
}

VRAAG = (
    "Hallo, kunnen jullie verder met wat we bij mijn vorige contact voor dit dossier hadden afgesproken?",
    "Hoi, dit is mijn referentie. Kunnen jullie het open punt van mijn laatste bericht afhandelen?",
    "Bijgaand de dossiercode zoals telefonisch gevraagd. Wilt u het verzoek dat erbij hoort oppakken?",
    "Willen jullie mijn openstaande vraag oppakken? Ik heb begrepen dat hij al bij deze referentie staat.",
    "Kunnen jullie nakijken wat er bij mijn zaak openstaat en daarmee verdergaan?",
    "Onder deze code hebben jullie vast mijn eerdere verzoek. Graag nog in behandeling nemen.",
)


def dossiers():
    rng = random.Random(261229)
    gevallen = [(afdeling, notitie, nummer) for afdeling, notities in NOTITIES.items()
                for nummer, notitie in enumerate(notities)]
    rng.shuffle(gevallen)
    sleutels = rng.sample(range(10000, 99999), len(gevallen))
    return [
        ({"id": f"RB-{sleutel:05}", "afdeling": afdeling, "onderwerp": f"Re: RB-{sleutel:05}",
          "mail": VRAAG[nummer]}, notitie)
        for sleutel, (afdeling, notitie, nummer) in zip(sleutels, gevallen, strict=True)
    ]


def main():
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELLEN, required=True)
    parser.add_argument("--stap", type=int, choices=(125, 250, 375))
    args = parser.parse_args()
    gevallen = dossiers()
    index = {mail["id"]: notitie for mail, notitie in gevallen}
    dossiersleutel = re.compile(r"\bRB-\d{5}\b")
    prefix = [{
        "role": "system",
        "content": PREFIX[0]["content"] + "\nEen dossiernotitie kan eerdere afspraken bevatten. "
                   "Gebruik die als context voor de gevraagde actie.",
    }]
    for getraind in (False, True):
        # Alleen de tweede variant gebruikt de opnieuw getrainde letteradapter.
        adapter = str(adaptermap(args.model)) if getraind else None
        netwerk, tokenizer = load(modelpad(args.model), adapter_path=adapter)
        if getraind and args.stap is not None:
            netwerk.load_weights(str(adaptermap(args.model) / f"{args.stap:07}_adapters.safetensors"), strict=False)
        codes = code_tokens(tokenizer)
        for ophalen in (False, True):
            voorspeld, ids = [], []
            for groep in batched(gevallen, 12):
                mails = []
                for mail, _ in groep:
                    hit = dossiersleutel.search(mail["onderwerp"]) if ophalen else None
                    sleutel = hit.group() if hit else None
                    ids.append(sleutel)
                    tekst = f"{mail['mail']}\n\nDossiernotitie: {index[sleutel]}" if sleutel else mail["mail"]
                    mails.append({**mail, "mail": tekst})
                voorspeld.extend(voorspellingen(netwerk, tokenizer, mails, codes, [prefix] * len(mails)))
            correct = sum(p == mail["afdeling"] for p, (mail, _) in zip(voorspeld, gevallen, strict=True))
            variant = f"dossier-{'lora' if getraind else 'basis'}{'-rag' if ophalen else ''}"
            bewaar(args.model, variant, {
                "juist": correct, "totaal": len(gevallen), "ophalen": ophalen, "lora": getraind,
                "resultaten": [
                    {"id": mail["id"], "voorspeld": p, "verwacht": mail["afdeling"], "opgehaald": opgehaald}
                    for (mail, _), p, opgehaald in zip(gevallen, voorspeld, ids, strict=True)
                ],
            })
            print(args.model, variant, f"{correct}/{len(gevallen)} juist")


if __name__ == "__main__":
    main()
