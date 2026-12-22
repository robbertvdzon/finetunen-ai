"""Genereer en controleer de synthetische e-mailsets met alleen Python."""

import json
import random
import re
from collections import Counter
from pathlib import Path

from contrasten import CONTRASTEN
from scenarios import APPARATEN, SCENARIOS

DATA = Path(__file__).parent / "data"
AFDELINGEN = (
    "klantenservice", "nieuwe_reparaties", "planning",
    "nazorg", "onderdelen", "facturatie",
)
AANTALLEN = {
    "train": dict.fromkeys(AFDELINGEN, 500),
    "validatie": dict(zip(AFDELINGEN, (42, 42, 42, 42, 41, 41))),
    "eindtest": dict.fromkeys(AFDELINGEN, 50),
}
ONDERWERPEN = {
    "netjes": ("Vraag over {apparaat}", "Graag reactie", "Bericht uit {plaats}", "Even afstemmen"),
    "kort": ("vraag", "{apparaat}", "even checken", "", "mailtje"),
    "rommelig": ("ff een vraag", "vraagje??", "re:", "", "FW:", "kan dit nog"),
    "mailwisseling": ("Re: eerdere mail", "FW: bericht", "Re: {apparaat}", "Re: afgelopen week"),
}
PLAATSEN = {
    "train": ("Heemskerk", "Beverwijk", "Castricum", "Uitgeest", "Haarlem", "Velserbroek"),
    "validatie": ("Heiloo", "Velsen-Zuid", "Driehuis", "Bakkum", "Santpoort-Zuid"),
    "eindtest": ("Wijk aan Zee", "Limmen", "Bloemendaal", "Overveen", "IJmuiden"),
}
TIJDEN = {
    "train": ("maandagochtend", "dinsdag na drieën", "donderdag tussen tien en twaalf", "vrijdagmiddag"),
    "validatie": ("woensdag om negen uur", "donderdag net na de lunch", "vrijdagochtend"),
    "eindtest": ("dinsdag vlak na openingstijd", "woensdag om halfvijf", "vrijdag tussen één en drie"),
}
CONTEXT = {
    "train": (
        "Ik ben overdag lastig bereikbaar.",
        "Het gaat om de keuken van mijn moeder.",
        "Ik heb geen foto op deze telefoon.",
        "De vorige bewoner heeft de handleiding meegenomen.",
        "Ik stuur dit namens mijn huisgenoot.",
        "De gegevens zitten thuis in een map.",
        "We gebruiken het apparaat vooral in het weekend.",
        "Ik ben vrijdag zelf niet in de woning.",
        "Het apparaat is inmiddels een paar jaar oud.",
        "De rest van de keuken doet het prima.",
        "De woning is alleen via de zijdeur bereikbaar.",
        "Overdag is de beheerder aanwezig.",
        "We hebben het apparaat bij de woning overgenomen.",
        "Ik kan later een foto maken als dat nodig is.",
        "Ik ben deze week grotendeels aan het werk.",
        "Meestal is er na de lunch iemand aanwezig.",
        "Ik gebruik momenteel het oude apparaat zolang dat nog gaat.",
        "De details had ik op een briefje gezet, maar dat ligt thuis.",
        "Het apparaat staat bij ons op de eerste verdieping.",
        "Een reactie per mail komt mij het beste uit.",
        "Ik wacht nog op een foto van mijn huisgenoot.",
        "Het staat in de bijkeuken achter de trap.",
        "De oude documenten heb ik nog in een verhuisdoos.",
        "We zijn pas sinds vorige maand op dit adres.",
    ),
    "validatie": (
        "Ik lees mijn mail pas na mijn dienst.",
        "Mijn broer heeft de papieren van dit apparaat.",
        "Er is niemand met een sleutel vóór tienen.",
        "Ik heb de foto's op de andere telefoon laten staan.",
        "We zitten tijdelijk op dit adres.",
        "De sticker zit aan de achterkant, waar ik nu niet bij kan.",
        "Mijn buurvrouw helpt me met de correspondentie.",
        "Het eerdere briefje is bij het oud papier beland.",
        "Bellen kan ik pas als de kinderen op bed liggen.",
        "In de berging hebben we slecht bereik.",
    ),
    "eindtest": (
        "Een bericht terug is handig, dan kan ik het doorsturen naar mijn vader.",
        "Ik ben de code van het gezamenlijke toegangshek nog aan het opvragen.",
        "De eigenaar is met vakantie en leest af en toe mail.",
        "Ik kan straks een duidelijke foto meenemen vanuit het buurthuis.",
        "Bij de voordeur pakt mijn telefoon de wifi niet.",
        "Het apparaat is samen met de keuken geplaatst.",
        "Er ligt een briefje met de gegevens naast de meterkast.",
        "Ik schrijf onderweg. Vanavond ben ik weer thuis.",
        "Dit is het adres van onze tijdelijke opvanglocatie.",
        "Het modelnummer is van de sticker afgesleten.",
        "Het is een oud pand met twee verschillende ingangen.",
        "Mijn partner heeft het mapje met de aankoopgegevens meegenomen.",
    ),
}
OUDE_TEKST = {
    "train": (
        "Zou je de handleiding nog uit de la kunnen pakken?",
        "Ik heb het adres al naar de verhuurder gestuurd.",
        "Als je thuis bent, kijk dan ook even of er een sticker op zit.",
        "Ik hoorde alleen dat er vorige week iemand langs de buren is gegaan.",
        "Misschien is er nog iemand die weet hoe oud het euvel is.",
    ),
    "validatie": (
        "De huisbaas wil graag de sleutels voor het weekend terug.",
        "Ik kan niet bij de foto's in de groepsapp.",
        "Mijn collega heeft de eerdere mail doorgestuurd.",
    ),
    "eindtest": (
        "De bewonerscommissie heeft de tijden rondgestuurd.",
        "Het papier ligt volgens mij op de vensterbank.",
        "Wij zijn zelf alleen in het pand als de activiteit open is.",
        "Laat bij thuiskomst even weten waar de bon is opgeborgen.",
    ),
}


def hoofdletter(tekst):
    return tekst[:1].upper() + tekst[1:]


def stijl_toepassen(kern, context, stijl, split, rng):
    if stijl == "netjes":
        aanhef = rng.choice(("Goedemorgen,", "Goedemiddag,", "Beste mensen,", "Hallo,"))
        groet = rng.choice(("Met vriendelijke groet", "Alvast bedankt", "Dank voor jullie reactie"))
        return f"{aanhef}\n\n{kern}\n{context}\n\n{groet}"
    if stijl == "kort":
        return f"{kern}\n{context}"
    if stijl == "mailwisseling":
        oude_tekst = rng.choice(OUDE_TEKST[split])
        return f"{kern}\n\n{context}\n\nOp een eerder bericht:\n> {oude_tekst}"
    rommel = rng.choice(("kleine_letters", "losse_regels", "typefouten"))
    if rommel == "kleine_letters":
        return f"hoi {kern.lower().rstrip('.!?')}\n{context.lower().rstrip('.')}"
    if rommel == "losse_regels":
        regels = re.split(r"(?<=[.!?]) ", kern)
        return "\n".join(regel.rstrip(".") for regel in regels) + f"\n{context}"
    kern = kern.replace("kunnen", "kunen").replace("jullie", "julliee")
    return f"hallo, {kern}  \n\n{context}  alvast bedankt!"


def maak_mail(split, afdeling, index, stijl, rng, *, template=None):
    if template is None:
        template = SCENARIOS[split][afdeling][index]
    apparaat, storing, onderdeel = rng.choice(APPARATEN[split])
    moment, alternatief = rng.sample(TIJDEN[split], 2)
    waarden = {
        "apparaat": apparaat, "storing": storing, "onderdeel": onderdeel,
        "plaats": rng.choice(PLAATSEN[split]), "moment": moment, "alternatief": alternatief,
    }
    kern = hoofdletter(template.format(**waarden))
    context = rng.choice(CONTEXT[split])
    onderwerp = hoofdletter(rng.choice(ONDERWERPEN[stijl]).format(**waarden))
    tags = [stijl]
    if afdeling == "klantenservice" and any(
        tekst in template for tekst in (
            "iets aan de hand", "geen gegevens", "welke info ontbreekt", "Nergens staat waarom",
            "Meer weet ik niet", "Verder zit er niets bij", "allebei evenveel haast",
        )
    ):
        tags.append("twijfel")
    if any(tekst in template for tekst in (
        "teruggekomen", "terug. ", "het euvel terug", "ander apparaat",
        "maar daar gaat mijn vraag niet", "De factuur is betaald", "monteur is al geweest",
    )):
        tags.append("meerdere_signalen")
    if "twijfel" in tags:
        bereikbaarheid = rng.choice(("per mail", "na de lunch", "vanavond", "morgen", "na werktijd"))
        context = f"{context} Reageren kan het beste {bereikbaarheid}."
    elif not any(veld in template for veld in ("{apparaat}", "{onderdeel}", "{storing}")):
        context = f"Het gaat om {apparaat}. {context}"
    return {
        "onderwerp": onderwerp,
        "mail": stijl_toepassen(kern, context, stijl, split, rng),
        "afdeling": afdeling,
        "scenario": f"{split}-{afdeling}-{index + 1:02}",
        "kenmerken": tags,
    }, (kern.casefold(), context.casefold())


def bouw_split(split, rng):
    records = []
    gebruikt = set()
    for groep, afdeling, onderwerp, mail in CONTRASTEN.get(split, ()):
        tags = ["handgeschreven", "contrastgeval"]
        if afdeling == "klantenservice" and groep in ("v-foto", "t-wat", "t-gemengd"):
            tags.append("twijfel")
        if not onderwerp:
            tags.append("rommelig")
        records.append({
            "onderwerp": onderwerp, "mail": mail, "afdeling": afdeling,
            "scenario": groep, "kenmerken": tags,
        })
    aantallen = Counter(record["afdeling"] for record in records)
    for afdeling, totaal in AANTALLEN[split].items():
        stijlen = list(ONDERWERPEN)
        resterend = totaal - aantallen[afdeling]
        planning = [stijlen[i % len(stijlen)] for i in range(resterend)]
        rng.shuffle(planning)
        # Behandel elke scène minimaal één keer en spreid de rest over de geschreven situaties.
        templates = SCENARIOS[split][afdeling]
        for nummer, stijl in enumerate(planning):
            index = nummer % len(templates)
            for _ in range(500):
                record, sleutel = maak_mail(split, afdeling, index, stijl, rng)
                if sleutel not in gebruikt:
                    gebruikt.add(sleutel)
                    records.append(record)
                    break
            else:
                raise RuntimeError(f"Te weinig variatie voor {split}/{afdeling}: {templates[index]}")
    rng.shuffle(records)
    return [{"id": f"{split}-{i:04}", **record} for i, record in enumerate(records, 1)]


def controleer_en_schrijf(splits):
    ids, mails, scenarios = set(), set(), set()
    for split, records in splits.items():
        assert Counter(record["afdeling"] for record in records) == AANTALLEN[split]
        assert scenarios.isdisjoint(record["scenario"] for record in records)
        scenarios.update(record["scenario"] for record in records)
        for record in records:
            mail = " ".join(record["mail"].casefold().split())
            assert mail and mail not in mails, record
            assert record["id"] not in ids, record
            assert "{" not in mail and "}" not in mail, record
            mails.add(mail)
            ids.add(record["id"])
    DATA.mkdir(exist_ok=True)
    for split, records in splits.items():
        if split == "eindtest":
            antwoorden = [
                {veld: record[veld] for veld in ("id", "afdeling", "scenario", "kenmerken")}
                for record in records
            ]
            schrijf("eindtest-antwoorden", antwoorden)
            records = [
                {veld: record[veld] for veld in ("id", "onderwerp", "mail")}
                for record in records
            ]
        schrijf(split, records)


def schrijf(naam, records):
    with (DATA / f"{naam}.jsonl").open("w", encoding="utf-8", newline="\n") as bestand:
        for record in records:
            bestand.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    rng = random.Random(20261221)
    controleer_en_schrijf({split: bouw_split(split, rng) for split in AANTALLEN})
