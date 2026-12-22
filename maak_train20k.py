"""Breid de bestaande Qwen-trainingsset deterministisch uit naar 20.000 mails."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import unicodedata

from maak_dataset import AFDELINGEN
from trainingsmails_scenarios import (
    CITATEN, CONTEXTEN, DAGEN, DETAILS, INTENTIES, ONDERWERPEN, PLAATSEN, PROFIELEN,
)


ROOT = Path(__file__).resolve().parent
BRON = ROOT / "docs" / "qwen" / "data"
DOEL = ROOT / "data" / "train-20000.jsonl"
AANTAL = 20_000
SEED = 20261222
VELDEN = {"id", "onderwerp", "mail", "afdeling"}
VORMEN = ("kort", "netjes", "reply", "rommelig", "zakelijk", "opsomming")


def lees(pad):
    return [json.loads(regel) for regel in pad.read_text(encoding="utf-8").splitlines()]


def normaliseer(tekst):
    tekst = unicodedata.normalize("NFKC", tekst).casefold()
    return re.sub(r"[^\w]+", " ", tekst).strip()



def woordgroepen(tekst):
    woorden = tekst.split()
    return set(zip(woorden, woorden[1:], woorden[2:], woorden[3:], woorden[4:]))


class Tekstindex:
    def __init__(self, basis):
        self.teksten = set()
        self.lengtes = []
        self.postings = defaultdict(list)
        for record in basis:
            tekst = normaliseer(record["mail"])
            self.voeg_toe(tekst, woordgroepen(tekst))

    def voeg_toe(self, tekst, groepen):
        self.teksten.add(tekst)
        index = len(self.lengtes)
        self.lengtes.append(len(groepen))
        for groep in groepen:
            self.postings[groep].append(index)

    def voldoende_anders(self, tekst, groepen):
        if tekst in self.teksten:
            return False
        gedeeld = Counter(index for groep in groepen for index in self.postings.get(groep, ()))
        # Jaccard-overlap op opeenvolgende groepen van vijf woorden.
        return all(
            25 * n < 18 * (len(groepen) + self.lengtes[index] - n)
            for index, n in gedeeld.items()
        )


def controleer_uniek(records, sleutel, melding):
    waarden = [sleutel(record) for record in records]
    if len(waarden) != len(set(waarden)):
        raise ValueError(melding)
    return set(waarden)


def slot(rng, profiel):
    apparaat, defect, onderdeel = profiel
    dag, andere_dag = rng.sample(DAGEN, 2)
    return {
        "apparaat": apparaat,
        "defect": defect,
        "onderdeel": onderdeel,
        "plaats": rng.choice(PLAATSEN),
        "dag": dag,
        "andere_dag": andere_dag,
    }


def schrijf_mail(rng, bedoeling, detail, slots, stijl, met_defect, onduidelijk):
    vraag = bedoeling.format(**slots)
    if detail:
        vraag += " " + detail
    apparaat = slots["apparaat"]
    defect = slots["defect"]
    bijkomstigheid = rng.choice(CONTEXTEN)
    if onduidelijk:
        achtergrond = rng.choice((
            "Ik kan later vandaag nog even terugbellen als jullie vragen hebben.",
            "Vanmiddag spreek ik degene die mij heeft gevraagd te mailen.",
            "Ik kan bij twijfel doorgeven van welk adres dit bericht kwam.",
            "Straks kijk ik of er ook een eerdere bevestiging in mijn mailbox staat.",
            "Ik was niet bij het eerdere contact met jullie.",
            "Als degene die het eerst heeft gemeld bereikbaar is, kan ik u met die persoon in contact brengen.",
            "Dit is mijn eerste bericht over deze kwestie.",
            "Ik stuur dit nu pas door omdat ik het bij thuiskomst las.",
            "Morgen ben ik de hele ochtend op dit e-mailadres bereikbaar.",
            "Een collega is gevraagd de ontbrekende gegevens op te zoeken.",
            "Op het formulier in de bijlage staat geen contactpersoon.",
            "Ik heb het oorspronkelijke mailadres opgeschreven voor het geval jullie het nodig hebben.",
            "De bijlage is bij het doorsturen niet meegekomen.",
            "Mogelijk is dit de verkeerde draad. Ik ga de vorige afzender nog bellen.",
        ))
    elif met_defect:
        achtergrond = rng.choice((
            f"Het gaat om {apparaat}. {defect}",
            f"Dit is voor {apparaat} bij ons in {slots['plaats']}. {defect}",
            f"Even over {apparaat}: {defect}",
            f"Mijn vorige mail ging over {apparaat}. Toen had ik dit genoteerd: {defect}",
            f"Bij ons thuis speelt dit met {apparaat}. {defect}",
            f"Het oorspronkelijke probleem met {apparaat} was dit: {defect}",
            f"{defect} Het gaat om {apparaat}.",
        ))
    else:
        achtergrond = rng.choice((
            f"Het gaat om {apparaat}.",
            f"Dit is voor {apparaat} bij ons in {slots['plaats']}.",
            f"Ik mail over {apparaat}.",
            f"Voor {apparaat}, op naam van dezelfde bewoner.",
            f"Even over {apparaat} in {slots['plaats']}.",
            f"Toestel: {apparaat}.",
            f"Dit gaat nog over {apparaat}.",
        ))

    if stijl == "kort":
        bericht = rng.choice((f"{vraag}\n{achtergrond}", f"{achtergrond}\n{vraag}"))
    elif stijl == "netjes":
        groet = rng.choice(("Hallo,", "Goedemorgen,", "Goedemiddag,", "Beste mensen,"))
        slotgroet = rng.choice(("Groet", "Alvast bedankt", "Dank voor het meedenken", "Met vriendelijke groet", ""))
        lichaam = rng.choice((f"{vraag}\n\n{achtergrond}", f"{achtergrond}\n\n{vraag}"))
        bericht = f"{groet}\n\n{lichaam}\n{bijkomstigheid}\n\n{slotgroet}"
    elif stijl == "reply":
        if onduidelijk:
            citaat = f"{apparaat}. {defect}" if met_defect else apparaat
            draad = rng.choice((
                "Meer dan dit stond er niet in het doorgestuurde bericht:",
                "Uit een oude notitie zonder afzender:",
                "Ik weet niet of deze doorgestuurde regel erbij hoort:",
                "Ongecontroleerde tekst uit de bijlage:",
            ))
        else:
            citaat = rng.choice(CITATEN)
            draad = rng.choice(("Op een eerder bericht:", "Van een eerdere reactie:", "----- Oorspronkelijk bericht -----"))
        bericht = f"{vraag}\n\n{achtergrond}\n\n{draad}\n> {citaat}"
    elif stijl == "rommelig":
        achtergrond = achtergrond.lower().rstrip(".")
        vraag = vraag.lower()
        bericht = rng.choice((
            f"hoi\n{achtergrond}\n{vraag}",
            f"{vraag.rstrip('.')}\n\n{achtergrond} \nverstuurd vanaf mijn telefoon",
            f"heej ff vanaf mobiel\n{vraag}\n{achtergrond}  {bijkomstigheid.lower().rstrip('.')}",
            f"{achtergrond}\n\n{vraag.rstrip('.?')}  alvast bedankt",
        ))
    elif stijl == "zakelijk":
        aanduiding = rng.choice(("Ter aanvulling op mijn bericht", "Geachte heer of mevrouw", "Aan de servicedesk"))
        bericht = f"{aanduiding},\n\n{vraag}\n\n{achtergrond} {bijkomstigheid}"
    elif stijl == "opsomming":
        bericht = rng.choice((
            f"Even de gegevens op een rij:\n- {achtergrond}\n\n{vraag}",
            f"{vraag}\n\nAanvulling:\n- {achtergrond}\n- {bijkomstigheid}",
        ))
    else:
        raise ValueError(f"Onbekende schrijfstijl: {stijl}")
    opties = [o for o in ONDERWERPEN if "{apparaat}" not in o] if onduidelijk else ONDERWERPEN
    onderwerp = rng.choice(opties).format(**slots)
    return onderwerp, bericht.strip()


def maak_uitbreiding(basis):
    rng = random.Random(SEED)
    profielen = [regel.split("|") for regel in PROFIELEN.splitlines()]
    collecties = Counter(record["afdeling"] for record in basis)
    tekstindex = Tekstindex(basis)
    uitbreiding = []
    audit = Counter()
    uitgangspunt, rest = divmod(AANTAL, len(AFDELINGEN))

    for afdeling_index, afdeling in enumerate(AFDELINGEN):
        omvang = uitgangspunt + (afdeling_index < rest) - collecties[afdeling]
        intenties = [
            (familie, bedoeling)
            for familie, sjablonen in INTENTIES[afdeling].items()
            for bedoeling in sjablonen.strip().splitlines()
        ]
        rng.shuffle(intenties)
        per_intentie, overschot = divmod(omvang, len(intenties))
        for index, (familie, bedoeling) in enumerate(intenties):
            nodig = per_intentie + (index < overschot)
            # Spreid intenties over apparaten en schrijfwijzen. Elke combinatie
            # met of zonder defectcontext wordt hoogstens eenmaal geprobeerd.
            keuzes = [
                (profiel, stijl, met_defect)
                for profiel in profielen
                for stijl in VORMEN
                for met_defect in (False, True)
            ]
            rng.shuffle(keuzes)
            apparaten = Counter()
            gemaakt = 0
            for profiel, stijl, met_defect in keuzes:
                if apparaten[profiel[0]] >= 5:
                    continue
                detail = rng.choice(("", "", *DETAILS[familie]))
                onderwerp, mail = schrijf_mail(
                    rng, bedoeling, detail, slot(rng, profiel), stijl, met_defect, familie == "onduidelijk"
                )
                genormaliseerd = normaliseer(mail)
                groepen = woordgroepen(genormaliseerd)
                if not tekstindex.voldoende_anders(genormaliseerd, groepen):
                    continue
                tekstindex.voeg_toe(genormaliseerd, groepen)
                uitbreiding.append({
                    "id": f"train-uitbreiding-{len(uitbreiding) + 1:05d}",
                    "onderwerp": onderwerp,
                    "mail": mail,
                    "afdeling": afdeling,
                })
                apparaten[profiel[0]] += 1
                audit[afdeling, familie, stijl] += 1
                gemaakt += 1
                if gemaakt == nodig:
                    break
            if gemaakt != nodig:
                raise ValueError(f"Te weinig unieke combinaties voor {afdeling}/{familie}: {gemaakt}/{nodig}")
    records = basis + uitbreiding
    rng.shuffle(records)
    return records, uitbreiding, audit


def controleer(records, basis):
    if len(records) != AANTAL or len(basis) != 4_200:
        raise ValueError("Onverwachte omvang van de basisset of de uitbreiding")
    if any(set(record) != VELDEN for record in records):
        raise ValueError("Elk record moet dezelfde velden als de bestaande trainingsset hebben")
    aantallen = Counter(record["afdeling"] for record in records)
    verwacht = dict(zip(AFDELINGEN, (3334, 3334, 3333, 3333, 3333, 3333), strict=True))
    if aantallen != verwacht:
        raise ValueError(f"Onjuiste verdeling: {aantallen}")
    ids = controleer_uniek(records, lambda r: r["id"], "Dubbele trainings-ID's")
    mails = controleer_uniek(records, lambda r: normaliseer(r["mail"]), "Dubbele trainingsmails na normalisatie")

    # De holdouts worden uitsluitend na generatie gelezen, voor deze controle.
    holdout = lees(BRON / "validatie.jsonl") + lees(BRON / "eindtest.jsonl")
    if ids & {r["id"] for r in holdout}:
        raise ValueError("Trainings-ID komt ook voor in validatie/eindtest")
    if mails & {normaliseer(r["mail"]) for r in holdout}:
        raise ValueError("Trainingsmail komt ook voor in validatie/eindtest")
    return aantallen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uitvoer", type=Path, default=DOEL)
    args = parser.parse_args()
    basis = lees(BRON / "train.jsonl")
    records, uitbreiding, audit = maak_uitbreiding(basis)
    aantallen = controleer(records, basis)
    bestand = args.uitvoer
    if bestand.resolve() in {(BRON / f"{naam}.jsonl").resolve() for naam in ("train", "validatie", "eindtest")}:
        parser.error("Kies een nieuw uitvoerbestand om de bestaande sets te behouden.")
    tijdelijk = bestand.with_suffix(".tmp")
    with tijdelijk.open("w", encoding="utf-8", newline="\n") as uitvoer:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=uitvoer)
    tijdelijk.replace(bestand)

    print(f"{len(basis):,} bestaande mails + {len(uitbreiding):,} nieuwe mails = {len(records):,}")
    print("Geen overlappende ID's of genormaliseerde mailteksten met validatie of eindtest.")
    for afdeling, aantal in aantallen.items():
        families = {f for (a, f, _) in audit if a == afdeling}
        print(f"{afdeling}: {aantal}, met {len(families)} geschreven intentfamilies in de uitbreiding")
    print(bestand)


if __name__ == "__main__":
    main()
