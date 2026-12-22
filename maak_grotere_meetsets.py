"""Maak twee aparte synthetische meetsets met een label voor menselijke beoordeling."""

from collections import Counter
import json
from pathlib import Path
import random

from maak_dataset import AFDELINGEN, CONTEXT, ONDERWERPEN, PLAATSEN, TIJDEN, maak_mail, stijl_toepassen
from maak_train20k import normaliseer
from scenarios import APPARATEN, SCENARIOS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "docs" / "qwen" / "data"
NIEUWE_SCENARIOS = {
    "validatie": {
        "klantenservice": (
            "Ik begeleid iemand vanuit de gemeente. Kan ik bij jullie ook namens een cliënt mailen, of moet die altijd zelf contact opnemen?",
            "Hebben jullie algemene voorwaarden in eenvoudig Nederlands? De tekst op de website is lastig te lezen.",
            "Kunnen jullie zowel aangeven of mijn vereniging klant kan worden als doorgeven wat we moeten doen met een oude nota zonder verenigingsnaam? Graag één antwoord voor het bestuur.",
        ),
        "nieuwe_reparaties": (
            "We draaien proef op locatie {plaats}. Sinds gisteren doet {apparaat} dit: {storing}. Kunnen jullie voor het eerst iemand sturen?",
            "De beheerder wil dat {apparaat} wordt nagekeken en heeft nog niemand ingeschakeld. Storing: {storing}. Ik wil hiervoor een bezoek aanvragen.",
            "Sinds een verhuizing vertoont {apparaat} een probleem: {storing}. Wat moet ik aanleveren om bij jullie een eerste diagnose aan te vragen?",
        ),
        "planning": (
            "Mijn afspraak staat vast op {moment}. Ik kan de sleutels dan niet overdragen. Zouden jullie de afspraak kunnen omzetten naar {alternatief}?",
            "Ik schreef voor {apparaat} dat de monteur via het magazijn moest komen. Voor het al bevestigde bezoek moet hij toch bij de hoofdingang zijn.",
            "Er staat een bezoek bevestigd op {moment}. Is het mogelijk om de monteur een uur later te laten komen? Zonder de monteur kan ik het pand niet achterlaten.",
        ),
        "nazorg": (
            "Na jullie reparatie was {apparaat} één dienst in orde. Daarna was het weer zover: {storing}. Kunnen jullie het eerdere werk nalopen?",
            "Bij het eerste gebruik na het afgeronde bezoek bleek een afdekplaat los. Kunnen jullie als vervolg op die reparatie kijken of die goed is teruggezet?",
            "De monteur heeft onze melding gesloten, maar sindsdien reageert {apparaat} niet meer zoals vóór het bezoek. Ik wil het onder dezelfde melding laten nakijken.",
        ),
        "onderdelen": (
            "Ik heb alleen een los onderdeel nodig voor {apparaat}: {onderdeel}. Is dit zonder afspraak af te halen?",
            "Ik heb voor {apparaat} het typeplaatje en een foto van {onderdeel}. Kunnen jullie controleren welke vervanger ik moet bestellen?",
            "Is {onderdeel} voor {apparaat} er ook in een refurbished uitvoering? We plaatsen het zelf.",
        ),
        "facturatie": (
            "Zouden jullie de nota voor {apparaat} kunnen splitsen in arbeidsloon en materiaal? De penningmeester kan het bedrag anders niet boeken.",
            "Op het betaaloverzicht staat een overboeking naar jullie bij het verkeerde kenmerk. Kunnen jullie het bedrag aan de juiste rekening koppelen?",
            "Voor de al betaalde reparatie aan {apparaat} hebben we alleen een bon zonder tenaamstelling. Kan ik een exemplaar krijgen met de gegevens van onze stichting?",
        ),
    },
    "eindtest": {
        "klantenservice": (
            "Ik zoek informatie over hoe jullie omgaan met persoonsgegevens bij reparaties voor scholen. Waar kan ik jullie beleid vinden?",
            "Bestaat er bij jullie een vast contact voor bewonerscommissies in {plaats}? We zijn nog aan het kijken of we klant willen worden.",
            "Kunnen jullie één aanspreekpunt aanwijzen voor een terugkerend defect na jullie bezoek én de nog openstaande betwiste rekening? We willen beide zaken samen bespreken.",
        ),
        "nieuwe_reparaties": (
            "Onze keukenploeg heeft het apparaat buiten gebruik gezet: bij {apparaat} zien we {storing}. Wij willen een nieuw herstelverzoek indienen.",
            "De leverancier verwijst voor {apparaat} naar een lokale reparateur. Het probleem is {storing}. Zouden jullie deze klus kunnen aannemen?",
            "Er is nog geen afspraak voor deze klacht. Op de locatie {plaats} hebben we {apparaat} met {storing}. Hoe boek ik een eerste onderzoek in?",
        ),
        "planning": (
            "Voor het bevestigde bezoek aan de werkplaats op {moment} is onze begeleider niet meer beschikbaar. Hou ik de bestaande afspraak aan of kan dezelfde monteur op {alternatief}?",
            "Kunnen jullie aan de afspraak van {moment} toevoegen dat het hek pas na half tien wordt geopend? Ik wil alleen de toegangsinstructie wijzigen.",
            "We gaan het al ingeplande bezoek voor {apparaat} afzeggen. Het tijdvak {moment} mag terug in jullie agenda.",
        ),
        "nazorg": (
            "Jullie hebben de klus bij {apparaat} afgerond, maar na vertrek is er meteen een nieuw geluid ontstaan. Kunnen jullie controleren of het door de uitgevoerde reparatie komt?",
            "De servicemonteur zou na zijn reparatie nog kijken of het apparaat onder belasting werkt. Helaas is {storing} terug. Graag vervolg onder het bestaande dossier.",
            "De terugmelding zei dat {apparaat} weer veilig gebruikt kon worden. De volgende ochtend moest ik het toch opnieuw uitschakelen. Kunnen jullie de uitgevoerde reparatie beoordelen?",
        ),
        "onderdelen": (
            "Hier hoeft niemand voor te komen. Voor {apparaat} wil ik één exemplaar van {onderdeel} bestellen. Hebben jullie dat in het magazijn?",
            "Op de oude verpakking van {onderdeel} staat een vervallen nummer. Kunnen jullie helpen de huidige bestelcode voor {apparaat} te achterhalen?",
            "Kan ik reserveren dat {onderdeel} voor {apparaat} tot {moment} voor me klaar ligt? Ik zoek alleen het onderdeel om zelf te monteren.",
        ),
        "facturatie": (
            "De betaalherinnering voor de klus aan {apparaat} is gisteren aangekomen. Ik heb het bedrag al via de bank overgemaakt. Kunnen jullie de ontvangst controleren?",
            "De btw-regel op de factuur is weggevallen in de pdf. Kunnen jullie een leesbare kopie sturen voor de boekhouding?",
            "De factuur is naar een oud verenigingsadres in {plaats} gestuurd. Kunnen jullie alleen het factuuradres corrigeren en de nota opnieuw mailen?",
        ),
    },
}
HANDMATIG = {
    "validatie": (
        "Ik doe de administratie voor onze vereniging. Op een briefje staat jullie naam en de datum {moment}. Niemand weet wat ermee bedoeld is. Kunnen jullie nagaan of er iets openstaat?",
        "Ik heb van de receptie doorgekregen dat ik jullie moet mailen over {apparaat}, maar ik kreeg verder geen uitleg. Wat hebben jullie nodig om dit uit te zoeken?",
        "Er staat alleen ‘dringend terugbellen’ in het gedeelde overdrachtsboek. Het zou over {apparaat} kunnen gaan, maar dat weet ik niet zeker.",
        "Iemand heeft me jullie mailadres gegeven toen we het over {apparaat} hadden. Ik heb het oorspronkelijke bericht niet meer. Kunnen jullie eerst uitzoeken waarom ik jullie moest benaderen?",
        "Ik heb twee losse berichten, één met {moment} en één met {apparaat}. Ik weet niet of ze bij dezelfde zaak horen. Kunnen jullie helpen dit te achterhalen?",
        "Kunnen jullie even meekijken? Ik heb een kopie gekregen met alleen ‘akkoord’ en jullie logo. Op welke aanvraag dit slaat weet ik niet.",
        "Bij de overdracht is gemeld dat jullie nog iets van ons zouden krijgen. Er staat alleen {plaats} bij. Kunnen jullie zeggen waar dit over gaat?",
        "Op het prikbord staat ‘{apparaat} / extern’ en dit mailadres. Ik ben deze week invaller. Weet iemand waar dat over gaat?",
    ),
    "eindtest": (
        "Ik ruim de mailbox van de beheerder op. Ik zie een doorgestuurd bericht van jullie zonder onderwerp of inhoud, alleen een verwijzing naar {plaats}. Is er iets waarop wij nog moeten reageren?",
        "Mijn vader heeft mij gevraagd jullie te mailen als hij weg is. Op het papiertje staat {apparaat} en verder niets. Hoe kunnen jullie achterhalen welke vraag hij had?",
        "Van onze conciërge kreeg ik alleen een schermafbeelding van jullie logo, met ‘nog niet geregeld’ erbij. Ik kan hem niet bereiken. Kunnen jullie nagaan waar het over gaat?",
        "Er staat een verwijzing naar jullie in ons kasboek naast {moment}, maar er is geen bedrag, dossier of omschrijving. Iemand van kantoor wil weten wat er aan de hand is.",
        "Er liggen twee papieren bij {apparaat}. Op het ene staat jullie adres, op het andere ‘nog af te handelen’. Ik weet niet eens wie ze heeft achtergelaten. Waar beginnen we?",
        "Ik krijg een melding dat een oud bericht in jullie portaal is verlopen. Ik kan de inhoud niet meer openen en weet niet of er nog iets van mij verwacht wordt.",
        "Ik neem de werktelefoon over en zie een verzoek om jullie terug te mailen over {apparaat}. De afzender heeft niet laten weten wat er speelt.",
        "In mijn agenda is alleen ‘{plaats}, terugmailen’ ingevuld met jullie adres erbij. Ik kan het oorspronkelijke verzoek niet vinden. Kunnen jullie achterhalen waarvoor dat was?",
    ),
}


def bouw(split, gezien):
    rng = random.Random(f"hermeting-1000-{split}")
    doelen = dict.fromkeys(AFDELINGEN, 165)
    doelen.update(klantenservice=110, handmatig_uitzoeken=65)
    records = []
    for afdeling, aantal in doelen.items():
        for volgnummer in range(aantal):
            stijl = tuple(ONDERWERPEN)[volgnummer % len(ONDERWERPEN)]
            if afdeling == "handmatig_uitzoeken":
                for _ in range(500):
                    index = volgnummer % len(HANDMATIG[split])
                    apparaat = rng.choice(APPARATEN[split])[0]
                    tekst = HANDMATIG[split][index].format(
                        apparaat=apparaat, plaats=rng.choice(PLAATSEN[split]), moment=rng.choice(TIJDEN[split])
                    )
                    record = {
                        "onderwerp": rng.choice(ONDERWERPEN[stijl]).format(apparaat=apparaat, plaats=rng.choice(PLAATSEN[split])),
                        "mail": stijl_toepassen(tekst, rng.choice(CONTEXT[split]), stijl, split, rng),
                        "afdeling": afdeling, "scenario": f"{split}-handmatig-{index + 1:02}",
                        "kenmerken": [stijl, "twijfel"],
                    }
                    sleutel = normaliseer(record["mail"])
                    if sleutel not in gezien:
                        break
                else:
                    raise RuntimeError(f"Te weinig handmatige scenario’s voor {split}.")
            else:
                record, sleutel = maak_routeerbare_mail(split, afdeling, stijl, volgnummer, gezien, rng)
            gezien.add(sleutel)
            records.append(record)
    rng.shuffle(records)
    assert Counter(row["afdeling"] for row in records) == doelen
    return [{"id": f"{split}-1000-{i:04}", **record} for i, record in enumerate(records, 1)]


def maak_routeerbare_mail(split, afdeling, stijl, volgnummer, gezien, rng):
    templates = (*SCENARIOS[split][afdeling], *NIEUWE_SCENARIOS[split][afdeling])
    indices = [
        index for index, template in enumerate(templates)
        if afdeling != "klantenservice" or not any(frase in template for frase in (
            "iets aan de hand", "geen gegevens", "welke info ontbreekt", "Nergens staat waarom",
            "Meer weet ik niet", "Verder zit er niets bij", "allebei evenveel haast",
        ))
    ]
    index = indices[volgnummer % len(indices)]
    for _ in range(500):
        record, _ = maak_mail(split, afdeling, index, stijl, rng, template=templates[index])
        sleutel = normaliseer(record["mail"])
        if sleutel not in gezien:
            return record, sleutel
    raise RuntimeError(f"Te weinig variatie voor {split}/{afdeling}/{index}.")


def main():
    bronnen = (ROOT / "data" / "train-20000.jsonl", DATA / "validatie.jsonl", DATA / "eindtest.jsonl")
    gezien = {
        normaliseer(json.loads(regel)["mail"])
        for bron in bronnen for regel in bron.read_text(encoding="utf-8").splitlines()
    }
    voorafgaande_scenariofamilies = set()
    for split in ("validatie", "eindtest"):
        records = bouw(split, gezien)
        scenariofamilies = {r["scenario"] for r in records}
        assert len(records) == 1_000 and voorafgaande_scenariofamilies.isdisjoint(scenariofamilies)
        voorafgaande_scenariofamilies.update(scenariofamilies)
        (DATA / f"{split}-1000.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
