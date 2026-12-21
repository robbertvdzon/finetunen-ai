"""Trainingsgroepen met hetzelfde defect en verschillende klantvragen."""

import random

from maak_dataset import AFDELINGEN

SITUATIES = (
    ("wasdroger", "De was komt er klam uit en het programma duurt ineens langer.", "het deurfilter"),
    ("vaatwasser", "Het water maakt de borden wel nat, maar het eten blijft erop zitten.", "de bovenste sproeier"),
    ("bakoven", "De temperatuur zakt zodra we het bakpapier erin leggen.", "de deurrand"),
    ("koelkast", "De dranken in het deurvak worden soms warm.", "de deurhouder"),
    ("stoomoven", "Bij stomen komt er water langs de handgreep naar buiten.", "de stoomschaal"),
    ("vrieskist", "Er vormt zich een dikke ijsrand rondom het deksel.", "het dekselscharnier"),
    ("wasmachine", "Het spoelen komt niet op gang als de trommel vol zit.", "het wasmiddelbakje"),
    ("gasfornuis", "Bij een kleine pit blijft de vlam niet stabiel.", "de branderdop"),
    ("inductieplaat", "Wanneer beide zones aanstaan gaat de rechter ineens uit.", "het aansluitblok"),
    ("koffiemachine", "De espresso loopt de eerste seconden langs de koffiehouder.", "de afdichtring"),
    ("broodbakmachine", "De mengarm staat stil zodra het deeg zwaarder wordt.", "de kneedhaak"),
    ("keukenmixer", "De motor bromt steeds zodra ik de snelheid hoger zet.", "de mengkom"),
    ("afzuigkap", "De motor stopt boven de laagste stand.", "het rooster"),
    ("stofzuiger", "Bij het draaien zakt de zuigkracht ineens weg.", "het opzetstuk"),
    ("robotstofzuiger", "Hij draait bij de drempel telkens om zijn eigen as.", "het zwenkwiel"),
    ("combimagnetron", "Het programma pauzeert steeds wanneer er een schaal in staat.", "de draaiplateauhouder"),
    ("strijkstation", "Na een tijdje stomen verschijnen er druppels op de kleding.", "de ontkalkcassette"),
    ("wijnkoeler", "De kamer wordt koeler dan de ingestelde temperatuur.", "de deurstrip"),
    ("airfryer", "De lade gaat moeilijk in de behuizing als die nog warm is.", "het bakmandje"),
    ("contactgrill", "De bovenste plaat blijft koud als de onderste al op temperatuur is.", "de bovenplaat"),
)

VRAGEN = {
    "klantenservice": (
        "Ik wil het voorlopig alleen vergelijken. Doen jullie onderzoek tegen een vast bedrag?",
        "Hoe zit het in het algemeen met de onderdelen en werkuren in jullie garantie?",
        "Kan een bedrijf met een abonnement bij jullie terecht? Het herstel hoeft nog niet geboekt te worden.",
        "Nemen jullie ook apparaten aan die van buiten Nederland zijn meegenomen?",
        "Ik ben voor iemand aan het uitzoeken hoe een huisbezoek bij jullie werkt.",
        "Rekenen jullie voorrijkosten als we na het onderzoek afzien van herstel?",
        "Er is ook een oude nota die niet klopt. Beide vragen zijn even belangrijk. Wie kan me helpen bepalen waar ik moet beginnen?",
        "We weten nog niet of dit voor de verhuurder of voor onszelf is. Kan iemand dat met ons uitzoeken?",
        "Waar kan ik nalezen welke bouwjaren jullie nog aannemen?",
        "Kunnen jullie me eerst vertellen wat ik moet aanleveren voor een inschatting?",
    ),
    "nieuwe_reparaties": (
        "Jullie zijn hiervoor nog nooit langs geweest. Kan ik het laten oplossen?",
        "We hebben toestemming om het te laten maken. Komt er iemand van jullie naar kijken?",
        "Er is nog geen klus geopend. Mag ik bij deze een bezoek aanvragen?",
        "Iemand bood een onderdeel aan, maar wij willen dat jullie het apparaat nakijken en maken.",
        "Ik kan niets invoeren in het webformulier. Graag via deze mail aanmelden.",
        "We hadden een andere monteur gevraagd. Niemand heeft iets gerepareerd. Kunnen jullie het overnemen?",
        "We kiezen voor herstel. Geef maar door wanneer iemand de eerste keer kan komen.",
        "Heeft geen haast, alleen wil ik dit nu wel door jullie laten repareren.",
        "We hebben eerder een handleiding gekregen. Het resetten hielp niet. Ik wil iemand aan huis.",
        "Een kennis denkt aan een los onderdeel. Ik wil de storing eerst professioneel laten verhelpen.",
    ),
    "planning": (
        "De afspraak loopt al. De beheerder wil weten op welke dag hij toegang moet geven.",
        "De dienst is al besteld. Willen jullie de afspraak die in mijn agenda staat een uur later zetten?",
        "Er staat een vervolgbezoek voor ons in de agenda. Dan zijn we weg. Lukt het de ochtend erna?",
        "De monteur moet voor de geboekte klus aanbellen bij het buurpand. Willen jullie dat toevoegen?",
        "De datum staat vast maar op de bevestiging staat nog het oude huisnummer. Willen jullie de afspraakgegevens wijzigen?",
        "Ik las de sms verkeerd. Voor de afspraak die er al staat wil ik weten of het 's morgens is.",
        "De storing is spontaan opgehouden. Ik wil daarom het beloofde bezoek laten vervallen.",
        "Jullie komen dit kwartaal terug. Ik wil graag weten of de ochtend of middag gereserveerd is.",
        "Is het bestaande bezoek nog bevestigd? Wij regelen iemand die de deur openhoudt.",
        "De reparatie staat ingepland. Kan die via de ingang zonder trappen?",
    ),
    "nazorg": (
        "Sinds jullie laatste reparatie is het probleem terug. Willen jullie de uitgevoerde klus nalopen?",
        "Eerst was alles goed na het bezoek. Na twee beurten gebeurde het weer. Mag dit onder hetzelfde dossier verder?",
        "Er staat nog geen vervolgbezoek. Ik meld dit omdat het probleem direct na jullie herstel weer opdook.",
        "Het onderdeel zelf hoef ik niet los te hebben. Ik wil dat jullie het werk van de vorige keer beoordelen.",
        "Op de bon staat dat de storing weg is. In de praktijk was hij binnen een dag terug.",
        "De monteur zei dat ik bij terugkeer van de storing op dezelfde mail mocht reageren. Hierbij.",
        "We gebruikten het na jullie ingreep pas gisteren weer. Het euvel is er nog. Kunnen jullie die reparatie oppakken?",
        "Willen jullie de herstelopdracht weer in behandeling nemen? Het apparaat kwam werkend terug, maar viel opnieuw uit.",
        "De factuur is in orde. Sinds het werk van jullie monteur is deze klacht er bij gekomen. Graag de ingreep controleren.",
        "Ik zoek geen nieuwe offerte. Het bezoek was al klaar gemeld en dit is hetzelfde defect.",
    ),
    "onderdelen": (
        "Ik plaats het zelf. Kan ik alleen {onderdeel} bij jullie krijgen?",
        "Ik wil uitsluitend {onderdeel} bestellen. Hebben jullie er nog een op de plank?",
        "We hoeven geen bezoek. Laat weten welke uitvoering van {onderdeel} past en of jullie die leveren.",
        "Jullie zouden {onderdeel} nasturen. Is er al een verzendmelding?",
        "De geleverde vervanging is net te klein. Kunnen jullie de juiste versie van {onderdeel} opsturen?",
        "De installatie laat ik door iemand anders doen. Hoelang is de levertijd van {onderdeel}?",
        "Ik zoek alleen {onderdeel}, ook tweedehands is goed. Hebben jullie iets liggen?",
        "In het doosje zat een verkeerd artikel. Ik wacht nog op {onderdeel}.",
        "We willen het zelf proberen. Is {onderdeel} per stuk verkrijgbaar?",
        "Voor deze storing heb ik al hulp. Kan ik {onderdeel} van mijn bestelling komen ophalen?",
    ),
    "facturatie": (
        "Dit staat los van de storing. Op jullie factuur staat een dubbele regel. Kunnen jullie die corrigeren?",
        "Kan ik een afschrift van de al betaalde rekening ontvangen voor de administratie?",
        "Het bezoek hoeft niet te veranderen. Willen jullie op de bestaande nota de juiste bedrijfsnaam zetten?",
        "De terugbetaling staat volgens jullie op mijn rekening, maar ik kan die nergens vinden. Willen jullie de betaling nakijken?",
        "Mijn betaling bevat een verkeerd kenmerk. Kunnen jullie die aan de bestaande rekening koppelen?",
        "Op de nota zijn meer werkuren gerekend dan op mijn werkbon staan. Graag even nakijken.",
        "Ik heb al betaald, maar kreeg opnieuw een betaalherinnering. Is de overboeking wel verwerkt?",
        "Ik wil voor mijn verzekering een specificatie van het bedrag op de factuur.",
        "Er staat een bedrag voor {onderdeel} op de rekening dat ik niet kan plaatsen. Waar is dat voor?",
        "Wanneer maken jullie het tegoed van de creditnota over?",
    ),
}

ONDERWERPEN = ("", "Re: vraag", "bericht over de {apparaat}", "even checken", "", "nog even hierover")


def contrastmails():
    rng = random.Random(20261222)
    mails = []
    for groep, (apparaat, defect, onderdeel) in enumerate(SITUATIES, 1):
        for nummer in range(10):
            # Alle afdelingen delen binnen de groep dezelfde storingszin, opmaak en onderwerp.
            onderwerp = rng.choice(ONDERWERPEN).format(apparaat=apparaat)
            vorm = rng.choice(("normaal", "kort", "antwoord", "vraag-eerst"))
            for afdeling in AFDELINGEN:
                vraag = VRAGEN[afdeling][nummer].format(onderdeel=onderdeel)
                tekst = f"Het gaat om onze {apparaat}. {defect}"
                if vorm == "kort":
                    mail = f"{tekst.lower()}\n{vraag.lower()}"
                elif vorm == "antwoord":
                    mail = f"{vraag}\n\n> {tekst}"
                elif vorm == "vraag-eerst":
                    mail = f"{vraag}\n{tekst}"
                else:
                    mail = f"Hoi,\n{tekst} {vraag}\nGroet"
                mails.append({
                    "id": f"grens-{groep:02}-{nummer:02}-{afdeling}",
                    "onderwerp": onderwerp, "mail": mail, "afdeling": afdeling,
                })
    return mails
