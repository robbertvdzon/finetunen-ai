"""Handgeschreven grensgevallen met bijbehorende verwachte route."""

CONTRASTEN = {
    "validatie": [
        ("v-oven", "planning", "oven vrijdag", "Sinds jullie bezoek wordt de oven weer niet goed warm. Jullie komen vrijdag terug. Kunnen we dat naar maandag verplaatsen?"),
        ("v-oven", "nazorg", "oven vrijdag", "Sinds jullie bezoek wordt de oven weer niet goed warm. We hebben nog geen vervolgafspraak. Willen jullie de reparatie nalopen?"),
        ("v-kosten", "klantenservice", "vraagje kosten", "Ik overweeg reparatie van mijn droger. Zijn er altijd voorrijkosten, ook als ik besluit hem daarna niet te laten maken?"),
        ("v-kosten", "facturatie", "vraagje kosten", "Ik heb mijn droger laten repareren. Op de rekening staat voorrijden twee keer. Willen jullie die regel corrigeren?"),
        ("v-foto", "klantenservice", "", "fw: deze bedoel ik. foto staat er niet bij zie ik. geen idee wat er kapot is graag ff bellen"),
        ("v-foto", "nieuwe_reparaties", "", "fw: deze bedoel ik. foto staat er niet bij zie ik. droger draait wel maar wordt niet warm. is eerste keer. willen jullie m maken"),
    ],
    "eindtest": [
        ("t-vaatwasser", "planning", "Re: bovenste korf", "Boven wordt de vaat weer niet schoon sinds de reparatie. De tweede afspraak is al ingepland op dinsdag. Kunnen jullie die verplaatsen?"),
        ("t-vaatwasser", "nazorg", "Re: bovenste korf", "Boven wordt de vaat weer niet schoon sinds de reparatie. Kunnen jullie de reparatie opnieuw bekijken? Ik heb nog geen vervolgafspraak."),
        ("t-vaatwasser", "nieuwe_reparaties", "Re: bovenste korf", "Boven wordt de vaat niet schoon. Dit is de eerste keer dat ik jullie hierover mail. Willen jullie langskomen?"),
        ("t-klep", "onderdelen", "kapotte klep", "De klep van de magnetron sluit niet. Ik heb zelf iemand die hem kan maken. Kunnen jullie alleen het veertje sturen?"),
        ("t-klep", "nieuwe_reparaties", "kapotte klep", "De klep van de magnetron sluit niet. Ik weet niet of het aan het veertje ligt. Graag iemand sturen om hem te herstellen."),
        ("t-boeking", "planning", "wijziging", "Op de werkbon staat het oude adres. De monteur moet vrijdag op het nieuwe adres aanbellen. Willen jullie het bezoek aanpassen? De rekening is in orde."),
        ("t-boeking", "facturatie", "wijziging", "Op de werkbon staat het goede adres. Op de rekening staat het oude adres. Willen jullie de nota aanpassen? Het ingeplande bezoek blijft gewoon staan."),
        ("t-wat", "klantenservice", "", "hij is er weer mee gekapt\nik weet niet wat we hadden afgesproken. wil iemand me ff helpen uitzoeken wat ik moet doorgeven"),
        ("t-wat", "nazorg", "", "hij is er weer mee gekapt\njullie hadden gister de koffiemachine gemaakt en t maalwerk stopt alweer. wil iemand de klus weer openen"),
        ("t-prijs", "klantenservice", "bedrag", "Hoe komen jullie aan het bedrag voor een onderzoek? Ik wil weten hoe een eerste bezoek werkt voordat ik iets boek."),
        ("t-prijs", "facturatie", "bedrag", "Hoe komen jullie aan het bedrag voor het onderzoek op mijn factuur? Ik wil alleen die afrekening laten controleren."),
        ("t-gemengd", "klantenservice", "twee dingen", "Kunnen jullie iemand sturen voor de vriezer? En ik wil ook de factuur voor de droger laten aanpassen. Het ene is even dringend als het andere. Kunnen jullie mij laten weten bij wie ik voor allebei moet zijn?"),
        ("t-afhaal", "onderdelen", "ophalen", "Mijn bestelling van de groentelade is klaar. Mag iemand anders die namens mij ophalen? Er komt geen monteur."),
    ],
}
