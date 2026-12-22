"""Visuele rekenvoorbeelden voor de methodepagina’s van de Qwen-vergelijking."""

from html import escape
import json
import struct


def overzicht():
    return '''<figure class="formula-figure">
      <div class="matrix-afbeelding" role="region" aria-label="De geteste methoden in Qwen, horizontaal te bekijken" tabindex="0">
        <img src="../assets/qwen-route.svg" width="1120" height="1160" loading="lazy"
             alt="Prompt tuning voegt invoer toe. Prefix tuning en BitFit werken in attention. IA³, LoRA en QLoRA werken ook in feedforward. Adapterlagen volgen op een blok. We kunnen ook de laatste blokken, het hele model of een aparte uitgang trainen.">
      </div>
      <figcaption><a href="../assets/qwen-route.svg">Open het overzicht op groot formaat</a> ·
        <a href="../#qwen">Lees hoe een transformerblok werkt</a></figcaption>
    </figure>'''


# Eerste betrokken blok, onderdeel binnen of na het blok, uitleg bij de uitvergroting.
PLAATS = {
    "basis": (None, {}, "De bestaande instructie",
              "De prompt vertelt Qwen dat C voor Planning staat. Een andere prompt kan het antwoord veranderen. "
              "De gewichten blijven bij elke mail gelijk."),
    "prompt-tuning": (None, {}, "Vóór blok 1",
                      "We zetten acht geleerde rijen getallen vóór de instructie en de mail. Ze gaan vanaf het begin mee "
                      "door alle 24 blokken. Je kunt ze vergelijken met een vaste extra instructie die alleen uit getallen bestaat."),
    "prefix-tuning": (1, {"attention": "8 extra posities"}, "Bij het terugkijken in elk blok",
                      "Bij ‘maandag’ kan Qwen informatie ophalen uit de eerdere tekst, zoals ‘afspraak’. "
                      "Daarnaast kan het acht geleerde posities raadplegen. Elk blok krijgt zijn eigen set van acht."),
    "bitfit": (1, {"attention": "Vaste getallen optellen"}, "Tijdens het voorbereiden van attention",
               "Stel dat een berekening 0,60 oplevert. Eerst telt Qwen er −0,10 bij op, na training bijvoorbeeld 0,05. "
               "Dat nieuwe getal telt voortaan bij iedere mail mee op diezelfde plek."),
    "ia3": (1, {"attention": "Waarden schalen", "feedforward": "Waarden schalen"}, "Op drie plekken per blok",
            "We vermenigvuldigen tussenwaarden met een geleerde factor. Een factor 2 maakt 0,60 tweemaal zo groot "
            "en laat 0 gewoon 0. Dit gebeurt op twee plekken in attention en één in feedforward."),
    "lora": (21, {"attention": "4 correcties", "feedforward": "3 correcties"}, "Naast een matrix, binnen een blok",
             "Dezelfde invoer gaat tegelijk naar de vaste matrix en naar twee kleine matrices achter elkaar. "
             "We tellen de uitkomsten op. In deze proef gebeurt dat op zeven plekken in elk van de laatste vier blokken. "
             "Zo trainen we 28 paren kleine matrices."),
    "qlora": (21, {"attention": "4 correcties", "feedforward": "3 correcties"}, "Dezelfde 28 plekken als bij LoRA",
              "De vaste matrix en de kleine correctie krijgen dezelfde invoer. QLoRA bewaart de vaste gewichten "
              "tijdens het trainen met minder precisie. Dat bespaart geheugen, al kunnen door het afronden de uitkomsten veranderen."),
    "adapterlagen": (21, {"na": "Extra laag"}, "Direct ná elk van de laatste vier blokken",
                     "Blok 21 levert eerst zijn gewone resultaat. De adapter berekent daaruit een correctie en telt die erbij. "
                     "Blok 22 krijgt de aangepaste waarden. Ook na blok 22, 23 en 24 staat zo’n aparte adapter."),
    "laatste-lagen": (21, {"attention": "Eigen gewichten", "feedforward": "Eigen gewichten"}, "Vanaf blok 21",
                      "Tot en met blok 20 krijgt dezelfde mail precies dezelfde berekening als voorheen. "
                      "Daarna mogen de bestaande gewichten veranderen, zowel bij het terugkijken als bij het bewerken van de gevonden informatie."),
    "volledig": (1, {"attention": "Eigen gewichten", "feedforward": "Eigen gewichten"}, "Van de eerste opzoektabel tot de laatste score",
                 "Ook de getallen die Qwen voor ‘maandag’ opzoekt kunnen veranderen. We trainen de gewichten "
                 "van alle blokken én de tabel die Qwen voor het inlezen en voor de uitvoer gebruikt. De code blijft gelijk."),
    "classificatielaag": (None, {}, "Een eigen uitgang na blok 24",
                          "We gebruiken de getallen waarmee Qwen de tekst heeft verwerkt. Een nieuwe laag geeft daaruit "
                          "elke afdeling een score. Wint Planning, dan hebben we het antwoord al. Qwen hoeft geen letter C te schrijven."),
    "volledig-classificatielaag": (None, {}, "Twee trainingen achter elkaar",
                                   "Eerst trainen we heel Qwen op het voorspellen van de goede letter. Daarna zetten we "
                                   "die versie vast. Alleen de nieuwe uitgang leert nog. Die kiest meteen een afdeling. De kleuren tonen de tweede training."),
}


def route(methode, *, zeven=False):
    vanaf, details, titel, uitleg = PLAATS[methode]
    if zeven and methode == 'classificatielaag':
        uitleg = "Na het lezen maakt een nieuwe laag zeven scores. De hoogste bepaalt de afdeling. Qwen hoeft geen antwoord te schrijven."
    if zeven and methode == 'basis':
        uitleg = "De instructie koppelt ieder trefwoord aan een taak. De gewichten van Qwen blijven vast."
    uitkomst = "‘planning’ → Planning" if zeven else "‘C’ → Planning"
    verwijzing = ('<a href="testplan-inlichtingen.html">Prompt en afdelingstabel</a>' if zeven else
                   '<a href="../assets/qwen-route.svg">De onderzochte methoden in één plaat</a>')
    direct = methode.endswith("classificatielaag")
    invoer = {"prompt-tuning": "8 rijen + tekst", "volledig": "Opzoektabel"}.get(methode, "Instructie + mail")
    balkjes = "".join(
        '<span class="leert"></span>' if vanaf and i >= vanaf else '<span></span>'
        for i in range(1, 25)
    )
    zoom = ""
    if vanaf or methode == "basis":
        delen = [("attention", "Attention", "Context ophalen"), ("feedforward", "Feedforward", "Per positie bewerken"),
                 ("na", "Na het blok", "Doorgeven")]
        vakken = "".join(
            f'<div class="{"leert" if key in details else ""}"><strong>{naam}</strong>{details.get(key, omschrijving)}</div>'
            for key, naam, omschrijving in delen
        )
        zoom = (f'<div class="route-label">Uitvergroot · in elk van de blokken {vanaf or 1} t/m 24</div>'
                f'<div class="route-stappen zoom">{vakken}</div>')
    legenda = {
        "basis": "Alle gewichten staan vast.",
        "volledig": "Groen geeft aan waar we iets trainen. Hier mag elk gewicht veranderen.",
    }.get(methode, "Groen geeft aan waar we iets trainen. De blauwe delen blijven vast.")
    return f'''<figure class="qwen-route">
      <div class="route-label">Voorbeeldmail · “Kan mijn afspraak naar maandag?”</div>
      <div class="route-stappen">
        <div class="{"leert" if methode in ("volledig", "prompt-tuning") else ""}"><strong>Invoer</strong>{invoer}</div>
        <div class="route-midden"><strong>24 transformerblokken</strong>
          <div class="route-balkjes" aria-hidden="true">{balkjes}</div>
          <div class="route-nummers" aria-hidden="true"><span>1</span><span>12</span><span>24</span></div>
        </div>
        <div class="{"leert" if direct or methode == "volledig" else ""}">
          <strong>{("7 afdelingsscores" if zeven else "6 afdelingsscores") if direct else "Volgend token"}</strong>
          {"Direct Planning" if direct else uitkomst}
        </div>
      </div>{zoom}
      <p><strong>{titel}</strong> {uitleg}</p>
      <figcaption>{legenda} Planning is hier het gewenste antwoord.
        {verwijzing} · <a href="../#qwen">Hoe werkt een blok?</a>
      </figcaption>
    </figure>'''


LO_RA_RANG = (
    "A maakt acht tussenwaarden omdat ik voor rang 8 heb gekozen. Rang is een instelling. Een grotere rang geeft "
    "de correctie meer ruimte, met meer trainbare gewichten. De acht tussenwaarden zijn interne getallen. Dit filter "
    "kiest uit zes afdelingen. In het voorbeeld krijgt A dezelfde invoer als de oorspronkelijke matrix W. "
    "B rekent de acht waarden terug naar dezelfde breedte als de uitvoer van W. De twee uitkomsten worden opgeteld "
    "en gaan verder door het blok."
)

LES = {
    "basis": (
        "Wat gebeurt er in die 24 blokken?",
        (
            "Denk aan een functie die een rij getallen per token binnenkrijgt en evenveel rijen teruggeeft. Elk blok draait dezelfde code met zijn eigen gewichten. De uitvoer van blok 1 is de invoer van blok 2. Zo gaan we door tot en met blok 24.",
            "Eerst haalt attention informatie uit de tekst. Bij ‘maandag’ kan ‘afspraak’ meewegen. Vier matrices helpen daarbij. Q beschrijft waar een positie naar zoekt, K waar andere posities bij passen en V welke informatie ze kunnen doorgeven. O combineert wat er is opgehaald.",
            "Daarna verwerkt feedforward elke positie apart. Eén matrix maakt een grotere rij tussenwaarden, een tweede helpt bepalen wat daarvan wordt doorgelaten en de derde brengt de rij terug tot 896 waarden. Beide onderdelen tellen hun bijdrage bij de bestaande rij op.",
            "Dat zijn zeven grote matrices per blok, samen 168. Na het laatste blok gebruikt Qwen dezelfde tabel waarmee het de tokens inlas. Nu rekent het daarmee uit hoe goed elk volgend token past. We hopen dat de letter C de hoogste score krijgt.",
        ),
        (
            ("vast", "Opzoektabel", "Ieder invoertoken wordt 896 waarden", (("0,12", "−0,07", "…"),)),
            ("vast", "24 transformerblokken", "Vier matrices voor attention, drie voor feedforward", (("24 × 7", "=", "168"),)),
            ("vast", "Uitvoer voor tokens", "Dezelfde opzoektabel geeft scores", (("A", "B", "C", "…"),)),
        ),
        "Een voorbeeldroute. Qwen geeft uiteindelijk één volgende tokenkeuze, zoals C voor Planning.",
    ),
    "qlora": (
        "Hoe past dezelfde training in minder geheugen?",
        (
            "Bij gewone LoRA bewaar je veel getallen voor het vaste deel van Qwen. QLoRA bewaart in onze proef per gewicht een code van vier bits. Dat geeft zestien mogelijke codes. Een groep van 64 gewichten deelt twee getallen die bepalen waar die zestien waarden beginnen en hoe groot de afstand ertussen is.",
            "De training gebruikt die afgeronde basis om de correcties te leren. Voor Ollama rekenen we de codes terug naar getallen en voegen we de geleerde correcties toe. Het uiteindelijke bestand gebruikt hier 16 bits per gewicht. Het geheugenvoordeel van deze proef zit dus in de training.",
        ),
        (
            ("vast", "4-bits basismatrix", "Uitkomst met de afgeronde gewichten", (("0,60",),)),
            ("trainbaar", "Correctie van A en B", "De kleine matrices voegen hier 0,07 toe", (("+0,07",),)),
            ("uitvoer", "Samen verder", "Deze waarde gaat verder door het blok", (("0,67",),)),
        ),
        "De twee berekeningen gebruiken dezelfde invoer. De getallen zijn voorbeelden. De optelling gebeurt per uitvoerwaarde.",
    ),
    "laatste-lagen": (
        "Wat verandert er in blok 21?",
        (
            "Stel dat één getal in de invoer van blok 21 gelijk is aan 2. Een gewicht van 0,30 laat dat getal voor 0,60 meetellen. Na de training kan het gewicht 0,35 zijn. Dezelfde invoer telt dan voor 0,70 mee. Ook blok 22 ontvangt daardoor andere getallen.",
            "We trainen in die laatste vier blokken zowel de matrices als de kleinere instellingen voor het optellen en op schaal brengen van waarden. De tabel waarmee Qwen tokens inleest en uitvoerscores berekent, blijft vast.",
        ),
        (
            ("vast", "Blokken 1–20", "De oorspronkelijke matrices blijven staan", (("W", "b", "…"),)),
            ("trainbaar", "Blokken 21–24", "Gewicht vóór en na training", (("0,30", "→", "0,35"),)),
            ("uitvoer", "Nieuwe bijdrage", "Invoerwaarde 2 vermenigvuldigd met het nieuwe gewicht", (("2", "× 0,35", "= 0,70"),)),
        ),
        "De getallen zijn illustratief. De vorm van de matrix en de positie van het blok blijven gelijk.",
    ),
    "volledig": (
        "Wat kan er al vóór blok 1 veranderen?",
        (
            "De tabel waarin Qwen een token opzoekt heeft 151.936 rijen van 896 getallen. Bij volledig finetunen mag de training ook die getallen wijzigen. Dat werkt op twee plekken door. Qwen gebruikt dezelfde tabel aan het begin om de tekst in te lezen en aan het eind om de volgende tokens te beoordelen.",
            "Het voorbeeld hieronder volgt twee gewichten in verschillende blokken. Allebei mogen ze veranderen. In het echte model werken veel van zulke getallen tegelijk mee.",
        ),
        (
            ("trainbaar", "Token-embedding", "De invoertabel wordt meegetraind", (("151.936", "×", "896"),)),
            ("trainbaar", "Vroege en late blokken", "Gewichten op verschillende posities kunnen schuiven", (("0,40", "→", "0,45"), ("0,50", "→", "0,60"))),
            ("uitvoer", "Nieuwe waarden, dezelfde route", "Vereenvoudigd voorbeeld met invoerwaarde 1", (("1 × 0,45", "× 0,60", "= 0,27"),)),
        ),
        "De getallen illustreren het effect van twee aangepaste gewichten. De uitvoer blijft een score per token.",
    ),
    "bitfit": (
        "Wat is een bias?",
        (
            "Neem één rij van een matrix. De berekening met de mail levert een getal op. Bij sommige matrices telt Qwen daar nog een vaste waarde bij op. Die extra waarde heet de bias. Elke rij heeft dan zijn eigen bias.",
            "We trainen alleen die extra getallen bij drie matrices van attention. Die helpen bepalen waar een positie naar zoekt (Q), welke posities daarbij passen (K) en wat ze kunnen doorgeven (V). De matrices zelf blijven gelijk.",
        ),
        (
            ("vast", "Matrix W", "De bijdrage van de invoer blijft gelijk", (("0,60",),)),
            ("trainbaar", "Bias b", "Een startwaarde per uitvoer", (("−0,10", "→", "+0,05"),)),
            ("uitvoer", "Dezelfde optelling", "De uitvoer van de matrixrij verandert met de bias", (("0,60", "+ 0,05", "= 0,65"),)),
        ),
        "Voorbeeld van één rij van een lineaire bewerking. Ieder biasgewicht verschuift één uitvoerwaarde.",
    ),
    "ia3": (
        "Wat doet zo’n factor met een mail?",
        (
            "Qwen berekent eerst de gewone tussenwaarden. Wij leren per waarde een factor die voor elke mail dezelfde blijft. Alle factoren beginnen op 1, zodat het model aan het begin dezelfde uitkomsten geeft als voorheen.",
            "In attention schalen we de getallen waarmee een positie gevonden kan worden (K) en de informatie die ze doorgeeft (V). In feedforward schalen we de waarden vlak voordat de laatste matrix ze terugbrengt naar 896 getallen. We kunnen de factoren voor Ollama al in de gewichten verwerken.",
        ),
        (
            ("vast", "Bestaande projectie", "Twee uitvoerwaarden van bijvoorbeeld V", (("2,00", "−1,00"),)),
            ("trainbaar", "Factor per positie", "128 factoren bij K of V en 4.864 bij de laatste matrix van feedforward", (("× 1,25", "× 0,50"),)),
            ("uitvoer", "Geschaalde uitvoer", "De twee posities worden apart vermenigvuldigd", (("2,50", "−0,50"),)),
        ),
        "Illustratieve berekening aan de uitvoer van een value-projectie. Bij down gebeurt de schaal juist vóór de matrix.",
    ),
    "adapterlagen": (
        "Wat doet de extra laag na een blok?",
        (
            "De adapter neemt voor ieder token de 896 getallen uit het blok en vat ze samen in 32 getallen. Een vaste functie, GELU, dempt onder meer negatieve waarden. Daarna maakt een tweede matrix van die 32 getallen weer 896 getallen. Zo kunnen we de correctie positie voor positie bij de oorspronkelijke rij optellen.",
            "LoRA kan zijn correctie vooraf verwerken in een bestaande matrix. De extra rekenfunctie in deze adapter moet bij iedere mail opnieuw draaien. Daarom gebruiken we voor deze proef een lokale MLX-server.",
        ),
        (
            ("vast", "Uit het blok", "Voorbeeld met twee waarden", (("2,00", "−1,00"),)),
            ("trainbaar", "Extra laag", "De adapter berekent twee correcties", (("+0,421", "−0,210"),)),
            ("uitvoer", "Na de correctie", "Voeg de correctie toe per positie", (("2,421", "−1,210"),)),
        ),
        "In de proef heeft de adapter voor elk token 896 invoerwaarden, 32 tussenwaarden en 896 correcties.",
    ),
    "prompt-tuning": (
        "Waar staan die acht rijen?",
        (
            "De tekst van onze instructie blijft gelijk. Nadat Qwen voor elk token de bijbehorende rij van 896 getallen heeft opgezocht, voegen we vooraan acht even brede rijen toe. Bij iedere trainingsstap mogen alleen de getallen in die acht rijen veranderen.",
            "Hoe geef je getallen mee aan een tekst-API? In deze proef slaan we de acht rijen voor Ollama op bij acht gereserveerde tokens. Ons programma zet die tokens vóór de tekst. Zo zoekt Ollama vanzelf de aangeleerde rijen op.",
        ),
        (
            ("trainbaar", "Zachte prompt", "Acht nieuwe rijen van 896 waarden", (("0,12", "−0,07", "…"), ("0,04", "0,21", "…"))),
            ("vast", "Daarna de mailtokens", "De bestaande embeddingtabel levert hun rijen", (("tok 1", "tok 2", "tok 3", "…"),)),
            ("uitvoer", "De hele reeks naar blok 1", "De acht nieuwe posities staan vóór de rest", (("p₁ … p₈", "→", "t₁ … tₙ"),)),
        ),
        "De getallen zijn illustratief. De getoonde uitsnede bevat twee van de acht geleerde rijen.",
    ),
    "prefix-tuning": (
        "Wat kan een blok extra raadplegen?",
        (
            "Stel dat de positie van ‘maandag’ terugkijkt. Voor elke eerdere positie zijn twee dingen beschikbaar. Een sleutel (key) helpt bepalen hoe goed die positie past. De bijbehorende inhoud (value) levert de informatie die het blok kan meenemen. Hoe beter de sleutel past, hoe meer die inhoud kan meetellen.",
            "Per blok trainen we acht extra paren van sleutels en inhoud, naast de informatie uit de mail. Die paren liggen na de training klaar voor iedere volgende mail. Bij prompt tuning voegen we alleen aan het begin rijen toe. Hier heeft zelfs blok 24 een eigen set.",
        ),
        (
            ("vast", "Attention van een mailtoken", "Een query krijgt scores voor de aanwezige keys", (("query", "→", "scores"),)),
            ("trainbaar", "Extra keys en values", "Acht posities voor ieder van de 24 blokken", (("K₁ … K₈",), ("V₁ … V₈",))),
            ("uitvoer", "Gewogen som", "Voorbeeldbijdrage van twee waarden naar één positie", (("0,75 × 2", "+ 0,25 × 4", "= 2,50"),)),
        ),
        "Het voorbeeld verdeelt de aandacht over twee posities. In een echt blok tellen ook de eigen keys en values van de mail mee.",
    ),
    "classificatielaag": (
        "Hoe krijgt Planning een eigen score?",
        (
            "Na blok 24 heeft Qwen per token 896 getallen. We nemen het gemiddelde van alle rijen en leggen de laatste rij ernaast. Zo krijgen we voor elke mail 1.792 getallen, ook als de ene mail drie regels telt en de andere maar drie woorden. We brengen de waarden op een vergelijkbare schaal met gegevens uit de trainingsset.",
            "De nieuwe laag is een tabel met één rij per afdeling. Elke rij leert hoe sterk de 1.792 waarden meetellen en krijgt één extra getal, de bias. In het rekenvoorbeeld tonen we twee van die gewichten voor Planning. De hoogste van de zes scores bepaalt de eerste keuze.",
            "Pas daarna controleert onze applicatie of de score hoog genoeg is om de mail door te sturen. De drempel is een regel in de applicatie en staat los van de training van deze laag.",
        ),
        (
            ("vast", "Qwen-kenmerken", "Gemiddelde en laatste token naast elkaar", (("896", "+ 896", "= 1.792"),)),
            ("trainbaar", "Classificatiematrix", "Zes rijen. Een uitsnede van de rij voor Planning", (("0,80", "−0,30", "…"), ("+ 0,10", "bias", "…"))),
            ("uitvoer", "Zes afdelingsscores", "De grootste score bepaalt de eerste afdelingskeuze", (("A", "B", "C", "D", "E", "F"),)),
        ),
        "De gewichten zijn illustratief. De matrix geeft een afdelingsscore rechtstreeks, zonder een antwoordletter te genereren.",
    ),
}


def diagram(blokken, bijschrift, *, parallel=False):
    kaarten = []
    for stijl, kop, tekst, rijen in blokken:
        waarden = "".join("<tr>" + "".join(f"<td>{escape(cel)}</td>" for cel in rij) + "</tr>" for rij in rijen)
        kaarten.append(
            f'<div class="matrix-stap {stijl}"><strong>{escape(kop)}</strong><p>{escape(tekst)}</p>'
            f'<table aria-label="{escape(kop)}"><tbody>{waarden}</tbody></table></div>'
        )
    stijl = "matrix-route parallel" if parallel else "matrix-route"
    return (f'<figure class="matrix-uitleg"><div class="{stijl}">{"".join(kaarten)}</div>'
            f'<figcaption>{escape(bijschrift)}</figcaption></figure>')


GEWICHTEN = {
    "lora": ("model.layers.23.self_attn.q_proj.lora_a", "LoRA-matrix A, getransponeerd opgeslagen"),
    "qlora": ("model.layers.23.self_attn.q_proj.lora_a", "LoRA-matrix A, getransponeerd opgeslagen"),
    "laatste-lagen": ("model.layers.23.self_attn.q_proj.weight", "Querymatrix in het laatste blok"),
    "volledig": ("model.layers.0.self_attn.q_proj.weight", "Querymatrix in het eerste blok"),
    "bitfit": ("model.layers.0.self_attn.q_proj.bias", "Bias van de queryprojectie in het eerste blok"),
    "ia3": ("model.layers.0.self_attn.v_proj.factor", "Schaalfactoren voor values in het eerste blok"),
    "adapterlagen": ("model.layers.23.omlaag.weight", "Omlaag-matrix van de laatste adapter"),
    "prompt-tuning": ("prompt", "Geleerde invoerwaarden"),
    "prefix-tuning": ("prefix_keys", "De eerste key-head van het eerste blok"),
    "classificatielaag": ("laag.weight", "Classificatiematrix"),
}


def gewichtsuitsnede(methode, checkpoint, bijschrift=None):
    if checkpoint is None or methode not in GEWICHTEN or not checkpoint.is_file():
        return ""
    naam, uitleg = GEWICHTEN[methode]
    with checkpoint.open("rb") as bestand:
        headerlengte, = struct.unpack("<Q", bestand.read(8))
        info = json.loads(bestand.read(headerlengte)).get(naam)
        if not info or info["dtype"] not in {"F16", "BF16", "F32"}:
            return ""
        breedte = info["shape"][-1]
        aantal_rijen = min(3, info["shape"][-2]) if len(info["shape"]) > 1 else 1
        aantal_kolommen = min(4, breedte)
        dtype = info["dtype"]
        bytes_per_getal = 4 if dtype == "F32" else 2
        start = 8 + headerlengte + info["data_offsets"][0]
        rijen = []
        for rij in range(aantal_rijen):
            bestand.seek(start + rij * breedte * bytes_per_getal)
            data = bestand.read(aantal_kolommen * bytes_per_getal)
            if dtype == "BF16":
                data = b"".join(b"\0\0" + data[i:i + 2] for i in range(0, len(data), 2))
            code = "e" if dtype == "F16" else "f"
            waarden = struct.unpack(f"<{aantal_kolommen}{code}", data)
            rijen.append(tuple(f"{waarde:.5f}".replace(".", ",") for waarde in waarden))
    vorm = " × ".join(str(dim) for dim in info["shape"])
    return diagram(
        (("trainbaar", uitleg, f"Vorm {vorm}. De eerste waarden uit het opgeslagen checkpoint.", rijen),),
        bijschrift or "Dit zijn werkelijke gewichten uit de proef. Het rekenvoorbeeld hierboven gebruikt kleine, afgeronde voorbeeldgetallen.",
    )


def methode_uitleg(methode, checkpoint=None):
    if methode == "lora":
        return f'''
        <section class="chapter"><h2>Hoe de correctie naast een Qwen-matrix werkt</h2>
          <p>{LO_RA_RANG}</p>
          <p>W in de afbeelding is één matrix in één Qwen-blok. De adapter ontvangt dezelfde invoer als W.
          De uitkomst van W en de correctie van de adapter tel je bij elkaar op. De volgende berekening
          in het blok gebruikt die som.</p>
          <figure class="formula-figure">
            <div class="matrix-afbeelding" role="region" aria-label="Gewichtsmatrices, horizontaal te bekijken" tabindex="0">
            <img src="../assets/qwen-lora-gewichten.svg" width="1100" height="1000" loading="lazy"
                 alt="Dezelfde invoer gaat naar W en naar A. A maakt acht waarden. B rekent terug naar 896 waarden. De uitkomsten van W en B worden opgeteld.">
            </div>
            <figcaption>Echte gewichten uit de gebruikte Qwen-adapter. De figuur volgt één berekening in één projectie.</figcaption>
          </figure>
          <p>De oorspronkelijke matrix en de adapter zijn bij deze proef vóór de Ollama-export samengevoegd.
          In het geëxporteerde model is de aangepaste matrix rechtstreeks opgeslagen.</p>
        </section>'''.strip()
    kop, paragrafen, blokken, bijschrift = LES[methode]
    inhoud = "".join(f"<p>{escape(paragraaf)}</p>" for paragraaf in paragrafen)
    referentie = (
        '<p><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json">Modelconfiguratie van Qwen</a></p>'
        if methode == "basis" else '<p><a href="basis.html">Bekijk waar deze berekening in Qwen zit.</a></p>'
    )
    uitsnede = gewichtsuitsnede(methode, checkpoint)
    voorbeeld = diagram(blokken, bijschrift, parallel=methode == "qlora")
    return f'<section class="chapter"><h2>{escape(kop)}</h2>{inhoud}{voorbeeld}{uitsnede}{referentie}</section>'
