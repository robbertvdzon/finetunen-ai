"""Visuele rekenvoorbeelden voor de methodepagina’s van de Qwen-vergelijking."""

from html import escape
import json
import struct


ARCHITECTUUR = (
    "Qwen2.5 0,5B Instruct heeft 24 transformerblokken. Per token begint het met 896 waarden. "
    "Ieder blok heeft vier matrices voor attention (Q, K, V en O) en drie voor zijn feedforward-netwerk "
    "(gate, up en down). Dat zijn samen 168 projectiematrices in de blokken, plus de token-embeddingtabel. "
    "Qwen gebruikt die laatste tabel ook om aan het eind scores voor de mogelijke volgende tokens te berekenen. "
    "Normalisaties en bias-termen hebben daarnaast eigen gewichten."
)

LO_RA_RANG = (
    "A maakt acht tussenwaarden omdat ik voor rang 8 heb gekozen. Rang is een instelling. Een grotere rang geeft "
    "de correctie meer ruimte, met meer trainbare gewichten. De acht tussenwaarden zijn interne getallen. Dit filter "
    "kiest uit zes afdelingen. In het voorbeeld krijgt A dezelfde invoer als de oorspronkelijke matrix W. "
    "B rekent de acht waarden terug naar dezelfde breedte als de uitvoer van W. De twee uitkomsten worden opgeteld "
    "en gaan verder door het blok."
)

LES = {
    "basis": (
        "Van e-mail naar antwoordletter",
        (
            ARCHITECTUUR,
            "In FizzBuzz doet W₁ het werk van invoer naar verborgen laag en W₂ van verborgen laag naar de uitvoer. "
            "In Qwen doet elk blok meerdere van zulke omzettingen. Attention weegt informatie van eerdere tokens mee. "
            "Het feedforward-deel bewerkt daarna de waarden per token. Via restverbindingen telt elk blok een "
            "bewerking op bij zijn invoer. Aan het eind kiest de bestaande prompt een letter uit de tokenscores.",
            "Een blok ligt op de route die de gegevens door het model afleggen. Een trainingsstap verwerkt bij ons "
            "acht mails voordat de optimizer de gewichten bijstelt. Een trainingsronde bevat 2.500 stappen over "
            "20.000 mails. Bij het beantwoorden van een mail doorloopt Qwen zijn 24 blokken met de opgeslagen gewichten.",
        ),
        (
            ("vast", "Embedding", "Ieder invoertoken wordt 896 waarden", (("0,12", "−0,07", "…"),)),
            ("vast", "24 transformerblokken", "Per blok attention en feedforward", (("Q", "K", "V", "O"), ("gate", "up", "down", "…"))),
            ("vast", "Uitvoer voor tokens", "Dezelfde embeddingtabel geeft scores", (("A", "B", "C", "…"),)),
        ),
        "Een voorbeeldroute. Qwen geeft uiteindelijk één volgende tokenkeuze, zoals C voor Planning.",
    ),
    "qlora": (
        "LoRA boven op een basis in 4 bits",
        (
            "QLoRA gebruikt dezelfde correctie A en B als LoRA. Tijdens de training staat de basismatrix vast in "
            "4-bits representatie. In onze MLX-proef deelt een groep van 64 gewichten een schaal en een offset. "
            "De code voor ieder gewicht is klein en wordt voor de berekening met die schaal en offset geïnterpreteerd.",
            "Beide takken krijgen dezelfde invoer. De basis levert zijn gewone (gekwantiseerde) bijdrage. "
            "We trainen alleen de LoRA-matrices in de laatste vier blokken. Voor deze Ollama-meting rekenen we de basis "
            "terug naar gewone gewichten en voegen de correctie toe. Het geëxporteerde GGUF-bestand gebruikt F16.",
        ),
        (
            ("vast", "4-bits basismatrix W", "Illustratief: code 5 met schaal 0,02 en offset −0,04", (("5", "× 0,02", "− 0,04", "= 0,06"),)),
            ("trainbaar", "A en B", "Rang 8. B zet de tussenwaarden om in een correctie", (("A(x)", "→", "B(A(x))"),)),
            ("uitvoer", "Optellen", "Dezelfde uitvoervorm als bij LoRA", (("W₄x", "+", "20 · B(A(x))"),)),
        ),
        "De code, schaal en offset zijn voorbeeldgetallen. De optelling gebeurt per uitvoerwaarde.",
    ),
    "laatste-lagen": (
        "Bestaande matrices in vier blokken aanpassen",
        (
            "De eerste twintig blokken, de embeddingtabel en de laatste normalisatie blijven vast. "
            "In blokken 21 tot en met 24 mag de optimizer de bestaande gewichten aanpassen, bijvoorbeeld in "
            "de querymatrix van attention en de down-matrix van het feedforward-deel. Ook de bestaande bias- "
            "en normalisatiegewichten in die vier blokken kunnen veranderen.",
            "Bij een volgende mail gebruikt Qwen dezelfde schakeling als daarvoor. Als één matrixgewicht "
            "verandert van 0,30 naar 0,35, verandert de bijdrage van invoerwaarde 2 van 0,60 naar 0,70. "
            "De andere waarden volgen dezelfde matrixvermenigvuldiging.",
        ),
        (
            ("vast", "Blokken 1–20", "De oorspronkelijke matrices blijven staan", (("W", "b", "…"),)),
            ("trainbaar", "Blokken 21–24", "De optimizer wijzigt gewicht 0,30", (("0,30", "→", "0,35"),)),
            ("uitvoer", "Bijdrage aan dezelfde uitvoer", "Invoerwaarde 2 vermenigvuldigd met het nieuwe gewicht", (("2", "× 0,35", "= 0,70"),)),
        ),
        "De getallen zijn illustratief. De vorm van de matrix en de positie van het blok blijven gelijk.",
    ),
    "volledig": (
        "Alle bestaande gewichten bijstellen",
        (
            "De optimizer kan de embeddingtabel, attention- en feedforwardmatrices, bias-termen en "
            "normalisaties van alle 24 blokken veranderen. De embeddingtabel waarmee Qwen tokens leest, "
            "gebruikt het ook opnieuw voor de uitvoerscores. De vorm van iedere tabel blijft gelijk.",
            "Stel dat de bijdrage van één ingang achtereenvolgens door twee gewichten loopt. "
            "Dan kan bijvoorbeeld zowel 0,40 veranderen in 0,45 als 0,50 in 0,60. Het hele pad kan dus leren. "
            "De echte berekening verwerkt alle waarden, aandacht, restverbindingen en niet-lineaire functies.",
        ),
        (
            ("trainbaar", "Token-embedding", "De invoertabel wordt meegetraind", (("151.936", "×", "896"),)),
            ("trainbaar", "Vroege en late blokken", "Gewichten op verschillende posities kunnen schuiven", (("0,40", "→", "0,45"), ("0,50", "→", "0,60"))),
            ("uitvoer", "Nieuwe waarden, dezelfde route", "Vereenvoudigd voorbeeld met invoerwaarde 1", (("1 × 0,45", "× 0,60", "= 0,27"),)),
        ),
        "De getallen illustreren het effect van twee aangepaste gewichten. De uitvoer blijft een score per token.",
    ),
    "bitfit": (
        "Alleen de startwaarden van matrixrijen verplaatsen",
        (
            "Een lineaire bewerking bestaat uit Wx + b. W bepaalt hoe sterk elke invoer meetelt. "
            "b voegt per uitvoerwaarde een vast getal toe. In dit Qwen-model zitten de trainbare bias-termen "
            "van deze proef in de Q-, K- en V-projecties van alle 24 blokken.",
            "Stel dat een bestaande matrixrij voor deze invoer 0,60 geeft. Met bias −0,10 wordt de uitvoer 0,50. "
            "Als de training de bias naar 0,05 schuift, wordt de uitvoer 0,65. De bijdrage van de invoer zelf blijft 0,60.",
        ),
        (
            ("vast", "Matrix W", "De volledige vermenigvuldiging blijft gelijk", (("Wx", "=", "0,60"),)),
            ("trainbaar", "Bias b", "Een startwaarde per uitvoer", (("−0,10", "→", "+0,05"),)),
            ("uitvoer", "Dezelfde optelling", "De uitvoer van de matrixrij verandert met de bias", (("0,60", "+ 0,05", "= 0,65"),)),
        ),
        "Voorbeeld van één rij van een lineaire bewerking. Ieder biasgewicht verschuift één uitvoerwaarde.",
    ),
    "ia3": (
        "Bestaande waarden harder of zachter laten meetellen",
        (
            "IA³ leert rijtjes vermenigvuldigingsfactoren. Die beginnen op 1, zodat het model aanvankelijk "
            "dezelfde berekening maakt. In onze Qwen-proef schalen ze de uitvoer van de key- en "
            "value-projecties in ieder blok. De invoer van de laatste feedforwardmatrix gaat ook door zo’n schaal.",
            "Een factor 1,25 versterkt een waarde en 0,50 halveert haar. Anders dan bij BitFit hangt de verandering "
            "af van de waarde die binnenkomt. Bij export kunnen we de vermenigvuldiging doorrekenen in de bestaande "
            "matrixrijen of matrixkolommen. Ollama voert daarna de gewone projectie uit.",
        ),
        (
            ("vast", "Bestaande projectie", "Twee uitvoerwaarden van bijvoorbeeld V", (("2,00", "−1,00"),)),
            ("trainbaar", "Factor per positie", "128 factoren bij K of V; 4.864 bij invoer van down", (("× 1,25", "× 0,50"),)),
            ("uitvoer", "Geschaalde uitvoer", "De twee posities worden apart vermenigvuldigd", (("2,50", "−0,50"),)),
        ),
        "Illustratieve berekening aan de uitvoer van een value-projectie. Bij down gebeurt de schaal juist vóór de matrix.",
    ),
    "adapterlagen": (
        "Een kleine extra berekening na een geheel blok",
        (
            "Het bestaande transformerblok berekent eerst h. Direct daarna brengt een extra matrix h van "
            "896 naar 32 waarden. GELU bewerkt die 32 waarden en een tweede matrix zet ze terug naar 896. "
            "De uitkomst gaat als correctie bij h. We plaatsen zo’n adapter na elk van de laatste vier blokken.",
            "LoRA begint naast een specifieke matrix met dezelfde invoer. Deze adapter begint met de uitvoer "
            "van een heel blok. Door GELU kan de correctie niet worden samengevoegd met één gewone gewichtsmatrix. "
            "Deze proef gebruikt daarom een lokale MLX-server.",
        ),
        (
            ("vast", "Blokuitvoer h", "Voorbeeld met twee waarden", (("2,00", "−1,00"),)),
            ("trainbaar", "Omlaag, GELU, omhoog", "896 → 32 → 896. In het voorbeeld geeft GELU(1) ≈ 0,841", (("2 + (−1)", "→ 1", "→ 0,841"), ("× 0,50", "× −0,25", "…"))),
            ("uitvoer", "Correctie + h", "Voeg de correctie toe per positie", (("2,421", "−1,210"),)),
        ),
        "Klein rekenvoorbeeld. De omhoog-matrix maakt ongeveer +0,421 en −0,210, die bij h worden opgeteld.",
    ),
    "prompt-tuning": (
        "Acht geleerde invoerrijen vóór de e-mail",
        (
            "Een normale prompt bestaat uit teksttokens. Hier leert de optimizer daarnaast een tabel "
            "van 8 × 896 waarden. De acht rijen worden bij elke mail vóór de token-embeddings geplaatst. "
            "Ze lopen daarna net als de andere posities door alle blokken. Alle oorspronkelijke Qwen-gewichten blijven vast.",
            "Bij export zetten we deze rijen op acht gereserveerde tokenposities in de embeddingtabel. "
            "De Ollama-call zet die acht tokens eerst in de ruwe prompt. Daarna volgen de chatopmaak en de mail. "
            "De acht extra posities zijn invoer voor het model, iedere rij is even breed als een gewoon token.",
        ),
        (
            ("trainbaar", "Zachte prompt", "Acht nieuwe rijen van 896 waarden", (("0,12", "−0,07", "…"), ("0,04", "0,21", "…"))),
            ("vast", "Daarna de mailtokens", "De bestaande embeddingtabel levert hun rijen", (("tok 1", "tok 2", "tok 3", "…"),)),
            ("uitvoer", "De hele reeks naar blok 1", "De acht nieuwe posities staan vóór de rest", (("p₁ … p₈", "→", "t₁ … tₙ"),)),
        ),
        "De getallen zijn illustratief. De getoonde uitsnede bevat twee van de acht geleerde rijen.",
    ),
    "prefix-tuning": (
        "Geleerde aandachtinformatie in ieder blok",
        (
            "Elk attentionblok krijgt acht extra posities in zijn key- en valuecache. Een key helpt bepalen "
            "hoeveel aandacht een invoertoken aan die positie geeft. De value bevat de waarden die met dat "
            "gewicht worden meegeteld. De mailtokens blijven op de gewone manier binnenkomen.",
            "Qwen heeft per blok twee key/value-heads van 64 waarden per positie. Voor ieder blok trainen we dus "
            "een key-tabel en een value-tabel van 2 × 8 × 64. Bij prompt tuning komt de extra informatie binnen "
            "vóór blok 1. Bij prefix tuning krijgt elk blok rechtstreeks zijn eigen geleerde aandachtgeheugen.",
        ),
        (
            ("vast", "Attention van een mailtoken", "Een query krijgt scores voor de aanwezige keys", (("query", "→", "scores"),)),
            ("trainbaar", "Extra keys en values", "Acht posities voor ieder van de 24 blokken", (("K₁ … K₈",), ("V₁ … V₈",))),
            ("uitvoer", "Gewogen som", "Voorbeeldbijdrage van twee waarden naar één positie", (("0,75 × 2", "+ 0,25 × 4", "= 2,50"),)),
        ),
        "De gewichten zijn illustratief en komen na softmax. In een echt blok tellen ook de eigen keys en values van de mail mee.",
    ),
    "classificatielaag": (
        "Eén rij per afdeling boven op de Qwen-kenmerken",
        (
            "Qwen levert per token na het laatste blok 896 waarden. We combineren het gemiddelde over de prompt- en mailtokens "
            "met de waarden van het laatste token. In deze proef levert dat 1.792 kenmerken op. We standaardiseren "
            "die met het gemiddelde en de spreiding uit de trainingsset.",
            "De extra matrix heeft zes rijen van 1.792 gewichten en zes biaswaarden. Eén rij geeft de score voor "
            "Planning. In het voorbeeld berekent die rij met twee invoerwaarden 0,8 × 2 + (−0,3) × (−1) + 0,1 = 2,0. "
            "Softmax zet de zes scores om in verhoudingen tussen de afdelingen. Alleen de classificatielaag leert. "
            "Qwen blijft vast en de bestaande tokenuitvoer wordt voor deze voorspelling overgeslagen.",
        ),
        (
            ("vast", "Qwen-kenmerken", "Gemiddelde en laatste token naast elkaar", (("896", "+ 896", "= 1.792"),)),
            ("trainbaar", "Classificatiematrix", "Zes rijen. Een uitsnede van de rij voor Planning", (("0,80", "−0,30", "…"), ("+ 0,10", "bias", "…"))),
            ("uitvoer", "Zes afdelingsscores", "De grootste score bepaalt de eerste afdelingskeuze", (("A", "B", "C", "D", "E", "F"),)),
        ),
        "De gewichten zijn illustratief. De matrix geeft een afdelingsscore rechtstreeks, zonder een antwoordletter te genereren.",
    ),
}


def diagram(blokken, bijschrift):
    kaarten = []
    for stijl, kop, tekst, rijen in blokken:
        waarden = "".join("<tr>" + "".join(f"<td>{escape(cel)}</td>" for cel in rij) + "</tr>" for rij in rijen)
        kaarten.append(
            f'<div class="matrix-stap {stijl}"><strong>{escape(kop)}</strong><p>{escape(tekst)}</p>'
            f'<table aria-label="{escape(kop)}"><tbody>{waarden}</tbody></table></div>'
        )
    return (f'<figure class="matrix-uitleg"><div class="matrix-route">{"".join(kaarten)}</div>'
            f'<figcaption>{escape(bijschrift)}</figcaption></figure>')


GEWICHTEN = {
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


def gewichtsuitsnede(methode, checkpoint):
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
        "Dit zijn werkelijke gewichten uit de proef. Het rekenvoorbeeld hierboven gebruikt kleine, afgeronde voorbeeldgetallen.",
    )


def methode_uitleg(methode, checkpoint=None):
    if methode == "lora":
        return f'''
        <section class="chapter"><h2>Hoe de correctie naast een Qwen-matrix werkt</h2>
          <p>{LO_RA_RANG}</p>
          <p>W in de afbeelding is één matrix in één Qwen-blok. De proef past dezelfde constructie toe op de
          projecties in de laatste vier blokken. Het is dus geen laag na W₂ uit FizzBuzz en ook geen
          bewerking ná de complete Qwen-uitvoer.</p>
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
        '<p><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json">Modelconfiguratie van Qwen</a> · '
        '<a href="https://robbertvdzon.github.io/fizzbuzz-ai/berekening.html">De twee matrices van het FizzBuzz-voorbeeld</a></p>'
        if methode == "basis" else '<p><a href="basis.html">Bekijk waar deze berekening in Qwen zit.</a></p>'
    )
    uitsnede = gewichtsuitsnede(methode, checkpoint)
    return f'<section class="chapter"><h2>{escape(kop)}</h2>{inhoud}{diagram(blokken, bijschrift)}{uitsnede}{referentie}</section>'
