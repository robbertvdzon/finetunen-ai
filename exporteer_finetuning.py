"""Maak het vergelijkingsoverzicht en de reproduceerbare methodepagina's."""

from html import escape
import json
from pathlib import Path
import re
from textwrap import dedent

from hermeet_finetuning import EXTRA_PROEF, WACHTRIJ, WERK_HERMETING
from promptwachtrij import promptwachtrij
import plan_inlichtingen as plan
from visualiseer_finetuning import methode_uitleg, route, overzicht
from vergelijk_finetuning import LOKALE_SERVER, ROOT, WERK


SITE = "https://robbertvdzon.github.io/reparatiedienst-ai/"
DOCS = ROOT / "docs" / "methoden"

METHODEN = {
    "basis": ("Qwen met de bestaande prompt", "0 min",
              "We geven Qwen de lijst met afdelingen en een mail. Dit is ons vertrekpunt. Alle gewichten komen uit het gedownloade model."),
    "classificatielaag": ("Classificatielaag", "10–25 min",
                         "We gebruiken Qwen om de mail te lezen. Een nieuwe laag leert daarna rechtstreeks te kiezen tussen zes afdelingen."),
    "lora": ("LoRA", "30–40 min",
             "We leren een kleine correctie naast een bestaande berekening. De oorspronkelijke gewichten van Qwen blijven vast."),
    "laatste-lagen": ("Alleen de laatste lagen", "30–50 min",
                      "We laten Qwen de eerste twintig blokken op de vertrouwde manier doorlopen. In de laatste vier blokken trainen we de bestaande gewichten verder."),
    "qlora": ("QLoRA", "30–55 min",
              "We trainen dezelfde correcties als bij LoRA. Om trainingsgeheugen te besparen bewaren we de vaste basismatrices in een compactere vorm."),
    "adapterlagen": ("Extra adapterlagen", "35–55 min",
                     "We laten een heel blok eerst zijn werk doen. Een extra stukje netwerk leert vervolgens wat er aan de uitkomst van dat blok moet veranderen."),
    "ia3": ("IA³", "35–65 min",
            "We leren welke tussenwaarden in de berekening sterker of zwakker mogen meetellen. Iedere gekozen positie krijgt een eigen vermenigvuldigingsfactor."),
    "bitfit": ("BitFit", "40–65 min",
               "Sommige berekeningen tellen aan het eind een vast getal bij hun uitkomst op. Bij BitFit trainen we alleen die getallen. Ze heten biases."),
    "prompt-tuning": ("Prompt tuning", "40–70 min",
                      "We geven elke mail dezelfde acht extra rijen getallen mee. De training leert welke getallen Qwen helpen om de juiste afdeling te kiezen."),
    "prefix-tuning": ("Prefix tuning", "45–80 min",
                      "Ieder blok krijgt zijn eigen extra informatie om te raadplegen bij het lezen van de tekst. We trainen de inhoud van die extra posities."),
    "volledig": ("Het hele model finetunen", "60–80 min",
                 "De training mag de gewichten overal aanpassen, van het opzoeken van het eerste token tot de scores voor het volgende token."),
}

BRONNEN = {
    "lora": ("Oorspronkelijke LoRA-publicatie", "https://arxiv.org/abs/2106.09685"),
    "qlora": ("Oorspronkelijke QLoRA-publicatie", "https://arxiv.org/abs/2305.14314"),
    "bitfit": ("Oorspronkelijke BitFit-publicatie", "https://aclanthology.org/2022.acl-short.1/"),
    "ia3": ("Oorspronkelijke IA³-publicatie", "https://arxiv.org/abs/2205.05638"),
    "adapterlagen": ("Publicatie over adapterlagen", "https://arxiv.org/abs/1902.00751"),
    "prompt-tuning": ("Publicatie over prompt tuning", "https://arxiv.org/abs/2104.08691"),
    "prefix-tuning": ("Publicatie over prefix tuning", "https://aclanthology.org/2021.acl-long.353/"),
}


def jsonbestand(pad):
    return json.loads(pad.read_text(encoding="utf-8")) if pad.is_file() else {}


def lees_curve(methode, werk=WERK):
    pad = werk / methode / "validatiecurve.jsonl"
    if not pad.is_file():
        return []
    # Tijdens actieve training kan de laatste regel nog onderweg zijn.
    regels = pad.read_text(encoding="utf-8").splitlines(keepends=True)
    return [json.loads(regel) for regel in regels if regel.endswith("\n")]


def pagina(titel, inhoud, zoekpad):
    return f'''<!doctype html>
<html lang="nl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="canonical" href="{SITE}methoden/{zoekpad}">
  <link rel="stylesheet" href="../style.css">
  <link rel="stylesheet" href="../qwen/artikel.css?v=qwen-route">
  <link rel="icon" href="../assets/favicon.svg" type="image/svg+xml">
  <title>{escape(titel)} · Een lokaal model finetunen</title>
</head>
<body>
  <a class="skip" href="#inhoud">Naar de inhoud</a>
  <header class="masthead">
    <a class="signature" href="../"><span class="brand-mark" aria-hidden="true">R<b>⁄</b>Z</span> Robbert van der Zon</a>
    <nav aria-label="Paginanavigatie">
      <a href="../">Artikel</a>
      <a href="../zelf-aan-de-slag.html">Zelf aan de slag</a>
      <a href="../meetresultaten.html">Meetresultaten</a>
    </nav>
  </header>
  <main id="inhoud" class="wrap story">
{inhoud}
  </main>
  <footer class="wrap footer"><a href="./">Vergelijk alle methoden</a></footer>
</body>
</html>
'''


def code(tekst):
    return f'<div class="command"><pre><code>{escape(dedent(tekst).strip(), quote=False)}</code></pre></div>'


def nummer(x, decimalen=1):
    return f"{x:.{decimalen}f}".replace(".", ",")


def tijd(seconden):
    aantal = round(seconden)
    minuten, rest = divmod(aantal, 60)
    return f"{minuten} min {rest:02} s" if minuten else f"{rest} s"


def cijfer(meting):
    return 10 * (1 - meting["foutpunten"] / (5 * meting["totaal"]))


def handmatig_cijfer(meting):
    """Bespaarde foutpunten ten opzichte van alles handmatig verwerken."""
    basis = sum(r["verwacht"] != "handmatig_uitzoeken" for r in meting["resultaten"])
    if not basis:
        raise ValueError("Geen automatisch routeerbare mails in deze set")
    return max(0.0, 10 * (basis - meting["foutpunten"]) / basis)


SCORE_UITLEG = """<p><strong>Alles handmatig levert 0 op. Alles juist levert 10 op.</strong>
Van deze 1.000 eindtestmails horen er 65 bij een medewerker. Wie alles handmatig laat uitzoeken,
maakt dus 935 keer onnodig werk. Dat is ons nulpunt. Elke onnodige handmatige beoordeling kost één punt,
elke verkeerde afdeling vijf. Het cijfer is 10 × (935 − foutpunten) / 935, met een minimum van 0.
Een 0 kan dus ook betekenen dat een model meer fouten kost dan volledig handmatig werken.
We kiezen de drempel op de validatieset met zo weinig mogelijk foutpunten.</p>"""


def grafiek(curve, beste, training):
    if len(curve) < 2:
        return '<p>De grafiek volgt zodra er twee validatiemetingen zijn.</p>'
    laatste = curve[-1]["stap"]
    onder = min(9, max(0, min(p[k] for p in curve for k in ("cijfer", "cijfer_zonder_drempel")) // 1))
    boven = 10
    x = lambda stap: 58 + 798 * stap / laatste
    y = lambda score: 258 - 220 * (score - onder) / (boven - onder)
    lijntypes = (("cijfer", "#00675e"), ("cijfer_zonder_drempel", "#913711"))
    svg = [
        '<svg width="900" height="312" viewBox="0 0 900 312" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-labelledby="grafiektitel grafiektekst" style="display:block;width:100%;height:auto">',
        '<title id="grafiektitel">Validatiecijfer tijdens training</title>',
        f'<desc id="grafiektekst">Validatie van stap 0 tot stap {laatste}. Een lijn met drempel en een lijn zonder drempel.</desc>',
    ]
    for n in range(int(onder), boven + 1):
        vert = y(n)
        svg.append(f'<path d="M58 {vert:.1f}H856" stroke="#cbd5cd"/><text x="44" y="{vert + 4:.1f}" '
                   f'fill="#132d31" text-anchor="end">{n}</text>')
    for i in range(6):
        stap = round(laatste * i / 5)
        hor = x(stap)
        svg.append(f'<text x="{hor:.1f}" y="281" fill="#132d31" text-anchor="middle">{stap}</text>')
    for sleutel, kleur in lijntypes:
        punten = " ".join(f"{x(p['stap']):.1f},{y(p[sleutel]):.1f}" for p in curve)
        svg.append(f'<polyline points="{punten}" fill="none" stroke="{kleur}" stroke-width="2.5"/>')
    if beste:
        hor, vert = x(beste["stap"]), y(beste["cijfer"])
        svg.append(f'<path d="M{hor:.1f} 38V258" stroke="#00675e" stroke-dasharray="4 4"/>'
                   f'<circle cx="{hor:.1f}" cy="{vert:.1f}" r="5" fill="#00675e"/>')
    svg.extend(['<text x="458" y="306" fill="#132d31" text-anchor="middle">Trainingsstappen</text>', "</svg>"])
    selectie = f' Gekozen versie op stap {beste["stap"]}.' if beste else ""
    stop = f' Gestopt op stap {training["uitgevoerde_stappen"]}.' if training else ""
    return (f'<figure>{"".join(svg)}<figcaption>Groen toont het validatiecijfer met drempel. '
            f'Bruin toont het cijfer van de eerste keuze.{selectie}{stop}</figcaption></figure>')


def voorbereiding():
    return code(r'''
    mkdir -p "$HOME/qwen-vergelijking" &&
    cd "$HOME/qwen-vergelijking"
    if ! command -v uv >/dev/null; then
      curl -fsSL https://astral.sh/uv/0.11.26/install.sh -o uv-install.sh &&
      UV_UNMANAGED_INSTALL="$PWD/.tools" /bin/sh uv-install.sh
      export PATH="$PWD/.tools:$PATH"
    fi
    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install 'mlx-lm==0.32.2' 'transformers==5.27.1' \
      'torch==2.10.0' 'sentencepiece==0.2.3' 'protobuf==7.37.1' requests

    site=https://robbertvdzon.github.io/reparatiedienst-ai/qwen
    bron=https://raw.githubusercontent.com/robbertvdzon/reparatiedienst-ai/main
    for bestand in prompt.txt router.py vergelijk.py meet-finetune.py serve-finetune.py; do
      curl -fLO "$site/$bestand"
    done
    curl -fLO "$bron/data/train-20000.jsonl"
    curl -fLO "$site/data/validatie.jsonl"
    curl -fLO "$site/data/eindtest.jsonl"

    hf download Qwen/Qwen2.5-0.5B-Instruct \
      --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
      --include '*.json' --include '*.safetensors' --include 'merges.txt' --local-dir basis

    omzetter=a1798caa4710c4e0a59bdad63f2e8aae69e1b65f
    mkdir llama.cpp
    curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$omzetter" \
      | tar -xz --strip-components=1 -C llama.cpp
    ''')


def stappen(methode):
    pad, model = f"resultaat/{methode}", f"reparatie-vergelijk-{methode}"
    blok = ""
    if methode != "basis":
        blok = (
            '<h3>Train en kies een checkpoint</h3>'
            + code(f"python vergelijk.py train {methode} --uitvoer {pad}")
            + f'<p>Lees <code>{pad}/validatiecurve.jsonl</code> voor de controlepunten. '
              f'<code>{pad}/beste.json</code> beschrijft de gekozen versie.</p>'
        )
    if methode in LOKALE_SERVER:
        blok += (
            '<h3>Start de lokale REST-server</h3>'
            '<p>Deze methode gebruikt een extra rekenstap in Python. Het Ollama-chatmodel voert die rekenstap niet uit. '
            'Laat de server draaien en voer de REST-call uit in een tweede terminal.</p>'
            + code(f"python serve-finetune.py {methode} --uitvoer {pad}")
            + code(dedent(rf'''
                cd "$HOME/qwen-vergelijking"
                source .venv/bin/activate
                python meet-finetune.py verzoek {methode} --via lokaal > verzoek.json
                curl -fsS http://127.0.0.1:8000/routeer \
                  -H 'Content-Type: application/json' --data-binary @verzoek.json
                python meet-finetune.py meten {methode} --via lokaal > {pad}/meting.json
                '''))
        )
    else:
        bron = "basis" if methode == "basis" else f"{pad}/model"
        eerste = f"mkdir -p {pad}" if methode == "basis" else f"python vergelijk.py exporteer {methode} --uitvoer {pad}"
        route = "zachte-prompt" if methode == "prompt-tuning" else "ollama"
        endpoint = "generate" if methode == "prompt-tuning" else "chat"
        blok += (
            '<h3>Importeer het model in Ollama</h3>'
            + code(eerste + "\n" + dedent(rf'''
                python llama.cpp/convert_hf_to_gguf.py {bron} \
                  --outtype f16 --outfile {pad}/model.gguf
                printf 'FROM ./model.gguf\n' > {pad}/Modelfile
                ollama create {model} -f {pad}/Modelfile
                ''').strip())
            + '<h3>Doe een REST-call en voer de eindtest uit</h3>'
            + code(dedent(rf'''
                python meet-finetune.py verzoek {model} --via {route} > verzoek.json
                curl -fsS http://127.0.0.1:11434/api/{endpoint} \
                  -H 'Content-Type: application/json' --data-binary @verzoek.json
                python meet-finetune.py meten {model} --via {route} > {pad}/meting.json
                ollama stop {model}
                '''))
        )
    return blok + '<h3>Bekijk je eigen resultaat</h3>' + code(dedent(f"""
        python - <<'PY'
        import json
        from pathlib import Path
        m = json.loads(Path("{pad}/meting.json").read_text())
        print("Eerste keuze goed", m["zonder_drempel"]["goed"], "van", m["zonder_drempel"]["totaal"])
        print("Drempel", m["drempel"], "%")
        print("Met drempel", m["met_drempel"]["aantallen"])
        PY
        """))


def eindresultaat(meting):
    if not meting:
        return "<p>De eindtestuitslag volgt nadat het checkpoint is gekozen.</p>"
    raw, met = meting["zonder_drempel"], meting["met_drempel"]
    a = met["aantallen"]
    return (
        f'<p><strong>{nummer(cijfer(met), 2)}/10</strong> op 300 eindtestmails via {escape(meting.get("runtime", "ollama"))}, '
        f'met een drempel van {meting["drempel"]}%. De eerste keuze klopte {raw["goed"]} keer.</p>'
        f'<p>Met drempel gingen {a.get("verkeerde_specialist", 0)} mails naar een verkeerde specialist, '
        f'{a.get("onnodig_klantenservice", 0)} onnodig naar Klantenservice en {a.get("goed_specialist", 0)} goed naar een specialist.</p>'
    )


def methodepagina(methode, naam, uitleg, meting, status):
    bron = BRONNEN.get(methode)
    verwijzing = f' <a href="{bron[1]}">{escape(bron[0])}</a>' if bron else ""
    curve = lees_curve(methode)
    beste = jsonbestand(WERK / methode / "beste.json")
    training = jsonbestand(WERK / methode / "training.json")
    validatie_titel = "Validatie tijdens training"
    if methode == "basis":
        validatie_titel = "Validatie vóór training"
        voortgang = "<p>De nulmeting gebruikt het originele Qwen-model met de bestaande prompt.</p>"
        nulcurve = lees_curve("volledig")
        if nulcurve and nulcurve[0]["stap"] == 0:
            nulmeting = nulcurve[0]
            voortgang += (
                f'<p>Bij stap 0 van de volledige training scoort het basismodel in MLX '
                f'<strong>{nummer(nulmeting["cijfer"], 2)}/10</strong> met een drempel van '
                f'{nulmeting["drempel"]}% en {nummer(nulmeting["cijfer_zonder_drempel"], 2)}/10 '
                f'zonder drempel. De eerste keuze klopte op {nulmeting["goed_zonder_drempel"]} van de 250 mails.</p>'
            )
        validatie = meting.get("validatie")
        if validatie:
            met = validatie["met_drempel"]
            raw = validatie["zonder_drempel"]
            voortgang += (
                f'<p>De nulmeting in Ollama op dezelfde {met["totaal"]} mails geeft '
                f'<strong>{nummer(cijfer(met), 2)}/10</strong> met een drempel van '
                f'{meting["drempel"]}% en {nummer(cijfer(raw), 2)}/10 zonder drempel.</p>'
            )
        elif meting:
            voortgang += (
                f'<p>In Ollama is de drempel van {meting["drempel"]}% gekozen op de 250 validatiemails. '
                f'Van die meting werd alleen de gekozen drempel opgeslagen. '
                f'Het onderstaande eindtestcijfer komt uit Ollama.</p>'
            )
    else:
        voortgang = grafiek(curve, beste, training)
        if methode == "volledig":
            meetpunten = {punt["stap"]: punt for punt in curve}
            eerste = meetpunten.get(100, {}).get("aantallen_zonder_drempel")
            tweede = meetpunten.get(200, {}).get("aantallen_zonder_drempel", {})
            if eerste == {"onnodig_klantenservice": 208, "goed_klantenservice": 42} and tweede.get("verkeerde_specialist") == 209:
                voortgang += (
                    '<p>De bruine lijn meet de eerste keuze zonder drempel. Bij stap 100 stuurde het model '
                    'alle 250 mails naar Klantenservice, waarvan 208 onnodig. Bij stap 200 stuurde het 209 '
                    'mails naar een verkeerde specialist. Zo’n fout telt vijf keer zo zwaar. Met de drempel '
                    'gingen de onzekere keuzes bij stap 200 naar Klantenservice en bleef het cijfer gelijk.</p>'
                )
        if training:
            totaal = training["stappen_per_ronde"]
            voortgang += (f'<p>Beste versie na {nummer(training["beste_stap"] / totaal, 2)} rondes. '
                          f'Gedaan: {nummer(training["uitgevoerde_stappen"] / totaal, 2)} rondes. '
                          f'Trainingsduur: {tijd(training["seconden"])}.</p>')
    inhoud = f'''
    <header class="tutorial-title"><h1>{escape(naam)}</h1><p>{escape(uitleg)}{verwijzing}</p><p>{escape(status)}</p></header>
    {route(methode)}
    {methode_uitleg(methode, WERK / methode / "beste.safetensors")}
    <section class="chapter"><h2>{validatie_titel}</h2>{voortgang}</section>
    <section class="chapter"><h2>De eindtest</h2>{eindresultaat(meting)}</section>
    <section class="chapter">
      <h2>Zelf uitvoeren</h2>
      <p>Deze proef gebruikt 20.000 trainingsmails en zes afdelingen. Begin met <a href="voorbereiden.html">de voorbereiding</a> en voer de blokken in volgorde uit. Voor een korte LoRA-proef met één commando kun je naar <a href="../zelf-aan-de-slag.html">Zelf aan de slag</a>.</p>
      {stappen(methode)}
    </section>
'''
    (DOCS / f"{methode}.html").write_text(pagina(naam, inhoud, f"{methode}.html"), encoding="utf-8")


def hermeting():
    statussen = jsonbestand(WERK_HERMETING / "voortgang.json")
    rijen = []
    koppen = ("Proef", "Drempel", "Cijfer /10", "Goed naar specialist", "Goed naar Klantenservice",
              "Terecht handmatig", "Verkeerde specialist", "Verkeerd naar Klantenservice",
              "Onnodig handmatig", "Training", "Meetduur", "Status")
    uitkomsten = ("goed_specialist", "goed_klantenservice", "terecht_handmatig",
                  "verkeerde_specialist", "verkeerde_klantenservice", "onnodig_handmatig")
    for methode in WACHTRIJ:
        extra = methode == EXTRA_PROEF
        naam = "Volledig gefinetunede Qwen + classificatielaag" if extra else METHODEN[methode][0]
        pad = WERK_HERMETING / methode
        meting = jsonbestand(pad / "meting.json")
        training = jsonbestand(pad / "training.json")
        status = "Klaar" if meting else statussen.get(methode, {}).get("status", "In wachtrij")
        link = f"1000-{methode}.html"
        gegevens = [""] * (len(koppen) - 2)
        rapport = ""
        if meting:
            eindtest = meting["met_drempel"]
            telling = eindtest["aantallen"]
            validatie = meting["validatie"]["met_drempel"]
            gegevens = [f'{meting["drempel"]}%', nummer(handmatig_cijfer(eindtest), 2)]
            gegevens.extend(str(telling.get(veld, 0)) for veld in uitkomsten)
            gegevens.extend((tijd(training["seconden"]) if training else "Hergebruikt", tijd(meting["testduur_seconden"])))
            details = "".join(f"<tr><th scope=\"row\">{kop}</th><td>{waarde}</td></tr>"
                              for kop, waarde in zip(koppen[3:9], gegevens[2:8], strict=True))
            aantal = f'{eindtest["totaal"]:,}'.replace(",", ".")
            rapport = (
                f'<section class="chapter"><h2>De eindtest</h2><p><strong>{gegevens[1]}/10</strong> '
                f'op {aantal} mails met een drempel van {gegevens[0]}. '
                f'Validatiecijfer {nummer(handmatig_cijfer(validatie), 2)}/10. '
                f'Gemeten via {escape(meting["runtime"])}. Validatie en eindtest duurden samen {gegevens[-1]}.</p>'
                f'{SCORE_UITLEG}<table><tbody>{details}</tbody></table></section>'
            )
        if extra:
            uitleg = (
                '<p>We laden de gewichten van <a href="volledig.html">de volledig gefinetunede Qwen</a> en zetten ze vast. '
                'Daarop trainen we een nieuwe classificatielaag met dezelfde 20.000 trainingsmails en kiezen we '
                'het checkpoint op dezelfde 250 validatiemails als bij <a href="classificatielaag.html">de oorspronkelijke classificatielaag</a>. '
                'De drempel en eindscore komen uit de grotere meetsets.</p>'
            )
            uitleg += methode_uitleg("classificatielaag", pad / "beste.safetensors")
            if training:
                beste = jsonbestand(pad / "beste.json")
                grafiek_kop = grafiek(lees_curve(methode, WERK_HERMETING), beste, training)
                uitleg += f'<section class="chapter"><h2>Validatie van de classificatielaag</h2>{grafiek_kop}</section>'
            uitleg += (
                '<section class="chapter"><h2>Zelf proberen</h2><p>Begin met de opdrachten van '
                '<a href="voorbereiden.html">de voorbereidingspagina</a> en bewaar het checkpoint van '
                '<a href="volledig.html">volledig finetunen</a>. Laat de lokale REST-server draaien terwijl je de laatste '
                'commando’s in een tweede terminal uitvoert.</p>'
                + code(r'''
                python vergelijk.py train classificatielaag --model basis \
                  --basisgewichten resultaat/volledig/beste.safetensors \
                  --trainmails train-20000.jsonl --validatie validatie.jsonl \
                  --uitvoer resultaat/volledig-classificatielaag
                python serve-finetune.py classificatielaag --model basis \
                  --basisgewichten resultaat/volledig/beste.safetensors \
                  --uitvoer resultaat/volledig-classificatielaag
                ''')
                + code(r'''
                site=https://robbertvdzon.github.io/reparatiedienst-ai/qwen
                curl -fLO "$site/data/validatie-1000.jsonl"
                curl -fLO "$site/data/eindtest-1000.jsonl"
                python meet-finetune.py meten volledig-classificatielaag --via lokaal --handmatig \
                  --validatie validatie-1000.jsonl --eindtest eindtest-1000.jsonl
                ''') + '</section>'
            )
        else:
            uitleg = f'<p>Deze hermeting gebruikt de opgeslagen modelversie van <a href="{methode}.html">de oorspronkelijke proef</a>.</p>'
        uitleg += '<p>Een voorspelling onder de drempel gaat naar Handmatig uitzoeken.</p>'
        inhoud = (f'<header class="tutorial-title"><h1>{escape(naam)}</h1>'
                  f'<p>Hermeting op 1.000 validatiemails en 1.000 eindtestmails · {escape(status)}</p></header>'
                  f'{route(methode)}{uitleg}{rapport}')
        (DOCS / link).write_text(pagina(naam, inhoud, link), encoding="utf-8")
        rijen.append(f'<tr><th scope="row"><a href="{link}">{escape(naam)}</a></th>'
                     + "".join(f"<td>{escape(cel)}</td>" for cel in (*gegevens, status)) + "</tr>")
    return f'''
    <section class="chapter">
      <h2>Wachtrij voor de grotere meetsets</h2>
      <p>Elke versie krijgt dezelfde 1.000 validatiemails en 1.000 eindtestmails. De oorspronkelijke checkpoints blijven vast.
      Lage modelscores gaan naar Handmatig uitzoeken.
      De meetduur omvat validatie en eindtest. Deze cijfers hebben een ander nulpunt dan de oorspronkelijke reeks.</p>
      {SCORE_UITLEG}
      <p><a href="../qwen/data/validatie-1000.jsonl">Validatiemails downloaden</a> ·
      <a href="../qwen/data/eindtest-1000.jsonl">Eindtestmails downloaden</a></p>
      <div class="table-frame results" role="region" aria-label="Wachtrij voor de grotere meetsets" tabindex="0">
        <table>
          <thead><tr>{"".join(f'<th scope="col">{kop}</th>' for kop in koppen)}</tr></thead>
          <tbody>
{"".join(rijen)}
          </tbody>
        </table>
      </div>
    </section>
'''


def hoofd():
    DOCS.mkdir(parents=True, exist_ok=True)
    statussen = jsonbestand(WERK / "voortgang.json")
    rijen = []
    for methode, (naam, verwachting, uitleg) in METHODEN.items():
        meting = jsonbestand(WERK / methode / "meting.json")
        training = jsonbestand(WERK / methode / "training.json")
        curve = lees_curve(methode)
        status = "Klaar" if meting else statussen.get(methode, {}).get("status", "Nog niet gestart")
        if curve and not meting and status in {"in wachtrij", "eerste run bezig", "trainen"}:
            status = f"Bezig · stap {curve[-1]['stap']:,}".replace(",", ".")
        if statussen.get(methode, {}).get("ollama"):
            status += " · gemeten via lokale REST-server"
        methodepagina(methode, naam, uitleg, meting, status)
        cellen = [verwachting]
        if meting:
            telling = meting["met_drempel"]
            cellen += [nummer(cijfer(telling), 2), str(telling["aantallen"].get("verkeerde_specialist", 0))]
        else:
            cellen += ["", ""]
        if training:
            totaal = training["stappen_per_ronde"]
            cellen += [nummer(training["beste_stap"] / totaal, 2), nummer(training["uitgevoerde_stappen"] / totaal, 2),
                       tijd(training["seconden"])]
        else:
            cellen += ["", "", ""]
        cellen += [tijd(meting["testduur_seconden"]) if meting.get("testduur_seconden") else "", status]
        rijen.append(f'          <tr><th scope="row"><a href="{methode}.html">{escape(naam)}</a></th>'
                     + "".join(f"<td>{escape(cel)}</td>" for cel in cellen) + "</tr>")
    tabel = "\n".join(rijen)
    inhoud = f'''
    <header class="tutorial-title">
      <h1>Eerdere metingen</h1>
      <p>Archief van de proeven met zes afdelingen. <a href="./">Naar de actuele metingen met zeven afdelingen</a></p>
      <p>Dezelfde 20.000 trainingsmails, 250 validatiemails en 300 eindtestmails voor het e-mailfilter. De nulmeting gebruikt alleen de bestaande prompt.</p>
      <p><a href="voorbereiden.html">Zet de bestanden klaar en speel de proeven zelf na.</a> · <a href="../assets/qwen-route.svg">De onderzochte methoden in één plaat</a></p>
    </header>
    <section class="chapter">
      <h2>Oorspronkelijke proeven</h2>
      <p>Elke verkeerde specialist kost vijf foutpunten. Onnodig werk bij Klantenservice kost één punt. De score is 10 × (1 − foutpunten ÷ maximaal mogelijke foutpunten). Kijk ook naar het aantal verkeerde specialisten.</p>
      <p>Met batches van acht duurt één ronde 2.500 stappen. We valideren iedere 100 stappen en stoppen na vijf controles zonder verbetering nadat minstens één ronde doorlopen is. De beste versie komt uit de validatie. Het cijfer hieronder is van de aparte eindtest.</p>
      <div class="table-frame results" role="region" aria-label="Finetuningproeven op de eindtest" tabindex="0">
        <table>
          <caption>Verwachte duur is per trainingsronde. De testduur omvat de REST-meting op validatie en eindtest.</caption>
          <thead><tr><th scope="col">Proef</th><th scope="col">Schatting per ronde</th><th scope="col">Cijfer /10</th><th scope="col">Verkeerde specialist</th><th scope="col">Rondes tot beste</th><th scope="col">Rondes gedaan</th><th scope="col">Trainingsduur</th><th scope="col">Testduur</th><th scope="col">Status</th></tr></thead>
          <tbody>
{tabel}
          </tbody>
        </table>
      </div>
    </section>{hermeting()}{promptwachtrij(METHODEN)}
    <section class="chapter"><h2>Waar in Qwen zit elke methode?</h2>
      {overzicht()}
    </section>'''
    (DOCS / plan.PLAN).write_text(pagina("Testplan voor zeven afdelingen", plan.artikel(), plan.PLAN), encoding="utf-8")
    (DOCS / "archief.html").write_text(pagina("Eerdere metingen", inhoud, "archief.html"), encoding="utf-8")
    (DOCS / "index.html").write_text(pagina("Meetresultaten", plan.wachtrij(), ""), encoding="utf-8")
    voorbereidingspagina()


def voorbereidingspagina():
    inhoud = (
        '<header class="tutorial-title"><h1>Bereid de vergelijking voor</h1>'
        '<p>Deze vergelijking gebruikt 20.000 trainingsmails en zes afdelingen. Open Ollama en Terminal op een Mac met Apple Silicon. Gebruik een nieuwe map qwen-vergelijking in je thuismap. Het blok installeert zo nodig uv en haalt de software, mails en het model op.</p><p>Wil je eerst een korte proef met automatische vergelijking? Ga dan naar <a href="../zelf-aan-de-slag.html">Zelf aan de slag</a>.</p></header>'
        '<section class="chapter"><h2>Installeer en download</h2>' + voorbereiding()
        + '<p>Laat dit venster open. Kies de stappen voor <a href="lora.html">LoRA</a>, <a href="volledig.html">volledig finetunen</a> of <a href="classificatielaag.html">een classificatielaag</a>. Voor de andere proeven vind je de commando’s onderaan <a href="./">elke methodepagina</a>.</p></section>'
    )
    (DOCS / "voorbereiden.html").write_text(pagina("Bereid de vergelijking voor", inhoud, "voorbereiden.html"), encoding="utf-8")


if __name__ == "__main__":
    hoofd()
