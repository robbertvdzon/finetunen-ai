"""Publicatie van het geplande experiment, los van de bestaande uitvoerwachtrij."""
from html import escape
import json
from pathlib import Path

import plan_prompt_zeven

PLAN = "testplan-inlichtingen.html"
LINK = f'<p><a href="{PLAN}">Testplan voor zeven afdelingen</a> · <a href="#inlichtingen">Bekijk de voortgang</a></p>'
AFDELINGEN = [
    ("Inlichtingen", "informatie", "Hoe lang geven jullie garantie op een reparatie?"),
    ("Nieuwe reparaties", "storing", "Mijn oven warmt niet meer op. Kan er iemand komen?"),
    ("Planning", "planning", "Kan de afspraak van dinsdag een dag later?"),
    ("Nazorg", "controle", "Sinds jullie bezoek lekt de machine nog steeds."),
    ("Onderdelen", "bestellen", "Ik wil zelf een nieuw deurrubber bestellen."),
    ("Facturatie", "geld", "Op mijn factuur staat twee keer voorrijkosten."),
    ("Klantenservice", "service", "Wat kost een bezoek en kunnen jullie er meteen een inplannen?"),
]
VARIANTEN = [
    ("Basis · letters A–G", "A1"),
    ("Basis · trefwoorden", "A2"),
    ("Basis · trefwoorden met voorkeurcorrectie", "A3"),
    ("Classificatielaag", "B1"),
    ("LoRA", "B2"),
    ("LoRA met voorkeurcorrectie", "B2"),
    ("Volledig finetunen", "B3"),
    ("Volledig finetunen met voorkeurcorrectie", "B3"),
]
FASEN = [
    ("Voorbereiding", ("Taak", "Omvang"), [
        ("P1", "Trainingsmails opnieuw indelen en aanvullen", "20.000"),
        ("P2", "Validatiemails opnieuw indelen", "1.000"),
        ("P3", "Nieuwe eindtest maken en apart houden", "1.000")]),
    ("A · Nulmeting op de validatieset", ("Proef", "Model"), [
        (code, naam, "Originele Qwen") for naam, code in VARIANTEN[:3]]),
    ("B · Drie trainingen vanaf de originele Qwen", ("Methode", "Geschatte duur"), [
        ("B1", "Classificatielaag", "15 min"), ("B2", "LoRA", "35 min"),
        ("B3", "Volledig finetunen", "65 min")]),
    ("C · Eén eindtest met acht varianten", ("Variant", "Gebruikt"), [
        (f"C{i}", naam, code) for i, (naam, code) in enumerate(VARIANTEN, 1)]),
]


def tabel(titel, koppen, rijen):
    kop = "".join(f'<th scope="col">{escape(k)}</th>' for k in koppen)
    regels = []
    for eerste, *rest in rijen:
        cellen = "".join(f"<td>{escape(v)}</td>" for v in rest)
        regels.append(f'<tr><th scope="row">{escape(eerste)}</th>{cellen}</tr>')
    return (f'<div class="table-frame results" role="region" aria-label="{titel}" tabindex="0">'
            f'<table><thead><tr>{kop}</tr></thead><tbody>{"".join(regels)}</tbody></table></div>')


def stand():
    p = Path(__file__).resolve().parent / "proef/zeven/publicatie.json"
    return json.loads(p.read_text()) if p.is_file() else {"moment":"Gepland", "stappen":{}}


def wachtrij():
    status = stand()
    stappen = status['stappen']
    gereed = sum(r['status'] == 'Klaar' for r in stappen.values())
    nu = status['moment']
    namen = {k: naam for _, _, taken in FASEN for k, naam, _ in taken}
    for k, r in stappen.items():
        if r['status'] == 'Bezig':
            nu = f'{k} · {namen[k]}'
            if k.startswith('B') and r['waarden']:
                beste, gedaan = r['waarden'][:2]
                nu += f' · stap {gedaan} · beste stap {beste}'
            if r['link']:
                nu = f'<a href="zeven-{k}.html">{nu}</a>'
    delen = [f'<section id="inlichtingen" class="chapter"><header class="tutorial-title"><h2>Meetresultaten van de vorige reeks</h2>'
             f'<p class="eyebrow" data-fase="{status["moment"]}">{gereed} van 17 stappen klaar</p><p><strong>{nu}</strong></p>'
             f'<p>Zeven afdelingen · 20.000 trainingsmails · 1.000 validatiemails · 1.000 eindtestmails</p>'
             f'<p><a href="{PLAN}">Testplan en prompt</a> · <a href="../zelf-aan-de-slag.html">Zelf proberen</a> · <a href="archief.html">Archief met eerdere proeven</a></p></header>']
    uitleg = {
        'A': 'Deze voorlopige cijfers komen uit de validatieset. We kiezen hiermee de drempel per variant.',
        'B': 'Elke 100 stappen controleren we dezelfde 1.000 validatiemails. Eén ronde telt 2.500 stappen. Open een stapnummer voor de grafiek. Na minimaal één ronde stoppen we zodra vijf controles achter elkaar geen verbetering geven.',
        'C': 'De eerste keuze meten we op de 935 mails met een duidelijke bestemming. Automatisch goed, fout en handmatig tellen samen op tot 1.000. De overige 65 mails horen bij een medewerker. Het cijfer is 0 als alles handmatig gaat en 10 als alles klopt. Een verkeerde route kost vijf keer zoveel als onnodig handwerk.',
    }
    # De actuele cijfers eerst. De codes behouden de volgorde van de uitvoering.
    fasen = [FASEN[i] for i in ((3,2,1,0) if stappen.get('C1', {}).get('status') in ('Bezig','Klaar') else (2,1,3,0))]
    for titel, kop, taken in fasen:
        velden = ()
        if titel.startswith(("A ", "C ")):
            velden = ("Direct goed", "Drempel", "Auto goed", "Auto fout", "Handmatig", "Cijfer /10", "ms/mail", "Piekgeheugen", "Meetduur")
        elif titel.startswith("B "):
            velden = ("Beste stap", "Gedaan", "Validatie /10", "Piekgeheugen", "Trainingsduur")
        regels = []
        for code, taak, info in taken:
            rij = status["stappen"].get(code, {})
            waarden = list(rij.get("waarden", []))
            if code.startswith('B') and waarden:
                waarden.insert(2, rij.get('validatie', ''))
            regels.append((code, taak, rij.get("status", "Gepland"), info, *waarden, *([""] * (len(velden)-len(waarden)))))
        delen.append(f"<h3>{titel}</h3>")
        if titel[0] in uitleg:
            delen.append(f"<p>{uitleg[titel[0]]}</p>")
        delen.append(tabel(titel, ("Nr.", kop[0], "Status", kop[1], *velden), regels))
    html = "\n".join(delen) + "</section>"
    for code, rij in status["stappen"].items():
        if rij["link"]:
            html = html.replace(f'>{code}</th>', f'><a href="zeven-{code}.html">{code}</a></th>')
    return plan_prompt_zeven.wachtrij() + "\n" + html


def artikel():
    voorbeelden = tabel("Afdelingen en voorbeeldmails", ("Afdeling", "Trefwoord", "Voorbeeldmail"), AFDELINGEN)
    return f'''<header class="tutorial-title"><h1>Testplan voor zeven afdelingen</h1>
    <p>Hoeveel e-mails kan de reparatiedienst veilig automatisch doorsturen? We meten eerst wat een andere prompt oplevert. Daarna onderzoeken we hoeveel extra winst finetuning geeft.</p>
    <p><strong>{stand()["moment"]}</strong> · <a href="index.html#inlichtingen">Bekijk de wachtrij en de meetkolommen</a></p></header>
    <section class="chapter"><h2>Waar hoort deze mail?</h2>
    <p>“Wat kost een bezoek?” gaat naar Inlichtingen. Voeg je “En kunnen jullie er een inplannen?” toe, dan moet iemand twee verzoeken coördineren. Dat wordt Klantenservice.</p>
    {voorbeelden}
    <p>Een specifieke vraag over een bestaande factuur gaat rechtstreeks naar Facturatie. Meerdere details over hetzelfde defect blijven één verzoek. Alleen als verschillende afdelingen nodig zijn, coördineert Klantenservice de afhandeling.</p>
    <p><strong>Handmatig uitzoeken</strong> is de terugval bij twijfel. Bijvoorbeeld bij “Het gaat weer mis, graag hulp” zonder verdere context. We leggen vooraf vast welke mails echt te weinig informatie bevatten. Zo kunnen we terecht en onnodig handwerk apart tellen.</p></section>
    <section class="chapter"><h2>Welke gegevens gebruiken we?</h2>
    <div class="data-grid"><div><strong>20.000 trainingsmails</strong><p>We controleren de oude labels en vullen ontbrekende situaties aan. Alleen deze mails gebruiken we om gewichten te leren.</p></div>
    <div><strong>1.000 validatiemails</strong><p>We kiezen de modelversie en de drempel per variant. We meten het effect van voorkeurcorrectie apart.</p></div>
    <div><strong>1.000 nieuwe eindtestmails</strong><p>We bewaren de antwoorden apart tot de instellingen vaststaan. Alle acht varianten krijgen dezelfde mails.</p></div></div>
    <p>We controleren op dubbele teksten en bijna identieke situaties tussen sets. De voorbeelden omvatten typefouten, lange en korte mails, meerdere verzoeken en ontbrekende informatie. Door de gewijzigde afdelingen meten we ook het basismodel opnieuw.</p></section>
    <section class="chapter"><h2>A · Wat kan Qwen zonder training?</h2>
    <p>We gebruiken lokaal Qwen2.5 0,5B Instruct. Eerst vragen we om een letter A tot en met G in de volgorde van de tabel. Daarna gebruiken we de volgende Nederlandse prompt.</p>
    <div class="command"><pre><code>informatie = algemene vraag over diensten, prijzen of voorwaarden
storing = eerste reparatie of monteursbezoek aanvragen
planning = bestaande afspraak afstemmen, wijzigen of annuleren
controle = probleem na een eerdere reparatie
bestellen = los onderdeel zoeken, kopen, volgen of ruilen
geld = bestaande factuur, betaling of terugbetaling
service = meerdere verzoeken waarvoor verschillende afdelingen nodig zijn

Klantmail:
[onderwerp]
[mailtekst]

Kies het juiste trefwoord uit de lijst.</code></pre></div>
    <p>We laten het antwoord beginnen met <code>Trefwoord:</code> en vergelijken de scores van de zeven toegestane woorden. Vooraf controleren we of elk woord inclusief de spatie één token is.</p>
    <p>Bij <strong>voorkeurcorrectie</strong> trekken we per woord de gemiddelde ruwe modelscore op een vaste selectie trainingsmails af van de score bij de nieuwe mail. Zo toetsen we of Qwen minder vaak hetzelfde woord kiest. We gebruiken hiervoor geen eindtestmails.</p></section>
    <section class="chapter"><h2>B · Wat leert het model van voorbeelden?</h2>
    <p>Elke training begint opnieuw met dezelfde originele Qwen. De classificatielaag leert zeven afdelingsscores. LoRA leert kleine correcties binnen het model. Bij volledig finetunen mogen alle gewichten veranderen. De laatste twee methoden leren het juiste trefwoord te voorspellen.</p>
    <p>We draaien één proef tegelijk. Met acht mails per stap duurt een ronde 2.500 stappen. Iedere 100 stappen valideren we. Na minimaal één ronde stoppen we zodra vijf controles achter elkaar geen verbetering geven. De beste versie bewaren we. We registreren ook de werkelijk uitgevoerde stappen.</p></section>
    <section class="chapter"><h2>C · Hoe beoordelen we de acht varianten?</h2>
    <p>We meten drie basisvarianten, één classificatielaag en twee varianten per generatief getraind model. Voorkeurcorrectie gebruikt dezelfde getrainde gewichten. De drempel kiezen we vooraf op validatie door het aantal foutpunten te minimaliseren.</p>
    <ul class="use-cases"><li><strong>Modelkwaliteit.</strong> Welk percentage van de direct routeerbare mails krijgt vóór de drempel de juiste afdeling?</li>
    <li><strong>Werkverdeling.</strong> Van alle 1.000 mails tellen we automatisch goed, automatisch verkeerd, terecht handmatig en onnodig handmatig. We splitsen de uitkomsten ook per afdeling uit.</li>
    <li><strong>Bedrijfswaarde.</strong> Elke verkeerde automatische route kost vijf foutpunten en onnodig handwerk één. Alles handmatig is het nulpunt. We berekenen 10 × (1 − foutpunten / aantal direct routeerbare mails), met een minimum van 0. Alles goed levert 10 op.</li>
    <li><strong>Praktijk.</strong> We meten de mediane verwerkingstijd per mail, de totale meetduur, de trainingsduur en waar meetbaar het piekgeheugen.</li></ul>
    <p><a href="index.html#inlichtingen">Bekijk alle proeven</a></p></section>'''
