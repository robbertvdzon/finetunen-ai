"""Plan voor de volgende reeks. Publiceren start geen model of training."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGINA = 'testplan-prompts.html'
STAND = ROOT / 'proef' / 'prompt-zeven' / 'voortgang.json'
HERSTAND = STAND.parent/'duizend/voortgang.json'
OUD = (ROOT / 'docs/qwen/data/zeven/prompt.txt').read_text().strip()
LIJST, MAIL = OUD.split('\n\nKlantmail:\n', 1)
VRAAG = MAIL.split('\n\n', 1)[1]
KLANT = 'Klantmail:\n[onderwerp]\n[mailtekst]'
KORT = """informatie = algemene vraag
storing = nieuwe reparatie
planning = bestaande afspraak
controle = klacht na reparatie
bestellen = los onderdeel
geld = factuur of betaling
service = meerdere afdelingen nodig"""
REGELS = """Kijk wat de klant wil laten doen. Zijn er twee verzoeken voor verschillende afdelingen? Kies dan service.
Een vraag over prijzen in het algemeen hoort bij informatie. Een vraag over een bestaande rekening hoort bij geld.
Gaat het om een eerdere reparatie die niet geholpen heeft? Kies controle. Is er al een afspraak en gaat het om het tijdstip? Kies planning."""
VOORBEELDEN = """Voorbeelden
Hoe lang geven jullie garantie? → informatie
Mijn oven wordt niet warm. Kan er iemand komen? → storing
Kan de monteur morgen een uur later komen? → planning
Sinds jullie reparatie lekt de kraan opnieuw. → controle
Verkopen jullie ook losse ovenroosters? → bestellen
Mijn betaling staat er twee keer op. → geld
Stuur mij een nieuw filter en verzet ook mijn afspraak. → service"""

# Elke variant wijzigt één aspect van D1. De standaard systeemtekst blijft
# behouden, behalve in D3. De assistent begint steeds met 'Trefwoord:'.
PROMPTS = {
    'D1': ('Huidige prompt', None, OUD),
    'D2': ('Kortere omschrijvingen', None, OUD.replace(LIJST, KORT)),
    'D3': ('Nederlandse systeemrol', 'Je verdeelt de binnenkomende e-mail van een reparatiedienst. Kies de afdeling die het verzoek van de klant moet afhandelen.', OUD),
    'D4': ('Eerst de mail, dan de lijst', None, f'{KLANT}\n\n{LIJST}\n\n{VRAAG}'),
    'D5': ('Beslisregels voor twijfelgevallen', None, f'{LIJST}\n\n{REGELS}\n\n{KLANT}\n\n{VRAAG}'),
    'D6': ('Eén voorbeeld per afdeling', None, f'{LIJST}\n\n{VOORBEELDEN}\n\n{KLANT}\n\n{VRAAG}'),
}

FASEN = (
    ('D · Qwen zonder finetuning',
     'Qwen kiest voor elke mail één afdeling. D3 is de nulmeting voor het artikel.',
     [(k, 'Qwen zonder finetuning' if k=='D3' else 'Qwen · '+('Afdelingslijst' if k=='D1' else v[0]),
       '1–3 min' if k in ('D5','D6') else '1–2 min') for k,v in PROMPTS.items()]),
    ('E · Qwen met LoRA',
     'E1 en E2 gebruiken de adapter van proef B2. Voor E3 trainen we een LoRA-adapter op 20.000 mails. De grafiek laat zien hoe vaak Qwen tijdens de training de juiste afdeling kiest.',
     [('E1', 'Adapter B2 · meting D1', '1–2 min'),
      ('E2', 'Adapter B2 · meting D3', '1–3 min'),
      ('E3', 'LoRA trainen op 20.000 mails', '45–120 min')]),
    ('F · Eindtest op 1.000 mails',
     'Alle modellen krijgen dezelfde 1.000 eindtestmails. In het artikel vergelijk ik F2 en F5. Beide krijgen dezelfde instructie. Alleen F5 gebruikt de adapter uit E3.',
     [('F1', 'Qwen · meting D1', '1–2 min'),
      ('F2', 'Qwen zonder finetuning · D3', '1–3 min'),
      ('F3', 'Qwen met adapter B2 · E1', '1–2 min'),
      ('F4', 'Qwen met adapter B2 · E2', '1–3 min'),
      ('F5', 'Qwen met LoRA · E3', '1–3 min')]),
)
VOLGORDE = tuple(code for _, _, taken in FASEN for code, _, _ in taken)
VOORWAARDELIJK = {'E3', 'F5'}


def wachtrij(stand=None):
    volledig = HERSTAND.exists()
    bron = HERSTAND if volledig else STAND
    if stand is None:
        stand = json.loads(bron.read_text()) if bron.exists() else {}
    noemer = '1.000' if volledig else '935'
    uitleg_set = ('Alle getoonde scores zijn gemeten op 1.000 mails per set. Bij iedere mail hoort precies één afdeling.' if volledig
                  else 'De voorlopige validatiescores en trainingsgrafiek zijn gebaseerd op 935 mails. Na de lopende training meten we alle bewaarde varianten opnieuw op 1.000 validatiemails. Daarna volgt de aparte eindtest op 1.000 andere mails.')
    klaar = sum(r['status'] == 'Klaar' for r in stand.values())
    overgeslagen = sum(r['status'] == 'Overgeslagen' for r in stand.values())
    bezig = [k for k, r in stand.items() if r['status'] == 'Bezig']
    if len(bezig) > 1 or not set(stand) <= set(VOLGORDE):
        raise ValueError('Controleer de stappen van de promptwachtrij')
    status = 'Gepland'
    if bezig:
        status = 'Bezig met ' + bezig[0]
    elif klaar + overgeslagen == len(VOLGORDE):
        status = 'Afgerond'
    elif stand:
        status = 'Gepauzeerd'
    if volledig:
        status = 'Nieuwe metingen · ' + status
    aantal = f'{klaar} van {len(VOLGORDE)} proeven klaar'
    if overgeslagen:
        aantal += f' · {overgeslagen} overgeslagen'
    delen = [f'''<section id="promptproeven" class="chapter">
    <header class="tutorial-title"><h1>Qwen vóór en na finetuning</h1>
    <p class="eyebrow">{status} · {aantal}</p>
    <p>Hoeveel vaker kiest Qwen de juiste afdeling na het trainen met LoRA? In het artikel vergelijk ik D3 met E3 tijdens de validatie en F2 met F5 in de eindtest.</p>
    <p><a href="{PAGINA}">Zo meten we het effect van LoRA</a> · <a href="#inlichtingen">Vorige resultaten met zeven afdelingen</a></p></header>
    <p>We draaien één proef tegelijk. {uitleg_set} De eerste keuze bepaalt de score.</p>'''
    ]
    kolommen = [('aantal',f'Goed /{noemer}'), ('missers',f'Fout /{noemer}'), ('direct','Eerste keuze goed'),
                ('ms','ms/mail'), ('gb','Piekgeheugen'), ('duur','Duur')]
    for titel, uitleg, taken in FASEN:
        kop = ''.join(f'<th scope="col">{k}</th>' for k in ['Nr.', 'Proef', 'Status', 'Schatting', *(naam for _,naam in kolommen)])
        delen.append(f'''<h3>{titel}</h3><p>{uitleg}</p>
        <div class="table-frame results" role="region" aria-label="{titel}" tabindex="0">
        <table><thead><tr>{kop}</tr></thead><tbody>''')
        for code, naam, tijd in taken:
            r = stand.get(code, {})
            staat = r.get('status', 'Voorwaardelijk' if code in VOORWAARDELIJK else 'In wachtrij')
            link = f'{PAGINA}#{code[0]}'
            if volledig and code == 'E3':
                tijd = '1–3 min'
                naam = 'Qwen met LoRA · validatie'
            if code == 'E3' and staat == 'Bezig' and not volledig:
                link = 'prompt-zeven-E3.html'
                curve = STAND.parent/'E3'/'validatiecurve.jsonl'
                if curve.exists():
                    stap = json.loads(curve.read_text().splitlines()[-1])['stap']
                    staat += f' · stap {stap}'
            if r.get('pagina'):
                link = r['pagina']
            waarden = ''.join(f'<td>{escape(str(r.get(k, "")))}</td>' for k, _ in kolommen)
            delen.append(f'<tr id="{code}"><th scope="row"><a href="{escape(link)}">{code}</a></th><td>{naam}</td><td>{escape(staat)}</td><td>{tijd}</td>{waarden}</tr>')
        delen.append('</tbody></table></div>')
    return '\n'.join(delen) + '</section>'


def artikel():
    return f'''<header class="tutorial-title"><h1>Qwen testen met en zonder LoRA</h1>
    <p>Hoeveel mails gaan na het finetunen meteen naar de juiste afdeling? Voor die vergelijking krijgt Qwen twee keer dezelfde instructie en dezelfde mails. Eén keer zonder adapter en één keer met de LoRA-adapter.</p>
    <p><a href="./#promptproeven">Bekijk de wachtrij en de resultaten</a></p></header>
    <section class="chapter" id="D"><h2>De nulmeting</h2>
    <p>In proef D3 krijgt Qwen2.5 0,5B Instruct de <a href="../#modelkeuze">instructie van de reparatiedienst</a>, het onderwerp en de hele mail. Qwen kiest uit zeven afdelingen. We kijken per mail of die keuze overeenkomt met de afdeling die vooraf bij de mail is vastgelegd. Elke juiste keuze telt één keer.</p></section>
    <section class="chapter" id="E"><h2>Welke versie van de adapter bewaren we?</h2>
    <p>In E3 trainen we met 20.000 mails. Na elke 100 stappen leggen we Qwen dezelfde 935 validatiemails voor. We bewaren de eerste versie met het hoogste aantal juiste keuzes. We trainen minstens één ronde van 2.500 stappen. Daarna stoppen we zodra vijf controles achter elkaar geen verbetering hebben opgeleverd.</p>
    <p>In de trainingsgrafiek blijven de 935 mails van die controles staan. Voor de <a href="../qwen/data/duizend/validatie.jsonl">volledige validatieset</a> hebben we 65 mails met een eenduidige bestemming toegevoegd. We testen het basismodel en de bewaarde adapter ook op die 1.000 mails.</p></section>
    <section class="chapter" id="F"><h2>De eindtest</h2>
    <p>De validatiemails hebben geholpen om de adapter te kiezen. Daardoor kan het resultaat op die mails extra gunstig uitvallen. Daarom vergelijken we Qwen zonder finetuning (F2) en Qwen met LoRA (F5) op 1.000 andere mails. Vooraf leggen we de modellen, de instructie en de mails vast.</p>
    <p>In de eindtest horen 60 mails bij Inlichtingen, 60 bij Klantenservice en 176 bij elk van de vijf andere afdelingen. Op de resultaatpagina van elke proef staat hoeveel mails per afdeling goed en verkeerd zijn ingedeeld.</p>
    <p><a href="./#promptproeven">Naar alle metingen</a></p></section>'''


if __name__ == '__main__':
    from exporteer_finetuning import DOCS, pagina
    # Ook in een schone checkout zonder lokale meetbestanden blijft de
    # gepubliceerde vorige reeks staan.
    index = DOCS / 'index.html'
    bestaand = index.read_text()
    begin = bestaand.index('<section id="promptproeven"')
    einde = bestaand.index('<section id="inlichtingen"', begin)
    (DOCS / PAGINA).write_text(pagina('Qwen testen met en zonder LoRA', artikel(), PAGINA))
    index.write_text(bestaand[:begin] + wachtrij() + '\n' + bestaand[einde:])
