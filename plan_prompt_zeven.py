"""Plan voor de volgende reeks. Publiceren start geen model of training."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGINA = 'testplan-prompts.html'
STAND = ROOT / 'proef' / 'prompt-zeven' / 'voortgang.json'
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
    ('D · Welke prompt werkt het best zonder training?',
     'Alle zes proeven gebruiken het oorspronkelijke model en dezelfde 1.000 validatiemails.',
     [(k, v[0], '1–3 min' if k in ('D5','D6') else '1–2 min') for k,v in PROMPTS.items()]),
    ('E · Wat voegt LoRA toe?',
     'E1 en E2 gebruiken dezelfde bewaarde adapter. E3 gaat alleen door als de nieuwe prompt op het basismodel meer goede eerste keuzes maakt dan D1. Dan trainen we een nieuwe adapter met 20.000 mails.',
     [('E1', 'Bestaande LoRA met huidige prompt', '1–2 min'),
      ('E2', 'Bestaande LoRA met beste nieuwe prompt', '1–3 min'),
      ('E3', 'LoRA opnieuw trainen met beste nieuwe prompt', '45–120 min')]),
    ('F · Welke combinatie werkt op nieuwe mails?',
     'Vooraf leggen we alle keuzes vast. Elke variant krijgt dezelfde 1.000 nieuwe eindtestmails. F5 volgt alleen na E3.',
     [('F1', 'Basismodel met huidige prompt', '1–2 min'),
      ('F2', 'Basismodel met beste nieuwe prompt', '1–3 min'),
      ('F3', 'Bestaande LoRA met huidige prompt', '1–2 min'),
      ('F4', 'Bestaande LoRA met beste nieuwe prompt', '1–3 min'),
      ('F5', 'Nieuwe LoRA met beste nieuwe prompt', '1–3 min')]),
)
VOLGORDE = tuple(code for _, _, taken in FASEN for code, _, _ in taken)
VOORWAARDELIJK = {'E3', 'F5'}


def wachtrij(stand=None):
    if stand is None:
        stand = json.loads(STAND.read_text()) if STAND.exists() else {}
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
    aantal = f'{klaar} van {len(VOLGORDE)} proeven klaar'
    if overgeslagen:
        aantal += f' · {overgeslagen} overgeslagen'
    delen = [f'''<section id="promptproeven" class="chapter">
    <header class="tutorial-title"><h1>Wachtrij voor de nieuwe promptproeven</h1>
    <p class="eyebrow">{status} · {aantal}</p>
    <p>Kan Qwen meer mails goed doorsturen met een andere Nederlandse prompt? En hoeveel voegt LoRA daarna nog toe?</p>
    <p><a href="{PAGINA}">Testplan en zes prompts</a> · <a href="#inlichtingen">Vorige resultaten met zeven afdelingen</a></p></header>
    <p>We draaien één proef tegelijk. Twaalf proeven staan vast. Twee hangen af van de eerste resultaten. Reken op ongeveer 12–30 minuten voor de vaste proeven. Met een nieuwe training komt daar naar schatting 46–123 minuten bij. De voorbereiding van de nieuwe eindtest valt buiten die tijden. We tonen de eerste keuze op 935 duidelijke mails. De 65 onduidelijke mails staan apart op de detailpagina’s.</p>''']
    kolommen = [('aantal','Goed /935'), ('missers','Fout /935'), ('direct','Eerste keuze goed'),
                ('ms','ms/mail'), ('gb','Piekgeheugen'), ('duur','Duur')]
    for titel, uitleg, taken in FASEN:
        kop = ''.join(f'<th scope="col">{k}</th>' for k in ['Nr.', 'Proef', 'Status', 'Schatting', *(naam for _,naam in kolommen)])
        delen.append(f'''<h3>{titel}</h3><p>{uitleg}</p>
        <div class="table-frame results" role="region" aria-label="{titel}" tabindex="0">
        <table><thead><tr>{kop}</tr></thead><tbody>''')
        for code, naam, tijd in taken:
            r = stand.get(code, {})
            staat = r.get('status', 'Voorwaardelijk' if code in VOORWAARDELIJK else 'In wachtrij')
            link = f'{PAGINA}#{code if code in PROMPTS else code[0]}'
            if code == 'E3' and staat == 'Bezig':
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
    prompts = []
    for code,(naam, systeem, inhoud) in PROMPTS.items():
        rol = f'<p>Systeembericht</p><div class="command"><pre><code>{escape(systeem)}</code></pre></div><p>Gebruikersbericht</p>' if systeem else ''
        prompts.append(f'<h3 id="{code}">{code} · {naam}</h3>{rol}<div class="command"><pre><code>{escape(inhoud)}</code></pre></div>')
    return f'''<header class="tutorial-title"><h1>Wat kan een betere prompt opleveren?</h1>
    <p>Kan het bestaande e-mailfilter vaker zelf de juiste afdeling kiezen? We veranderen eerst de instructie en daarna pas de training.</p>
    <p><a href="./#promptproeven">Bekijk de wachtrij en de resultaten</a></p></header>
    <section class="chapter"><h2>Waarom deze proef?</h2>
    <p>Met de bestaande prompt koos het <a href="zeven-C2.html">basismodel in C2</a> bij 147 van de 935 duidelijke mails de juiste afdeling. Met <a href="zeven-C5.html">LoRA in C5</a> waren dat er 636. Kunnen we dat verschil met een betere prompt kleiner maken? En helpt die prompt de getrainde versie ook?</p>
    <p>In een echt e-mailfilter is een drempel handig om te bepalen wanneer een medewerker moet meekijken. In dit experiment willen we weten hoe vaak Qwen zelf meteen de juiste afdeling kiest. Daarom vergelijken we alleen de eerste keuzes, zonder drempel, strafpunten of correctie voor de voorkeur van Qwen voor bepaalde woorden.</p>
    <p>De vorige cijfers zijn achtergrondinformatie. Binnen elke fase krijgt elke variant exact dezelfde mails. We werken steeds met Qwen2.5 0,5B Instruct, dezelfde zeven afdelingen en dezelfde zeven mogelijke antwoorden.</p></section>
    <section class="chapter" id="D"><h2>D · Zes Nederlandse prompts</h2>
    <p>We veranderen per proef één onderdeel van D1. Alleen D3 vervangt de standaard systeemtekst van Qwen. De andere varianten gebruiken de standaard chatopmaak van het model. De tekst tussen vierkante haken vullen we per mail in. Het antwoord begint telkens met <code>Trefwoord:</code>. MLX vergelijkt daarna de scores van de zeven woorden.</p>
    {''.join(prompts)}
    <p>De zeven korte voorbeelden in D6 zijn speciaal voor de instructie geschreven. Ze blijven voor iedere mail gelijk. Bij alle zes prompts passen de volledige trainingsmails en validatiemails binnen de limiet van 512 tokens. De zeven antwoorden passen inclusief de voorafgaande spatie elk in één token.</p></section>
    <section class="chapter"><h2>Hoe kiezen we de beste prompt?</h2>
    <p>We gebruiken de bestaande 1.000 validatiemails. Bij 935 daarvan hoort één afdeling. Bij de overige 65 is vooraf bepaald dat er meer informatie nodig is. Qwen kan alleen een van de zeven afdelingen kiezen. Daarom laten we die 65 buiten de score en tonen we ze apart op iedere detailpagina.</p>
    <p>Het resultaat is het percentage juiste eerste keuzes op de 935 duidelijke mails. Elke mail telt even zwaar. Bij een gedeelde eerste plaats kiezen we het laagste proefnummer. We vergelijken de aantallen vóór het afronden van de percentages.</p>
    <p><strong>Wanneer trainen we opnieuw?</strong> De beste van D2 tot en met D6 moet meer mails goed indelen dan D1. Bij gelijke of lagere prestaties slaan we E3 en F5 over. We meten dan wel of die beste nieuwe prompt de bestaande adapter helpt.</p></section>
    <section class="chapter" id="E"><h2>E · Dezelfde adapter of opnieuw trainen?</h2>
    <p>In E1 gebruiken we de oorspronkelijke prompt met de <a href="zeven-B2.html">LoRA-adapter van stap 1.500</a>. In E2 veranderen we alleen de prompt. De adapter blijft gelijk. We vergelijken het aantal goede eerste keuzes op dezelfde validatieset. De bestaande adapter is in de eerdere reeks geselecteerd met de toenmalige puntentelling.</p>
    <p>Als de nieuwe prompt aan de voorwaarde voldoet, trainen we in E3 een nieuwe LoRA-adapter vanaf de originele Qwen. We houden dezelfde 20.000 trainingsmails, volgorde en trainingsinstellingen aan. We wijzigen alleen de prompt. We controleren na elke 100 stappen, bewaren de versie met de meeste juiste eerste keuzes op de 935 duidelijke validatiemails en stoppen na minimaal één ronde van 2.500 stappen zodra vijf controles achter elkaar geen verbetering hebben opgeleverd. De bovengrens blijft 50.000 stappen.</p>
    <p>De vorige LoRA-training duurde 42 minuten en 19 seconden. Voor E3 schatten we 45 tot 120 minuten. Een langere prompt of extra trainingsrondes kunnen de proef langer laten duren.</p></section>
    <section class="chapter" id="F"><h2>F · De eindtest op 1.000 nieuwe mails</h2>
    <p>We hebben de fouten van de vorige eindtest al bekeken. Daarom reserveren we voor deze vergelijking een nieuwe set met dezelfde verdeling per afdeling, inclusief 65 mails die handmatige beoordeling vereisen. We controleren de set op overlap met de trainingsmails, validatiemails, eerdere eindtest en promptvoorbeelden. Vóór de eerste eindmeting leggen we de set, de gekozen prompt, de modellen en alle meetinstellingen vast.</p>
    <ul class="use-cases">
      <li><strong>F1 en F2.</strong> Hoeveel wint het basismodel met alleen de nieuwe prompt?</li>
      <li><strong>F3 en F4.</strong> Helpt dezelfde wijziging ook bij de bestaande LoRA-adapter?</li>
      <li><strong>F2 en F4.</strong> Welk verschil maakt de bestaande adapter bij dezelfde nieuwe prompt?</li>
      <li><strong>F4 en F5.</strong> Wat levert opnieuw trainen op ten opzichte van hergebruik van de adapter?</li>
      <li><strong>F2 en F5.</strong> Hoeveel beter werkt een model dat met de nieuwe prompt is getraind dan het basismodel met diezelfde prompt?</li>
    </ul>
    <p>Na elke proef werken we de wachtrij bij. We tonen het aantal en percentage juiste eerste keuzes, het aantal fouten, de duur, de mediane rekentijd en het piekgeheugen. Per proef tonen we de resultaten per afdeling en de verdeling van de 65 onduidelijke mails. Bij E3 komen ook de beste stap, de uitgevoerde stappen en de validatiegrafiek.</p>
    <p><a href="./#promptproeven">Naar de wachtrij</a></p></section>'''


if __name__ == '__main__':
    from exporteer_finetuning import DOCS, pagina
    # Ook in een schone checkout zonder lokale meetbestanden blijft de
    # gepubliceerde vorige reeks staan.
    index = DOCS / 'index.html'
    bestaand = index.read_text()
    begin = bestaand.index('<section id="promptproeven"')
    einde = bestaand.index('<section id="inlichtingen"', begin)
    (DOCS / PAGINA).write_text(pagina('Testplan voor Nederlandse prompts', artikel(), PAGINA))
    index.write_text(bestaand[:begin] + wachtrij() + '\n' + bestaand[einde:])
