"""Volgorde en publicatie van de proeven na de hermeting."""
from html import escape
import json
from hermeet_finetuning import WACHTRIJ, WERK_HERMETING

WERK_PROMPTS = WERK_HERMETING.parent / "promptproeven"
INSTRUCTIES = {
    "huidig": "Bestaande instructie",
    "kort": "Korte instructie",
    "regels": "Beslisregels voor grensgevallen",
    "voorbeelden": "Twee trainingsvoorbeelden per afdeling",
    "volgorde": "Omgekeerde volgorde met dezelfde letters",
    "letters": "Andere letters bij dezelfde afdelingen",
}
FORMATEN = {
    "letter": "Eén letter",
    "naam": "Afdelingsnaam",
    "json": "JSON met afdeling",
    "reden": "JSON met afdeling en toelichting",
}
SLOT = {
    "train-opnieuw": "Train de gekozen methode vanaf de originele Qwen",
    "basis-oud": "Basismodel met oorspronkelijke prompt",
    "basis-nieuw": "Basismodel met nieuwe prompt",
    "getraind-oud": "Bestaande training met oorspronkelijke prompt",
    "getraind-nieuw": "Bestaande training met nieuwe prompt",
    "opnieuw-nieuw": "Nieuwe training met nieuwe prompt",
}


def fasen(namen):
    return [
        ("1. Welke Nederlandse instructie werkt het best?",
         "We vergelijken op 1.000 validatiemails. Bij elke instructie vragen we om één letter en laten we ruimte voor een langer antwoord. Zo zien we ook of Qwen zich aan het formaat houdt.",
         INSTRUCTIES),
        ("2. Welke antwoordvorm werkt het best?",
         "Met de beste instructie vergelijken we vier antwoordvormen. De lettermeting gebruiken we opnieuw. We tellen ongeldige antwoorden apart. Voor JSON beoordelen we de afdelingskeuze, zodat de openingsaccolade de zekerheid niet bepaalt.",
         {"vorm-"+k:v for k,v in FORMATEN.items()}),
        ("3. Wat doet de nieuwe instructie met de opgeslagen modellen?",
         "We kiezen de beste nieuwe instructie op validatie en behouden waar nodig de geleerde lettercodes. Een classificatielaag kiest direct een afdeling. We vergelijken alle methoden met hun eerdere validatie, zonder opnieuw te trainen.",
         {"model-"+m: namen[m][0] if m in namen else "Volledig + classificatielaag" for m in WACHTRIJ}),
        ("4. Levert opnieuw trainen extra winst op?",
         "We kiezen de methode en drempels op validatie. De nieuwe training begint bij het oorspronkelijke Qwen-model met dezelfde 20.000 trainingsmails. Daarna gebruiken we voor alle vijf vergelijkingen dezelfde 1.000 nieuwe eindtestmails. De nieuwe training krijgt een eigen drempel op validatie.",
         SLOT),
    ]


def promptwachtrij(namen):
    pad = WERK_PROMPTS / "voortgang.json"
    voortgang = json.loads(pad.read_text()) if pad.exists() else {}
    html = ['<section class="chapter" id="promptproeven"><h2>Vervolgproeven met Nederlandse prompts</h2>',
            '<p>Deze wachtrij volgt op de combinatieproef. We voeren één proef tegelijk uit. KS staat voor Klantenservice. Automatisch goed telt correcte specialist en correcte KS samen. Ongeldig is een aparte controle op het antwoordformaat.</p>']
    velden = ("drempel", "cijfer", "automatisch_goed", "goed_specialist", "goed_klantenservice",
              "terecht_handmatig", "verkeerde_specialist", "verkeerde_klantenservice", "onnodig_handmatig",
              "ongeldig", "training", "meetduur")
    for titel, tekst, taken in fasen(namen):
        html.append(f'<h3>{titel}</h3><p>{tekst}</p><div class="table-frame results" role="region" aria-label="{titel}" tabindex="0"><table><thead><tr>')
        for kop in ("Proef", "Status", "Drempel", "Cijfer /10", "Automatisch goed", "Goed specialist", "Goed KS",
                    "Terecht handmatig", "Verkeerde specialist", "Verkeerd KS", "Onnodig handmatig", "Ongeldig", "Training", "Meetduur"):
            html.append(f'<th scope="col">{kop}</th>')
        html.append('</tr></thead><tbody>')
        for key, naam in taken.items():
            rij = voortgang.get(key, {})
            status = rij.get("status", "Gepauzeerd" if key in SLOT else "In wachtrij")
            if rij.get("pagina") or (status == "Klaar" and (key in INSTRUCTIES or key.startswith(("vorm-", "model-")))):
                naam = f'<a href="prompt-{key}.html">{escape(naam)}</a>'
            html.append(f'<tr id="proef-{key}"><th scope="row">{naam}</th><td>{escape(status)}</td>')
            html.extend(f'<td>{escape(str(rij.get(k, "")))}</td>' for k in velden)
            html.append('</tr>')
        html.append('</tbody></table></div>')
    return ''.join(html)+'</section>'
