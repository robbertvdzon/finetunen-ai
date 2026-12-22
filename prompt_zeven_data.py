"""Maak één vooraf vastgelegde, afzonderlijke eindtest voor de promptproeven."""
from collections import Counter
import json
import random

from plan_prompt_zeven import STAND, VOORBEELDEN
from zeven_data import DOEL, HAND, MAP, ONDERWERPEN, Tekstindex, lees, maak_mail, toevoegen

PAD = STAND.parent / 'eindtest.jsonl'

SCENES = {
'inlichtingen': [
    'Hebben jullie een vast bedrag voor onderzoek aan {apparaat}, ook als je daarna afziet van herstel?',
    'Wat is bij jullie de normale wachttijd in {plaats}? Ik wil me voorlopig alleen oriënteren.',
    'Is een kassabon bij jullie verplicht om een reparatie te kunnen aanvragen?',
    'Doen jullie ook huisbezoeken in het weekend en wat is dan de toeslag?',
    'Wie mag bij een huurwoning toestemming geven voor een reparatie aan {apparaat}?',
    'Hebben jullie voor {apparaat} een overzicht van de merken die jullie in behandeling nemen?',
    'Kan ik bij jullie ook terecht als ik {apparaat} niet bij jullie heb gekocht?',
    'Wat houdt jullie onderhoudscontract voor particulieren precies in?',
    'Is een afspraak aan huis mogelijk voor {apparaat} op een adres in {plaats}? Ik vraag dit alleen ter informatie.',
    'Hoe lang blijft jullie prijsopgave doorgaans geldig?',
],
'nieuwe_reparaties': [
    'Sinds vannacht gedoe met {apparaat}. {storing}. Kan er voor het eerst iemand naar kijken?',
    'Voor {apparaat} in {plaats} zoek ik een monteur. Ik heb dit nog nergens aangemeld.',
    'De handleiding helpt mij niet verder. {storing}. Willen jullie hiervoor een werkbon openen?',
    'Ik wil {apparaat} door jullie laten herstellen. Er is nog geen afspraak gemaakt.',
    'Nieuwe melding voor de technische dienst. {storing}. Wie kan dit komen oplossen?',
    'Bellen lukt niet, dus bij deze mijn verzoek om een monteur voor {apparaat}. {storing}.',
    'Het gaat om {apparaat} van mijn vader in {plaats}. Kan iemand het defect bij hem thuis onderzoeken?',
    'Na de verhuizing werkt {apparaat} niet meer naar behoren. Ik wil een eerste bezoek boeken.',
    'Aan het adres in {plaats} is {apparaat} uitgevallen. Graag een nieuwe reparatie inplannen.',
    'Ik heb nog geen klantnummer. Wel een probleem met {apparaat}. Kunnen jullie dit op locatie verhelpen?',
    '{storing}. Dit is mijn eerste bericht over deze klacht. Graag een afspraak om dit te repareren.',
    'Kunnen jullie mij inschrijven voor een reparatie aan {apparaat}? Ik ben zelf niet technisch.',
],
'planning': [
    'Voor {moment} staat iemand van jullie op de lijst. Kan ik die plek ruilen voor {alternatief}?',
    'Het bezoek aan {plaats} staat al vast. Willen jullie de monteur vragen vooraf even te bellen?',
    'In jullie bevestiging lees ik {moment}. Ik kan alleen {alternatief}. Is omboeken nog mogelijk?',
    'Mijn buurman kan {moment} wel opendoen. Het bezoek voor {apparaat} mag dus doorgaan.',
    'Het ingeplande onderzoek aan {apparaat} gaat niet door, ik meld mij af voor {moment}.',
    'Ik wil het tijdvak van mijn geboekte huisbezoek weten. Ik heb alleen de dag genoteerd.',
    'Het adres voor de afspraak van {moment} is fout. Kunnen jullie dat nog aanpassen in de route?',
    'We hadden een monteur afgesproken voor {moment}, maar er is nog niemand. Hoe laat komt hij ongeveer?',
    'Klopt het dat jullie mijn afspraak voor {apparaat} hebben verschoven naar {moment}?',
    'Op mijn telefoon zie ik twee bevestigingen. Graag alleen het bezoek van {moment} laten staan.',
    'Graag de geplande afspraak in {plaats} een halve dag later laten beginnen als dat nog kan.',
    'Ik schrijf over het al geboekte bezoek aan huis. Is er eerder dan {moment} een gaatje vrijgekomen?',
],
'nazorg': [
    'Na de reparatie van vorige maand is het weer raak. {storing}. Kunnen jullie dit alsnog oplossen?',
    'De monteur heeft {apparaat} gisteren gerepareerd maar nog diezelfde avond kwam het probleem terug.',
    'Ik ben ontevreden over hoe {onderdeel} door jullie is gemonteerd. Het zit scheef. Graag een herstelbezoek.',
    'Sinds jullie onderhoud aan {apparaat} maakt het apparaat een nieuw geluid. Ik wil dit laten nakijken onder dezelfde opdracht.',
    'Het oude defect was maar een dag weg. Kunnen jullie het dossier van de vorige reparatie heropenen?',
    'De technicus heeft {apparaat} als hersteld gemeld. Bij thuiskomst blijkt dat het defect nog bestaat.',
    'Bij het sluiten van de behuizing heeft uw medewerker schade veroorzaakt aan {apparaat}. Ik meld dit als klacht over zijn werk.',
    'Sinds de vervanging van {onderdeel} door jullie collega doet zich precies hetzelfde probleem voor. Graag een vervolgbezoek.',
    'Mijn reparatie in {plaats} is afgerond, maar jullie oplossing houdt geen stand. Kan dezelfde vakman terug?',
    'Onder de garantie op het net uitgevoerde werk wil ik een klacht melden. {storing}.',
    'Gisteren was uw monteur bij ons in {plaats}. De proef leek goed te gaan, maar nu hapert alles weer.',
    'Het door jullie geplaatste onderdeel van {apparaat} is na twee dagen alweer los. Hoe gaan jullie dit herstellen?',
],
'onderdelen': [
    'Ik doe het onderhoud zelf. Kunnen jullie mij {onderdeel} van {apparaat} per post leveren?',
    'Is {onderdeel} van {apparaat} nog uit voorraad te bestellen?',
    'Ik kom vanuit {plaats} en wil {onderdeel} aan de balie afhalen. Kunnen jullie het klaarleggen?',
    'Mijn pakketje met de vervanger voor {onderdeel} ligt volgens de vervoerder nog bij jullie. Waar blijft het?',
    'Is {onderdeel} van {apparaat} ook tweedehands leverbaar? Ik wil alleen dat artikel.',
    'Bij het uitpakken blijkt {onderdeel} beschadigd. Ik wil graag een ander exemplaar toegestuurd krijgen.',
    'Ik zoek het bestelnummer van {onderdeel} voor {apparaat}. Ik kan het zelf aanbrengen.',
    'Mag ik het verkeerde artikel uit mijn bestelling terugsturen in ruil voor {onderdeel}?',
    'In de webwinkel vind ik {onderdeel} niet terug. Kunnen jullie het los aan mijn order toevoegen?',
    'Ik wil de bestelling voor {onderdeel} laten bezorgen op een afhaalpunt in {plaats}. Kan dat nog?',
    'Mijn bestelling voor {apparaat} is onvolledig. {onderdeel} ontbreekt nog in de doos.',
    'Voor {apparaat} heb ik alleen {onderdeel} nodig. Wat is de levertijd bij een losse bestelling?',
],
'facturatie': [
    'De nota van het bezoek in {plaats} mist een btw-nummer. Mag ik een gecorrigeerde versie voor mijn boekhouding?',
    'Mijn bank bevestigt dat de betaling voor {apparaat} is gelukt. Waarom staat er nog een saldo open?',
    'Ik heb de nota voor {apparaat} per ongeluk vanaf een andere rekening voldaan. Willen jullie die betaling koppelen?',
    'Is het mogelijk om de rekening van de reparatie in {plaats} in twee termijnen te voldoen?',
    'Ik heb na de creditfactuur nog geen bedrag op mijn rekening gezien. Is het al overgemaakt?',
    'Ik ben de bijlage met de factuur voor {apparaat} kwijt. Kunnen jullie dezelfde nota nogmaals mailen?',
    'Op mijn reparatiefactuur staat een onderdeel dat ik zelf had aangeleverd. Willen jullie het bedrag aanpassen?',
    'De uiterste betaaldatum op jullie herinnering ligt vóór de datum op de factuur. Welke datum geldt nu?',
    'Waarom is de afgesproken korting niet op de rekening voor {apparaat} verwerkt?',
    'Er is al contant afgerekend met de monteur in {plaats}. Graag de incasso ongedaan maken.',
    'De rekening staat nog op mijn oude adres in {plaats}. Ik heb voor de verzekering een gewijzigde factuur nodig.',
    'Voor de reparatie van {apparaat} heb ik te veel overgemaakt. Hoe krijg ik het teveel betaalde terug?',
],
'klantenservice': [
    'Graag de reparatienota op naam van mijn partner zetten. Daarnaast wil ik {onderdeel} apart laten opsturen.',
    'De afspraak van {moment} moet later. En ik wil ook graag jullie algemene garantievoorwaarden lezen.',
    'Mijn vorige reparatie aan {apparaat} is mislukt, ik wil een herstelbezoek. Ook heb ik een kopie van een andere rekening nodig.',
    'Verkopen jullie mij {onderdeel} los? Ik wil ook een openstaande nota in termijnen betalen.',
    'Ik wil de monteur van {moment} eerder laten komen en los daarvan een ongebruikt onderdeel uit mijn bestelling omruilen.',
    'Wat zijn jullie tarieven voor bedrijven? Daarnaast meld ik voor het eerst een defect aan {apparaat} waarvoor ik een monteur nodig heb.',
    'Kan mijn factuur opnieuw als pdf verstuurd worden? Willen jullie ook de afspraak voor {moment} annuleren?',
    'Voor {apparaat} wil ik een nieuw bezoek aanvragen. Verder wacht ik nog op een terugbetaling van een eerdere factuur.',
    'Waar staat jullie algemene prijslijst? En kunnen jullie mijn pakket met {onderdeel} traceren?',
    'Graag het mislukte herstel aan {apparaat} opnieuw oppakken en de betaling van mijn dubbele factuur terugboeken.',
],
HAND: [
    'Ik heb net de gegevens van {apparaat} bij elkaar gezocht. Wat wilde ik hier ook weer mee doen? Kunt u me bellen?',
    'Ik zou nog iets laten weten over {moment}. De rest van mijn aantekeningen ontbreekt helaas.',
    'In {plaats} weet niemand meer wie van ons dit met jullie zou regelen. Hebben jullie meer informatie?',
    'Het gaat om hetzelfde als in dat andere bericht. Dat bericht heb ik helaas gewist. Kunnen jullie contact opnemen?',
    'Er zit een sticker van jullie op {apparaat}. Mijn vader zei alleen dat ik even moest mailen.',
    'Sorry, ik stuur het nog een keer. Zie hieronder. De tekst lijkt steeds weg te vallen.',
    'Zouden jullie mij even willen terugbellen over de kwestie in {plaats}? Ik weet zelf niet waar het over gaat.',
    'Is het inmiddels gelukt met wat wij vorige keer bespraken? Meer gegevens heb ik momenteel niet.',
    'Mijn huisgenoot zegt dat jullie iets met {apparaat} te maken hebben. Weten jullie wat hij bedoelt?',
    'Er staat in mijn agenda dat ik {moment} iets moet doorgeven aan jullie, maar er staat niet bij wat.',
]}


def maak():
    rng = random.Random(731912)
    basis = [m for naam in ('train','validatie','eindtest') for m in lees(MAP/f'{naam}.jsonl')]
    voorbeelden = [dict(mail=x.split(' → ')[0]) for x in VOORBEELDEN.splitlines()[1:]]
    index = Tekstindex(basis + voorbeelden)
    records = []
    for label, aantal in DOEL.items():
        pool = SCENES[label]
        for i in range(aantal):
            for _ in range(500):
                r,_ = maak_mail('eindtest',label,i,rng.choice(tuple(ONDERWERPEN)),rng,template=pool[i%len(pool)])
                if toevoegen(index,r['mail']):
                    records.append({k:r[k] for k in ('onderwerp','mail','afdeling')})
                    break
            else:
                raise ValueError(label)
    rng.shuffle(records)
    assert Counter(r['afdeling'] for r in records) == DOEL
    tekst = ''.join(json.dumps(dict(id=f'prompt-eind-{i:04d}',**r),ensure_ascii=False)+'\n'
                    for i,r in enumerate(records,1))
    PAD.parent.mkdir(exist_ok=True,parents=True)
    if PAD.exists():
        assert PAD.read_text() == tekst, 'Bestaande eindtest wijkt af'
    else:
        PAD.write_text(tekst)
    print(Counter(r['afdeling'] for r in records))


if __name__ == '__main__':
    maak()
