"""Vervang uitsluitend de 65 onduidelijke mails per set door nieuwe voorbeelden."""
from collections import Counter
import json
from pathlib import Path
import random

from prompt_zeven_data import PAD, SCENES, VOORBEELDEN
from zeven_data import DOEL, HAND, MAP, ONDERWERPEN, Tekstindex, lees, maak_mail, toevoegen

DATA = MAP.parent/'duizend'
VALIDATIE = DATA/'validatie.jsonl'
EIND = DATA/'eindtest.jsonl'
EXTRA = {k: (5 if n == 55 else 11) for k,n in DOEL.items() if k != HAND}
VERDELING = {k:DOEL[k]+n for k,n in EXTRA.items()}

NIEUW = {
'inlichtingen': [
    'Welke regio bedienen jullie vanuit de werkplaats? Het gaat om een adres in {plaats}.',
    'Rekenen jullie voorrijkosten als de monteur alleen een diagnose stelt?',
    'Wat is de gebruikelijke garantietermijn op nieuw geplaatste onderdelen?',
    'Hoe werkt het bij jullie als een verhuurder de opdrachtgever is?',
    'Hebben jullie een algemeen overzicht van de tarieven voor onderzoek aan {apparaat}?',
],
'nieuwe_reparaties': [
    'Kunnen jullie voor het eerst langskomen voor {apparaat}? {storing}.',
    'Ik wil een nieuwe storing aanmelden in {plaats}. {storing}. Graag een huisbezoek.',
    'Sinds de stroomuitval doet {apparaat} niets meer. Wie kan het komen maken?',
    'Zouden jullie iemand voor {apparaat} kunnen sturen? Een afspraak heb ik nog niet.',
    'Het gaat om een nieuw defect. {storing}. Ik wil dit door een monteur laten oplossen.',
    'Ik heb nog nooit een reparatie bij jullie aangemeld. Kunnen jullie {apparaat} nakijken?',
],
'planning': [
    'Mijn afspraak van {moment} moet helaas vervallen, ik ben dan in het ziekenhuis.',
    'Mijn werkrooster is veranderd. Mag het geboekte bezoek van {moment} naar {alternatief}?',
    'De monteur staat al ingepland. Kunnen jullie bij de afspraak noteren dat hij achterom moet?',
    'Ik kreeg twee verschillende tijden voor hetzelfde huisbezoek. Welk tijdstip staat nu vast?',
    'Jullie zouden {moment} komen. Ik bevestig hierbij dat mijn huisgenoot dan thuis is.',
    'Graag de afspraak voor {apparaat} een week uitstellen, de sleutel is nog niet overgedragen.',
],
'nazorg': [
    'Uw collega was hier gisteren al voor dit probleem. {storing}. Kan hij er opnieuw naar kijken?',
    'De reparatie aan {apparaat} heeft maar drie dagen geholpen. Graag dezelfde klus weer oppakken.',
    'Na montage door uw monteur zit {onderdeel} scheef. Ik wil het onder garantie laten rechtzetten.',
    'Ik ben niet tevreden over de afwerking van de reparatie aan {apparaat}. Kunt u dit alsnog herstellen?',
    'De storing waarvoor jullie in {plaats} zijn geweest is terug. Graag een vervolg op het vorige bezoek.',
    'De reparatiebon staat op afgerond maar het mankement is nog precies hetzelfde. {storing}.',
],
'onderdelen': [
    'Ik zoek voor {apparaat} alleen {onderdeel}. Kunnen jullie het naar {plaats} verzenden?',
    'Ik heb {onderdeel} in de verkeerde maat besteld. Hoe ruil ik het om?',
    'De bezorger heeft mijn pakket met {onderdeel} nog niet ontvangen. Wanneer versturen jullie het?',
    'Wat is de losse verkoopprijs van {onderdeel} voor {apparaat}? Ik plaats het zelf.',
    'Willen jullie {onderdeel} opzijleggen zodat ik het deze week kan ophalen?',
    'Het bestelde artikel past niet op {apparaat}. Kunnen jullie een passende vervanger leveren?',
],
'facturatie': [
    'Ik mis het factuurnummer op de rekening voor {apparaat}. Kunnen jullie die opnieuw sturen?',
    'De betaling van mijn nota is twee keer afgeschreven. Mag ik één bedrag terug?',
    'Ik wil de factuur voor het bezoek in {plaats} op mijn bedrijfsnaam laten zetten.',
    'Mijn bank heeft de overboeking geweigerd. Graag een nieuwe betaallink voor de openstaande rekening.',
    'Kunnen jullie uitleggen welke uren op de rekening voor {apparaat} zijn gezet?',
    'Mijn overschrijving en de herinnering hebben elkaar gekruist. Staat het saldo nu op nul?',
],
'klantenservice': [
    'Verzet mijn bestaande afspraak naar {alternatief} en stuur mij ook de factuur van een eerdere reparatie.',
    'Ik wil {onderdeel} bestellen en heb daarnaast een klacht over het werk van de monteur van gisteren.',
    'Graag een monteur voor een nieuw defect aan {apparaat}. Mag ik ook jullie algemene voorwaarden ontvangen?',
    'Hoe werkt het onderhoudscontract? Los daarvan moet ik de boeking voor {moment} afzeggen.',
    'Ik heb twee verzoeken. Ik wil een onderdeel omruilen en een oude dubbele betaling terug laten boeken.',
]}


def genereer():
    oud = {'validatie':lees(MAP/'validatie.jsonl'), 'eindtest':lees(PAD)}
    basis = lees(MAP/'train.jsonl') + lees(MAP/'eindtest.jsonl') + sum(oud.values(), [])
    voorbeelden = [dict(mail=x.split(' → ')[0]) for x in VOORBEELDEN.splitlines()[1:]]
    index = Tekstindex(basis + voorbeelden)
    rng = random.Random(731965)
    for split,records in oud.items():
        assert Counter(r['afdeling'] for r in records) == DOEL
        pool = NIEUW if split=='validatie' else SCENES
        extra = []
        for label,n in EXTRA.items():
            for i in range(n):
                for _ in range(500):
                    r,_ = maak_mail(split,label,i,rng.choice(tuple(ONDERWERPEN)),rng,
                                    template=pool[label][i%len(pool[label])])
                    if toevoegen(index,r['mail']):
                        extra.append(dict(id=f'duizend-{split}-{len(extra)+1:03d}',
                                          onderwerp=r['onderwerp'],mail=r['mail'],afdeling=label))
                        break
                else:
                    raise ValueError(label)
        rng.shuffle(extra)
        nieuw = [r if r['afdeling'] != HAND else extra.pop() for r in records]
        assert not extra and Counter(r['afdeling'] for r in nieuw)==VERDELING
        assert len({r['id'] for r in nieuw})==1000
        yield split, nieuw


def maak():
    DATA.mkdir(exist_ok=True,parents=True)
    for split,records in genereer():
        tekst = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)
        pad = DATA/f'{split}.jsonl'
        if pad.exists():
            assert pad.read_text()==tekst, 'Een bestaande set is gewijzigd'
        else:
            pad.write_text(tekst)
        print(split, Counter(r['afdeling'] for r in records))


if __name__ == '__main__':
    maak()
