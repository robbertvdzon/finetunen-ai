"""Reproduceer de drie aparte datasets voor het experiment met zeven afdelingen."""
from collections import Counter
import json
from pathlib import Path
import random

from maak_train20k import (INTENTIES, PROFIELEN, VORMEN, slot, schrijf_mail, Tekstindex,
                           normaliseer, woordgroepen, lees)
from maak_dataset import maak_mail, ONDERWERPEN
from maak_grotere_meetsets import DATA, SCENARIOS, NIEUWE_SCENARIOS, HANDMATIG
from plan_inlichtingen import AFDELINGEN

ROOT = Path(__file__).resolve().parent
MAP = DATA / 'zeven'
NAMEN = [naam.lower().replace(" ", "_") for naam, _, _ in AFDELINGEN]
HAND = "handmatig_uitzoeken"
DOEL = dict.fromkeys(NAMEN,165) | {"inlichtingen":55,"klantenservice":55,HAND:65}
VALIDATIE = [
    "Wat is het algemene tarief voor een bezoek? Ik wil tegelijk een eerste reparatie voor {apparaat} aanvragen.",
    "Kunnen jullie mijn afspraak van {moment} annuleren en mijn dubbele betaling terugstorten?",
    "Willen jullie de reparatie van vorige week opnieuw beoordelen én mijn factuur splitsen?",
    "Kunnen jullie mij {onderdeel} leveren en ook mijn afspraak van {moment} verplaatsen?",
    "Hoe werkt jullie garantie? Verder wil ik de naam op een bestaande nota wijzigen.",
    "Graag de betaling van mijn nota controleren. Daarnaast wil ik {onderdeel} bestellen.",
]
TEST = {
"inlichtingen": [
    "Ik ben bezig met een verhuizing naar {plaats}. Valt dat binnen jullie werkgebied?",
    "Kan een bedrijf een onderhoudscontract voor {apparaat} afsluiten? Ik oriënteer me alleen.",
    "Waar vind ik de tarieven voor een huisbezoek buiten kantooruren?",
    "Hoe lang blijft jullie prijsopgave voor herstel geldig?",
    "Nemen jullie afgedankte apparaten in als repareren geen optie is?",
    "Mijn vader heeft geen internet. Kan hij ook telefonisch klant worden?",
    "Mogen huurders rechtstreeks bij jullie aankloppen of moet dat via de eigenaar?",
],
"nieuwe_reparaties": [
    "Ik wil graag voor het eerst hulp met {apparaat}. {storing}. Kunnen jullie dat maken?",
    "Bij ons op de zaak is {apparaat} uitgevallen. Wie kan hier een reparatiebon voor openen?",
    "Er is nog niemand langs geweest. {storing}. Kunnen jullie een vakman naar {plaats} sturen voor {apparaat}?",
    "Hoe kan ik dit defect laten oplossen? {apparaat} doet sinds vandaag raar. {storing}.",
    "De buren hebben jullie aangeraden. Neem mijn melding over {apparaat} alsjeblieft in behandeling, want {storing}.",
    "Ik heb nog geen dossier. Kunnen jullie onderzoek doen aan {apparaat}? {storing}.",
    "Wij willen een reparatie aanvragen aan {apparaat}. Het probleem is als volgt. {storing}.",
],
"planning": [
    "Onze boeking voor {moment} staat nog op het oude adres. Mag de technicus naar {plaats} komen?",
    "De afspraak voor {apparaat} hoeft niet meer door te gaan. Willen jullie de reservering schrappen?",
    "Ik zie {moment} in de bevestiging. Is er nog plek op {alternatief} in plaats daarvan?",
    "De bel is stuk. Geef de collega die al is ingepland voor {moment} door dat hij achterom kan.",
    "Ik heb een tijdslot voor {apparaat} maar zie geen eindtijd. Tot hoe laat moet ik thuisblijven?",
    "Ik wil het geplande bezoek graag een week uitstellen vanwege ziekte.",
    "Hierbij bevestig ik dat de afspraak voor {moment} toch door kan gaan. Willen jullie dat noteren?",
],
"nazorg": [
    "De reparatie aan {apparaat} leek geslaagd. Twee dagen later weer hetzelfde. {storing}. Kunnen jullie terugkomen?",
    "Er is tijdens de laatste onderhoudsbeurt iets afgebroken. Ik wil dit bij de oorspronkelijke klus laten herstellen.",
    "De nieuwe aansluiting die uw collega heeft gemaakt zit los. Ik verwacht dat hij dit komt rechtzetten.",
    "Sinds de monteur {apparaat} weer in elkaar zette hoor ik een tik. Willen jullie dit nalopen?",
    "Mijn oude werkbon staat op opgelost terwijl {apparaat} nog steeds uitvalt. Graag heropenen.",
    "Vorige week is {onderdeel} vervangen door jullie. Hetzelfde euvel is terug, valt dit onder het uitgevoerde werk?",
    "De herstelpoging bij ons in {plaats} heeft niet geholpen. Kunnen we die klus voortzetten?",
],
"onderdelen": [
    "Voor mijn eigen reparatie zoek ik {onderdeel} van {apparaat}. Kunnen jullie er eentje opsturen?",
    "Ik heb de verkeerde maat ontvangen. Kan ik {onderdeel} omwisselen voor een passend exemplaar?",
    "Wanneer wordt {onderdeel} uit mijn bestelling nageleverd?",
    "Ik haal het zelf op en monteer het ook zelf. Wat vragen jullie voor {onderdeel} van {apparaat}?",
    "Op de doos staat een ander typenummer. Past de geleverde vervanger van {onderdeel} wel op {apparaat}?",
    "Willen jullie twee stuks van dit artikel voor mij apart leggen? Het gaat om {onderdeel}.",
    "Is er een alternatief leverbaar voor {onderdeel}? De fabrikant maakt dit type niet meer.",
],
"facturatie": [
    "Ik herken de uren op de rekening voor {apparaat} niet. Mag ik een specificatie?",
    "Het afgeschreven bedrag is hoger dan op de nota. Wanneer ontvang ik het verschil terug?",
    "Ik heb per ongeluk het verkeerde betalingskenmerk gebruikt. Is mijn betaling wel verwerkt?",
    "Willen jullie het rekeningnummer op de creditnota controleren voordat het geld teruggaat?",
    "De factuur staat op mijn privénaam. Ik heb een nieuwe versie nodig op naam van de zaak.",
    "Op de bon van {apparaat} staan tweemaal reiskosten, kunnen jullie dat corrigeren?",
    "De betaallink voor het herstel in {plaats} is verlopen. Sturen jullie een nieuwe?",
],
"klantenservice": [
    "Mag ik de voorwaarden voor zakelijke klanten ontvangen? Ook moet de tenaamstelling op mijn laatste factuur anders.",
    "Ik wil {onderdeel} los kopen en ik wil de monteur van {moment} afbellen.",
    "Kunnen jullie een eerste bezoek voor {apparaat} regelen en vertellen hoe hoog de voorrijkosten doorgaans zijn?",
    "Twee dingen graag. Ik wacht op een terugbetaling en wil het bezoek van {moment} een week opschuiven.",
    "Naast de fout op mijn laatste rekening wil ik ook het vorige herstel opnieuw laten controleren.",
    "Stuur mij de prijslijst voor huisbezoeken en reserveer ook {onderdeel} voor me.",
    "Ik heb een los onderdeel besteld dat nog niet binnen is. Los daarvan wil ik een dubbele afschrijving melden.",
],
HAND:[
    "Mijn collega gaf mij jullie nummer en zei dat ik het even moest regelen. Weten jullie waar het over gaat?",
    "Ik kreeg iets van jullie over {apparaat} maar kan het niet meer vinden. Wat was de bedoeling?",
    "Er zou nog iets zijn met ons adres in {plaats}. Kunnen jullie mij bijpraten?",
    "In mijn agenda staat alleen jullie naam bij {moment}. Ik weet niet of dat een herinnering of iets anders is.",
    "Ik ben het overzicht kwijt. Hebben jullie nog iets van mij nodig voor {apparaat}?",
    "Op het briefje van de vorige bewoner staat dat ik contact moet opnemen. Er staat verder niets bij.",
    "Kunnen jullie hier nog even naar kijken? De bijlage krijg ik niet meegestuurd en ik weet zelf de details niet.",
]}


def toevoegen(index, mail):
    tekst=normaliseer(mail)
    groepen=woordgroepen(tekst)
    if not index.voldoende_anders(tekst,groepen):
        return False
    index.voeg_toe(tekst,groepen)
    return True


def schrijf(naam, regels, rng):
    rng.shuffle(regels)
    pad=MAP/f"{naam}.jsonl"
    with pad.open("w") as uit:
        for i,r in enumerate(regels,1):
            uit.write(json.dumps(dict(id=f"zeven-{naam}-{i:05}",**{k:r[k] for k in ("onderwerp","mail","afdeling")}),ensure_ascii=False)+"\n")
    print(naam,Counter(r["afdeling"] for r in regels))


def maak():
    rng=random.Random(713)
    MAP.mkdir(exist_ok=True)
    train=[r for r in lees(ROOT/'data/train-20000.jsonl') if r['afdeling']!='klantenservice']
    index=Tekstindex(train)
    profielen=[r.split('|') for r in PROFIELEN.splitlines()]
    intenties=INTENTIES['klantenservice']
    info=[x for f in ('orientatie','voorwaarden','proces') for x in intenties[f].strip().splitlines()]
    dubbel=intenties['twee_gelijkwaardige_verzoeken'].strip().splitlines()
    vragen=[
        "Hoe lang is de garantie op reparaties?", "Wat zijn jullie openingstijden?",
        "Hoe werkt aanmelden als zakelijke klant?", "Wat is het gebruikelijke onderzoekstarief?",
        "Kan ik als huurder rechtstreeks klant worden?", "Waar kan ik jullie algemene voorwaarden vinden?"]
    verzoeken=["Verzet mijn bestaande afspraak van {dag} naar {andere_dag}.",
               "Ik wil een kopie van mijn betaalde factuur.", "Ik wil {onderdeel} los aanschaffen.",
               "Mijn reparatie is niet gelukt. Kunnen jullie terugkomen?",
               "Ik wil een eerste bezoek voor {apparaat} aanvragen."]
    dubbel += [a+" "+b for a in vragen for b in verzoeken]
    dubbel += [a+" "+b for a in verzoeken for b in verzoeken if a!=b and not (a in verzoeken[3:] and b in verzoeken[3:])]
    for label,pool in [('inlichtingen',info),('klantenservice',dubbel)]:
        for i in range(1667):
            for _ in range(500):
                onderwerp,mail=schrijf_mail(rng,pool[i%len(pool)],'',slot(rng,rng.choice(profielen)),rng.choice(tuple(VORMEN)),False,False)
                if toevoegen(index,mail):
                    train.append(dict(onderwerp=onderwerp,mail=mail,afdeling=label))
                    break
            else: raise ValueError(label)
    assert len(train)==20000
    schrijf('train',train,rng)
    valid=[]
    for r in lees(DATA/'validatie-1000.jsonl'):
        if r['afdeling']=='klantenservice':
            if r['scenario'].endswith('-09') or sum(x['afdeling']=='inlichtingen' for x in valid)>=55:
                continue
            r['afdeling']='inlichtingen'
        if toevoegen(index,r['mail']):
            valid.append(r)
    for split,records in [('validatie',valid),('eindtest',[])]:
        if split=='eindtest':
            for bron in ('eindtest','eindtest-1000'):
                for r in lees(DATA/(bron+'.jsonl')):
                    t=normaliseer(r['mail'])
                    index.voeg_toe(t,woordgroepen(t))
        for label,n in DOEL.items():
            for i in range(n-sum(x['afdeling']==label for x in records)):
                for _ in range(500):
                    pool=TEST[label] if split=='eindtest' else VALIDATIE
                    if split=='validatie' and label!='klantenservice':
                        if label==HAND:
                            pool=HANDMATIG[split]
                        elif label=='inlichtingen':
                            pool=NIEUWE_SCENARIOS[split]['klantenservice'][:2]
                        else:
                            pool=SCENARIOS[split][label]+list(NIEUWE_SCENARIOS[split][label])
                    r,_=maak_mail(split,label,i%len(pool),rng.choice(tuple(ONDERWERPEN)),rng,template=pool[i%len(pool)])
                    if toevoegen(index,r['mail']):
                        records.append(r)
                        break
                else: raise ValueError(label)
        assert Counter(x['afdeling'] for x in records)==DOEL
        schrijf(split,records,rng)


if __name__=='__main__':
    maak()
