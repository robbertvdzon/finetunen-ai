"""Publiceer alleen gecontroleerde resultaten van de seriële vergelijking."""
from datetime import datetime
from zoneinfo import ZoneInfo
from html import escape

from collections import Counter
from handleiding_reeks import document, link, doe_het_zelf, LOKAAL
from reeks_duizend import W, ROOT, REEKS, COMBI, TRAIN, VALIDATIE, EIND, vingerafdruk
from zeven_pagina import LABELS, lees, regels, duur, getal, tabel

DOCS=ROOT/'docs/methoden'
BEGIN='<!-- reeks-duizend -->'
EINDE='<!-- einde-reeks-duizend -->'


def aantal(n):
    return f'{n:,}'.replace(',','.')


def pct(n):
    return getal(n/10,1)+'%'


def moment(t):
    return datetime.fromtimestamp(t,ZoneInfo('Europe/Amsterdam')).strftime('%d-%m-%Y om %H.%M')


def schrijf(p,tekst):
    if not p.exists() or p.read_text()!=tekst:
        p.write_text(tekst)


def controleer(pad,soort,records,vast):
    d=lees(pad/(soort+'.json'))
    if not d:
        return None
    assert d['bron']==vast[soort] and d['selectie']==vingerafdruk(pad/'selectie.json')
    rijen=d['resultaten']
    assert len(records)==len(rijen)==d['totaal']==1000
    assert all((m['id'],m['afdeling'])==(a['id'],a['verwacht']) and a['gekozen'] in LABELS
               for m,a in zip(records,rijen,strict=True))
    assert sum(a['gekozen']==a['verwacht'] for a in rijen)==d['goed']==1000-d['fout']
    return d


def stand():
    vast=lees(W/'vast.json')
    assert all(vingerafdruk(p)==vast[k] for k,p in [('train',TRAIN),('validatie',VALIDATIE),('eindtest',EIND)])
    valid,eind=regels(VALIDATIE),regels(EIND)
    actief=lees(W/'actief.json')
    metingen={}
    for key,(naam,minuten) in REEKS.items():
        pad=W/key
        curve=regels(pad/'validatiecurve.jsonl')
        assert all(r['totaal']==1000 and 0<=r['goed']<=1000 and r['stap']==i*100 for i,r in enumerate(curve))
        beste=max(curve,key=lambda r:r['goed'],default=None)
        training=lees(pad/'training.json')
        if training:
            assert training['beste_stap']==beste['stap'] and training['trainingsmails']==20000
            assert training['uitgevoerde_stappen']==curve[-1]['stap']>=2500
        v=controleer(pad,'validatie',valid,vast)
        e=controleer(pad,'eindtest',eind,vast)
        if v:
            selectie=lees(pad/'selectie.json')
            assert selectie['methode']==key and selectie['instellingen']==vingerafdruk(W/'vast.json')
            assert selectie['stap']==(0 if key=='basis' else beste['stap'])
            if key==COMBI:
                assert selectie['basisgewichten']==lees(W/'volledig/selectie.json')['gewichten']
            assert key=='basis' or (training and v['goed']==beste['goed'])
        if e:
            assert v and lees(pad/'selectie.json')['validatie']==v['goed']
        status='In wachtrij'
        if e:
            status='Klaar'
        elif (W/f'{key}.fout').exists() and actief.get('methode')!=key:
            status='Onderbroken'
            if (key=='volledig' and actief.get('methode')=='qlora'
                    and (W/'herstel_reeks_duizend.py').exists()):
                status='Herstart na QLoRA'
        elif actief.get('methode')==key:
            status=actief['fase']
            if status=='Kenmerken berekenen':
                status=f"Kenmerken · {aantal(actief['mails'])} / 20.000"
            elif status=='Training' and curve:
                status='Stap '+aantal(curve[-1]['stap'])
        elif key==COMBI and not (W/'volledig/selectie.json').exists():
            status='Na hele model'
        score=v['goed'] if v else beste['goed'] if beste else None
        metingen[key]=dict(naam=naam,minuten=minuten,status=status,curve=curve,beste=beste,
                           score=score,training=training,eind=e)
    return actief,metingen


def grafiek(curve,beste):
    if len(curve)<2:
        return ''
    n=curve[-1]['stap']
    def punt(r):
        return 64+810*r['stap']/n,264-230*r['goed']/1000
    x,y=punt(beste)
    punten=' '.join(f'{a:.1f},{b:.1f}' for a,b in map(punt,curve))
    lijnen=[]
    for i in range(0,101,20):
        h=264-2.3*i
        lijnen.append(f'<path d="M64 {h}H874" stroke="#bfd3cc"/><text x="54" y="{h+5}" text-anchor="end">{i}%</text>')
    for stap in sorted({round(n*i/500)*100 for i in range(6)}):
        lijnen.append(f'<text x="{64+810*stap/n}" y="289" text-anchor="middle">{aantal(stap)}</text>')
    return f'''<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 330" style="width:100%;height:auto" role="img" aria-label="Percentage juiste keuzes bij de validatie per 100 stappen" fill="#132d31" font-size="17">
    {''.join(lijnen)}<polyline points="{punten}" stroke="#00675e" stroke-width="3" fill="none"/>
    <circle cx="{x}" cy="{y}" r="6" fill="#b64022"/><text x="469" y="321" text-anchor="middle">Trainingsstappen</text></svg>
    <figcaption>De stip markeert de eerste stap met de hoogste score op de 1.000 validatiemails.</figcaption></figure>'''


def techniek(k):
    from visualiseer_finetuning import LES, diagram, gewichtsuitsnede, route
    from exporteer_finetuning import BRONNEN
    from handleiding_reeks import KOP
    plek=route(k,zeven=True).replace('testplan-inlichtingen.html','../#modelkeuze')
    plek=plek.replace('op het voorspellen van de goede letter','op het voorspellen van het juiste antwoordwoord')
    m=KOP if k==COMBI else k
    if m==KOP:
        kop='Hoe krijgt elke afdeling een score?'
        alinea=[
            'Na blok 24 heeft elke positie in de invoer 896 waarden. Neem het gemiddelde per kolom over alle echte posities, inclusief de instructie. Plak de laatste rij daarachter. Die laatste positie heeft alle voorgaande tokens kunnen meenemen. Het resultaat is steeds een rij van 1.792 getallen.',
            'Van elk kenmerk trekken we het gemiddelde uit de trainingsset af. Dan delen we door de standaardafwijking, met 0,01 als ondergrens. Zo krijgt een kenmerk met grote waarden minder snel een onevenredig groot aandeel. Bij een nieuwe mail gebruiken we dezelfde gemiddelden en spreidingen.',
            'De classificatiematrix heeft zeven rijen van 1.792 gewichten. Per rij tellen we de gewogen waarden en één extra startwaarde bij elkaar op. De hoogste score bepaalt de afdeling. Tijdens de training vergelijkt de software die zeven scores met het juiste label. Alleen de 12.551 getallen van de nieuwe laag veranderen.',
        ]
        blokken=[('vast','Twee kenmerken','Gemiddelde en laatste rij, hier sterk ingekort.',(('0,50','0,20'),)),
                 ('trainbaar','Rij voor Planning','Twee voorbeeldgewichten en de startwaarde.',(('0,80','−0,30'),('+0,10','bias'))),
                 ('uitvoer','Score voor Planning','0,50 × 0,80 − 0,20 × 0,30 + 0,10',(('0,44',),))]
        tekst=diagram(blokken,'Vereenvoudigd voorbeeld met twee bijdragen. In de echte berekening tellen er 1.792 mee per afdeling.')
    elif k=='lora':
        kop='Waarom twee kleine matrices naast de grote?'
        alinea=[
            'Neem één matrix W in een transformerblok. Qwen rekent zoals altijd met W. Tegelijk krijgt een kleine matrix A precies dezelfde invoer. A vat die samen in acht tussenwaarden. Matrix B maakt daaruit een correctie met evenveel waarden als de uitvoer van W. We vermenigvuldigen die correctie hier met 20 en tellen haar op bij de uitvoer van W.',
            'Die acht heet de rang. Het is een instelling voor de capaciteit van de correctie en staat los van de zeven bestemmingen. Bij een matrix van 896 bij 896 vervangt dit 802.816 te trainen gewichten door twee keer 896 × 8, dus 14.336. Een hogere rang geeft meer ruimte om te leren en kost meer geheugen.',
            'In de laatste vier blokken staan 28 van zulke paren. Alle A’s en B’s samen vormen de adapter. MLX bewaart die apart. Voor gewone tekstgeneratie in Ollama kun je de correcties vooraf bij de oorspronkelijke matrices optellen.',
        ]
        tekst='''<figure class="formula-figure"><div class="matrix-afbeelding" tabindex="0"><img src="../assets/qwen-lora-gewichten.svg" width="1100" height="1000" alt="Dezelfde invoer gaat naar W en A. B zet acht tussenwaarden om in een correctie die bij de uitvoer van W wordt opgeteld."></div><figcaption>Rekenvoorbeeld uit een afzonderlijke LoRA-training. De uitsnede hieronder komt uit de versie van deze meting.</figcaption></figure>'''
    else:
        kop,alinea,blokken,beschrijving=LES[m]
        if k=='basis':
            alinea=(*alinea[:-1], 'Samen zijn dat 168 grote matrices. Na blok 24 berekent Qwen met de gedeelde invoertabel een score per mogelijk volgend token. De applicatie leest de zeven scores voor de afgesproken antwoorden en neemt de hoogste. Er zit geen extra beslisregel tussen.')
            blokken=(*blokken[:-1],('vast','Zeven mogelijke antwoorden','Elk antwoord inclusief de spatie ervoor past in één token.',(('planning','geld','…'),)))
            beschrijving='Het standaardmodel leest het onderwerp en de hele mail. Een antwoordwoord hoeft zelf niet in de tekst te staan.'
        tekst=diagram(blokken,beschrijving,parallel=k=='qlora')
    uitleg=''.join(f'<p>{escape(p)}</p>' for p in alinea)
    if k!='basis':
        bijschrift=('IA³ begon met alle factoren op 1. De geselecteerde versie is stap 0.' if k=='ia3' else
                     'Echte gewichten uit de versie die de hoogste validatiescore haalde, afgerond op vijf decimalen.')
        tekst+=gewichtsuitsnede(m,W/k/'beste.safetensors',bijschrift)
    if m in BRONNEN:
        label,url=BRONNEN[m]
        tekst+=f'<p><a href="{url}">{label}</a></p>'
    elif k=='basis':
        tekst+='<p><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json">Modelconfiguratie van Qwen</a></p>'
    return plek+f'<section class="chapter"><h2>{kop}</h2>{uitleg}{tekst}</section>'


INTRO = {
    'basis': 'Bij deze nulmeting krijgt Qwen alleen de instructie en de mail. Het resultaat laat zien hoeveel ruimte er is voor verbetering door extra training.',
    'classificatielaag': 'Qwen leest de mail één keer. In plaats van een volgend woord te voorspellen, leert een kleine extra laag rechtstreeks kiezen tussen de zeven afdelingen. Alle gewichten van Qwen zelf blijven vast.',
    'volledig-classificatielaag': 'Helpt het om eerst Qwen zelf te trainen en daarna pas de zeven afdelingsscores te leren? We laden de gewichten van stap 1.900 uit de volledige training. In de tweede fase staan die vast en leert alleen een nieuwe classificatielaag.',
    'lora': 'LoRA staat voor Low-Rank Adaptation. De oorspronkelijke matrices blijven vast. Naast elk van de zeven grote matrices in de laatste vier blokken leren twee kleine matrices samen een correctie.',
    'qlora': 'Dezelfde correcties als bij LoRA, met een verschil in de opslag van Qwen. De vaste matrices gebruiken hier vier bits per gewicht, plus gedeelde schaalgegevens. De adapter kan nog steeds kleine veranderingen leren.',
    'laatste-lagen': 'De eerste twintig blokken verwerken de mail zoals altijd. Alleen in blok 21 tot en met 24 mag de training de bestaande berekeningen bijstellen. De vorm van het model blijft gelijk.',
    'volledig': 'Alle 494.032.768 gewichten mogen veranderen. Ook de opzoektabel die aan het begin de tekst omzet in getallen. Om het geheugengebruik te beperken berekent MLX tijdens het terugrekenen sommige tussenresultaten opnieuw. Dat heet gradient checkpointing.',
    'ia3': 'Bij IA³ krijgt een reeks tussenwaarden een eigen volumeknop per getal. De training kan bijvoorbeeld de bijdrage van het ene kenmerk halveren en een ander versterken. Alle knoppen beginnen op 1.',
    'bitfit': 'BitFit laat de grote matrices ongemoeid. Alleen de vaste waarden die Qwen na een vermenigvuldiging optelt, mogen veranderen. Dat zijn hier 27.648 getallen, verspreid over alle 24 blokken.',
    'adapterlagen': 'Na elk van de laatste vier blokken komt een klein netwerk. Dat krijgt de uitkomst van het hele blok en leert welke correctie het volgende blok nodig heeft. Er zijn 229.376 extra gewichten.',
}


def detail(key,r):
    naam=r['naam']
    e=r['eind']
    assert e
    doe='../'+link(key)
    tekst=f'''<header class="tutorial-title"><p class="eyebrow">Qwen2.5 0,5B Instruct · {pct(e['goed'])} goed op de eindtest</p><h1>{naam}</h1>
    <p>De <a href="../#praktijk">fictieve reparatiedienst uit het artikel</a> heeft één mailbox voor zeven afdelingen. Een lokaal e-mailfilter bepaalt waar elke mail naartoe gaat. De score geeft aan welk percentage van de 1.000 testmails meteen bij de juiste afdeling terechtkomt.</p>
    <p>{INTRO[key]}</p><p><a href="{doe}">Zelf uitvoeren vanaf de commandline ↗</a></p></header>'''
    tekst+=techniek(key)
    rijen=[]
    for label,titel in LABELS.items():
        subset=[a for a in e['resultaten'] if a['verwacht']==label]
        goed=sum(a['gekozen']==label for a in subset)
        rijen.append([titel,str(len(subset)),str(goed),str(len(subset)-goed),getal(100*goed/len(subset),1)+'%'])
    fouten=Counter((a['verwacht'],a['gekozen']) for a in e['resultaten'] if a['verwacht']!=a['gekozen'])
    (van,naar),n=fouten.most_common(1)[0]
    verschil=e['goed']-279
    uitleg=f'Dat zijn {verschil} goede keuzes meer dan bij de nulmeting.'
    if key=='basis':
        uitleg='Het standaardmodel koos voor vier afdelingen geen enkele mail correct.'
    if key=='ia3':
        uitleg='Geen getrainde versie versloeg stap 0 op de validatieset. Daardoor gaat de ongewijzigde versie naar de eindtest en is de score gelijk aan de nulmeting.'
    if key==COMBI:
        uitleg='Dat zijn 69 goede keuzes meer dan met alleen het volledig getrainde model, maar 268 minder dan met dezelfde laag op de originele Qwen.'
    if key=='volledig':
        uitleg+=' De validatiescore lag 17,2 procentpunt hoger dan de eindscore. De meting laat zien dat de gekozen versie op de tweede set minder goed presteert. De oorzaak is hiermee nog niet vastgesteld.'
    tekst+=f'''<section class="chapter"><h2>{e['goed']} van de 1.000 goed</h2>
    <p>Op de eindtest gingen {e['goed']} mails naar de juiste afdeling en {e['fout']} naar de verkeerde. {uitleg}</p>
    {tabel('Eindtest per afdeling',['Verwachte afdeling','Mails','Goed','Fout','Correct'],rijen)}
    <p>De vaakst gemaakte fout betrof {n} mails voor {LABELS[van]}. Die belandden bij {LABELS[naar]}.</p></section>'''
    curve=r['curve']
    if curve:
        b,t=r['beste'],r['training']
        stap=curve[-1]['stap']
        tijd=duur(t['seconden'])
        if key==COMBI:
            tijd=trainingstijd(key,{'volledig':{'training':lees(W/'volledig/training.json')},key:r})
        tekst+=f'''<section class="chapter"><h2>Validatie tijdens de training</h2>
        <p>{'Deze grafiek toont alleen de tweede fase. ' if key==COMBI else ''}De beste versie scoorde {pct(b['goed'])} bij stap {aantal(b['stap'])}. De training liep door tot stap {aantal(stap)}. Dat komt overeen met {getal(stap/2500)} rondes van 20.000 mails. De trainingsduur was {tijd}.</p>
        <p>Elke 100 stappen tellen we de juiste keuzes op 1.000 aparte validatiemails. Bij een gelijke stand blijft de eerste versie bewaard. Na minimaal één ronde stopt de training zodra vijf controles op rij geen verbetering opleveren.</p>'''
        rijen=[[aantal(p['stap']),str(p['goed']),str(1000-p['goed']),pct(p['goed']),
                f"{p['goed']-curve[i-1]['goed']:+d}" if i else '—'] for i,p in enumerate(curve)]
        tekst+=grafiek(curve,b)+tabel('Validatie per 100 stappen',['Stap','Goed','Fout','Correct','Verschil in aantal goed'],rijen)+'</section>'
    else:
        tekst+='<p>Op de 1.000 validatiemails koos Qwen 285 keer de juiste afdeling. Er is geen trainingscurve, want de nulmeting heeft geen trainingsstappen.</p>'
    runtime='Een lokale MLX-server geeft je een route met en een route zonder de aanpassing.' if key in LOKAAL else 'Voor Ollama maak je een GGUF-bestand per model en verstuur je een mail via curl.'
    tekst+=f'''<section class="chapter"><h2>Probeer het zelf</h2><p>{runtime} De handleiding bevat de volledige code en de commando’s voor een Mac met Apple Silicon.</p>
    <p><a class="text-link" href="{doe}">Naar de commando’s voor deze proef ↗</a></p></section>'''
    return document(naam+' · 1.000 mails',tekst,'methoden/reeks-'+key+'.html')


def overzicht(actief,metingen):
    assert len(metingen)==10 and all(r['eind'] for r in metingen.values())
    rijen=[]
    for k,r in sorted(metingen.items(),key=lambda item:-item[1]['eind']['goed']):
        e,t,b=r['eind'],r['training'],r['beste']
        tijd=duur(t['seconden']+(metingen['volledig']['training']['seconden'] if k==COMBI else 0)) if t else '—'
        waarden=[tijd,aantal(b['stap']) if b else '—',aantal(t['uitgevoerde_stappen']) if t else '—',
                 pct(r['score']),str(e['goed']),str(e['fout']),pct(e['goed'])]
        cellen=''.join(f'<td>{escape(v)}</td>' for v in waarden)
        rijen.append(f'<tr id="proef-{k}"><th scope="row"><a href="reeks-{k}.html">{r["naam"]}</a></th>{cellen}</tr>')
    return f'''<header class="tutorial-title"><p class="eyebrow">Qwen2.5 0,5B Instruct · 10 metingen</p>
    <h1>Welke manier van finetunen werkt het best?</h1>
    <p>De classificatielaag gaf 823 van de 1.000 mails de juiste bestemming. Dat zijn er 544 meer dan bij de nulmeting. Ook de training duurde het kortst. Van de varianten die rechtstreeks in Ollama draaien, scoorden de laatste vier blokken het best.</p></header>
    <section class="chapter" id="vergelijking"><h2>De eindstand</h2>
    <p>Elke methode heeft een eigen pagina met uitleg, resultaten per afdeling en de commando’s om de proef zelf uit te voeren.</p>
    <div class="table-frame results metingen" role="region" aria-label="Tien eindmetingen" tabindex="0">
    <table><thead><tr>{''.join('<th scope="col">'+s+'</th>' for s in ['Methode','Trainingsduur','Beste stap','Stappen','Validatie','Goed','Fout','Eindtest'])}</tr></thead><tbody>
    {''.join(rijen)}</tbody></table></div>
    <p>De trainingsduur omvat het laden, voorbereiden, trainen en valideren van de geslaagde run. De eindtest en afgebroken pogingen tellen niet mee. De combinatie kostte 110 min 48 s voor het hele model en 15 min 55 s extra voor de classificatielaag. De stappen in die rij gaan over de tweede fase.</p>
    <h3>Hoe lees je de tabel?</h3>
    <p>Het filter kiest altijd één van zeven afdelingen. De eerste keuze telt. Goed en fout gaan over dezelfde 1.000 eindtestmails. De kolom Validatie toont de beste score op 1.000 andere mails. Zo won bij IA³ stap 0. De training leverde geen versie op die het oorspronkelijke model op de validatieset versloeg.</p>
    <p>Een trainingsstap verwerkt acht mails. Vanaf stap 0 volgt om de 100 stappen een controle. De eerste versie met de hoogste score blijft bewaard. Na minstens 2.500 stappen stopt de training zodra vijf controles achter elkaar geen verbetering hebben opgeleverd. Pas na het opnieuw laden en controleren van de gekozen versie volgt de eindtest.</p>
    <h3>Wat zeggen de verschillen?</h3>
    <p>Dit is één meting per aanpak op synthetische Nederlandstalige mails. Sommige categorieën bevatten 176 mails, andere 60. De eindscore weegt elke mail even zwaar. De uitkomst geldt voor deze taak, deze verdeling en deze instellingen. Toets een kandidaat voor ingebruikname op nieuwe, echte klantmails.</p>
    <p><a href="../qwen/data/zeven/train.jsonl">20.000 trainingsmails</a> · <a href="../qwen/data/duizend/validatie.jsonl">1.000 validatiemails</a> · <a href="../qwen/data/duizend/eindtest.jsonl">1.000 eindtestmails</a></p></section>'''


def trainingstijd(key,metingen):
    if key=='basis':
        return 'Geen training'
    seconden=metingen[key]['training']['seconden']
    if key==COMBI:
        volledig=metingen['volledig']['training']['seconden']
        return f"{duur(volledig+seconden)} totaal, waarvan {duur(seconden)} voor de classificatielaag"
    return duur(seconden)


def ranglijst(metingen):
    # Alleen afgeronde eindtests. Elke balk gebruikt dezelfde schaal van 0 tot 1.000.
    klaar=[(k,d) for k,d in metingen.items() if d['eind']]
    klaar.sort(key=lambda t:-t[1]['eind']['goed'])
    if len(klaar)<2:
        return ''
    titel='Eindresultaten' if len(klaar)==len(REEKS) else 'Tussenstand van de eindtests'
    delen=[f'<h3>{titel}</h3><p>Elke balk toont hoeveel van de 1.000 eindtestmails meteen bij de juiste afdeling terechtkwamen. De trainingsduur is de gemeten tijd inclusief de validaties tijdens de training. De aparte eindtest telt niet mee.</p>']
    for k,d in klaar:
        n=d['eind']['goed']
        kleur='#b64022' if k=='basis' else '#00675e'
        delen.append(f"""<div style="margin:1rem 0">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:.2em 1em">
            <a href="methoden/reeks-{k}.html">{d['naam']}</a>
            <span style="display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:.15em 1.3em;font-variant-numeric:tabular-nums">
              <small>{trainingstijd(k,metingen)}</small>
              <strong style="white-space:nowrap">{n} · {pct(n)}</strong>
            </span>
          </div>
          <div aria-hidden="true" style="height:10px;background:#dfe8e1;border-radius:4px;margin-top:.35rem"><div style="height:100%;border-radius:4px;background:{kleur};width:{n/10:.1f}%"></div></div></div>""")
    delen.append('<p>Dit zijn resultaten op synthetische mails. Dezelfde eindtest is ook in verkennende proeven gebruikt. Een klein verschil tussen twee methoden kan op een andere set mails anders uitvallen.</p>')
    return '\n'.join(delen)


def blog(metingen):
    artikel=DOCS.parent/'index.html'
    html=artikel.read_text()
    kop='      <section id="vergelijking" class="chapter">'
    assert html.count(kop)==1
    links,deel=html.split(kop)
    midden,rechts=deel.split('</section>',1)
    if BEGIN not in midden:
        marker='        <p><a href="methoden/">Bekijk de voortgang en de resultaten per methode'
        assert midden.count(marker)==1
        midden=midden.replace(marker,BEGIN+EINDE+'\n'+marker)
    assert midden.count(BEGIN)==midden.count(EINDE)==1
    midden=midden.split(BEGIN)[0]+BEGIN+ranglijst(metingen)+EINDE+midden.split(EINDE)[1]
    if all(r['eind'] for r in metingen.values()):
        midden=midden.replace('Bekijk de voortgang en de resultaten per methode','Bekijk alle metingen per methode')
    schrijf(artikel,links+kop+midden+'</section>'+rechts)


def publiceer():
    actief,metingen=stand()
    assert all(r["eind"] for r in metingen.values()), "Wacht tot de tien metingen compleet zijn."
    for key,r in metingen.items():
        schrijf(DOCS/f'reeks-{key}.html',detail(key,r))
        schrijf(DOCS.parent/link(key),doe_het_zelf(key,r))
    schrijf(DOCS/'index.html',document('Meetresultaten',overzicht(actief,metingen),'methoden/index.html'))
    blog(metingen)
    print(actief)
    print({k:r['eind']['goed'] for k,r in metingen.items() if r['eind']})


if __name__=='__main__':
    publiceer()
