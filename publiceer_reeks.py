"""Publiceer alleen gecontroleerde resultaten van de seriële vergelijking."""
from datetime import datetime
from zoneinfo import ZoneInfo
from html import escape
from xml.etree import ElementTree

from collections import Counter
from handleiding_reeks import INSTALLATIE, KOP, voorbeeld, document, link, doe_het_zelf, installatiepagina, looptijden
from reeks_duizend import W, ROOT, REEKS, TRAIN, VALIDATIE, EIND, vingerafdruk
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


def routeschema(k):
    from visualiseer_finetuning import PLAATS

    pad = f'../assets/qwen-route-{k}.svg'
    svg = ElementTree.parse(DOCS / pad).getroot()
    alt = escape(svg.findtext('{*}desc'))
    _, _, titel, uitleg = PLAATS[k]
    uitleg = escape(uitleg)
    if k == 'basis':
        uitleg = 'De instructie koppelt ieder trefwoord aan een taak. De gewichten van Qwen blijven vast.'
    elif k == 'classificatielaag':
        uitleg = ('De gewone taaluitgang blijft intact. Voor deze taak slaan we die over. '
                  'De nieuwe laag berekent direct een score per afdeling.')
    elif k in ('lora', 'qlora'):
        titel = 'Kun je ook alle 24 blokken gebruiken?'
        uitleg = ('Ja. De <code>4</code> in <code>linear_to_lora_layers(q, 4, …)</code> geeft aan hoeveel '
                  'blokken een adapter krijgen, vanaf het einde geteld. In deze proef zijn dat de blokken '
                  '21 tot en met 24. Met zeven grote matrices per blok trainen we 28 paren kleine matrices. '
                  'Bij alle 24 blokken zouden dat 168 paren zijn.')
    return f'''<figure class="formula-figure">
      <div class="matrix-afbeelding" role="region" aria-label="De route van de voorbeeldmail door Qwen" tabindex="0">
        <img src="{pad}" width="{svg.attrib['width']}" height="{svg.attrib['height']}" alt="{alt}">
      </div>
      <figcaption><span class="matrix-schuifhint">Schuif het schema opzij om de hele route te zien. </span>
        <a href="../#modelkeuze">Prompt en afdelingstabel</a> · <a href="../#qwen">Hoe werkt een blok?</a>
      </figcaption>
    </figure>
    <p><strong>{escape(titel)}</strong><br>{uitleg}</p>'''


def techniek(k):
    from visualiseer_finetuning import LES, diagram, gewichtsuitsnede
    from exporteer_finetuning import BRONNEN
    plek=routeschema(k)
    if k==KOP:
        kop='Hoe kiest de classificatielaag een afdeling?'
        alinea=[]
        blokken=[('vast','Twee kenmerken','Twee van de 1.792 waarden, hier verzonnen.',(('0,50','0,20'),)),
                 ('trainbaar','Rij voor Facturatie','Twee voorbeeldgewichten en de startwaarde.',(('0,80','−0,30'),('+0,10','bias'))),
                 ('uitvoer','Score voor Facturatie','0,50 × 0,80 − 0,20 × 0,30 + 0,10',(('0,44',),))]
        voorbeeld=diagram(blokken,'Vereenvoudigd rekenvoorbeeld. In de echte berekening tellen er 1.792 waarden mee per afdeling.')
        tekst=f'''
        <p>Neem de mail uit het <a href="../#praktijk">voorbeeld van de reparatiedienst</a>. De klant schrijft ‘Waarom is de afgesproken korting niet op de rekening voor de magnetron verwerkt? Het modelnummer is van de sticker afgesleten.’ Hoe komt het filter bij Facturatie uit?</p>
        <p>De classificatielaag gebruikt het tussenresultaat dat Qwen na het laatste transformerblok heeft berekend, vlak voordat het een volgend token zou voorspellen.</p>
        <p>Stel je dat tussenresultaat voor als een tabel. Elke rij hoort bij één stukje tekst, een <em>token</em>. Bestaan de instructie en de mail samen bijvoorbeeld uit 250 tokens, dan heeft de tabel 250 rijen. Het aantal kolommen ligt vast. De makers van deze versie van Qwen hebben gekozen voor <strong>896 kolommen</strong>. De getallen in een rij beschrijven samen het stukje tekst in de context van wat eraan voorafging.</p>
        <p>De classificatielaag verwacht voor elke mail evenveel getallen. Daarom berekent het filter voor elke kolom het gemiddelde. Dat levert 896 getallen op. Daarnaast neemt het filter de laatste rij mee, omdat Qwen daar de hele voorafgaande tekst heeft kunnen meewegen. Samen zijn dat <strong>896 + 896 = 1.792 getallen per mail</strong>, hoe kort of lang de mail ook is.</p>
        <figure class="kop-voorbeeld">
          <div class="route-label">Eindtestmail 247 · de ontbrekende korting</div>
          <div class="kop-schema">
            <div class="leeslaag"><small>Qwen · vast</small><strong>Na blok 24</strong><span>Gemiddelde per kolom <b>896</b></span><span>Laatste rij <b>896</b></span><em>1.792 waarden per mail</em></div>
            <div class="kop-matrix"><small>Trainbaar</small><strong>Classificatielaag</strong><div class="matrix-strook" aria-hidden="true"></div><em>7 rijen × 1.792 gewichten<br>+ 7 startwaarden</em></div>
            <div class="kop-uit"><small>Score per afdeling</small><span>Inlichtingen <b>3,36</b></span><span>Nieuwe reparaties <b>−8,49</b></span><span>Planning <b>−4,56</b></span><span>Nazorg <b>−1,72</b></span><span>Onderdelen <b>−1,04</b></span><span class="winnaar">Facturatie <b>15,47</b></span><span>Klantenservice <b>4,51</b></span></div>
          </div>
          <figcaption>Werkelijke scores van de getrainde laag voor deze mail, afgerond op twee decimalen. Het zijn geen percentages. Facturatie heeft de hoogste score.</figcaption>
        </figure>
        <h3>Wat leert die laag?</h3>
        <p>De classificatielaag heeft een eigen tabel met zeven rijen, één per afdeling. In de rij van Facturatie staat voor elk van de 1.792 invoerwaarden hoe zwaar die waarde meetelt. De laag vermenigvuldigt iedere invoerwaarde met het bijbehorende gewicht, telt de producten op en voegt één startwaarde toe. Diezelfde berekening levert voor elke andere afdeling ook een score op.</p>
        <p>Om de invoerwaarden op een vergelijkbare schaal te brengen, trekken we per kolom het gemiddelde van de trainingsmails af. Daarna delen we door de standaardafwijking van die kolom, met 0,01 als ondergrens. Bij een nieuwe mail gebruiken we dezelfde gemiddelden en spreidingen.</p>
        {voorbeeld}
        <p>Bij de training is de juiste afdeling bekend. Krijgt een mail over een dubbele betaling vooral punten voor Nazorg, dan is de fout groot. De optimizer past de gewichten en startwaarden van de zeven rijen aan. Zo leert elke rij welke combinaties van kenmerken vaak bij die afdeling horen.</p>
        <p>In totaal leert de laag <strong>7 × 1.792 + 7 = 12.551 getallen</strong>. Alle 494 miljoen gewichten van Qwen blijven gelijk. Hieronder zie je een paar gewichten uit de getrainde laag.</p>'''
    elif k=='lora':
        kop='Waarom twee kleine matrices naast de grote?'
        alinea=[
            'Neem één matrix W in een transformerblok. Qwen rekent zoals altijd met W. Tegelijk krijgt een kleine matrix A precies dezelfde invoer. A vat die samen in acht tussenwaarden. Matrix B maakt daaruit een correctie met evenveel waarden als de uitvoer van W. We vermenigvuldigen die correctie hier met 20 en tellen haar op bij de uitvoer van W.',
            'Die acht heet de rang. Het is een instelling voor de capaciteit van de correctie en staat los van de zeven bestemmingen. Bij een matrix van 896 bij 896 vervangt dit 802.816 te trainen gewichten door twee keer 896 × 8, dus 14.336. Een hogere rang geeft meer ruimte om te leren en kost meer geheugen.',
            'In de laatste vier blokken staan 28 van zulke paren. Alle A’s en B’s samen vormen de adapter. MLX bewaart die apart. Bij een nieuwe mail laadt het script de oorspronkelijke Qwen en de opgeslagen adapter.',
        ]
        tekst='''<figure class="formula-figure"><div class="matrix-afbeelding" tabindex="0"><img src="../assets/qwen-lora-gewichten.svg" width="1100" height="1000" alt="Dezelfde invoer gaat naar W en A. B zet acht tussenwaarden om in een correctie die bij de uitvoer van W wordt opgeteld."></div><figcaption>Rekenvoorbeeld uit een afzonderlijke LoRA-training. De uitsnede hieronder komt uit de versie van deze meting.</figcaption></figure>'''
    else:
        kop,alinea,blokken,beschrijving=LES[k]
        if k=='basis':
            alinea=(*alinea[:-1], 'Samen zijn dat 168 grote matrices. Na blok 24 berekent Qwen met de gedeelde invoertabel een score per mogelijk volgend token. De applicatie leest de zeven scores voor de afgesproken antwoorden en neemt de hoogste. Er zit geen extra beslisregel tussen.')
            blokken=(*blokken[:-1],('vast','Zeven mogelijke antwoorden','Elk antwoord inclusief de spatie ervoor past in één token.',(('planning','geld','…'),)))
            beschrijving='Het standaardmodel leest het onderwerp en de hele mail. Een antwoordwoord hoeft zelf niet in de tekst te staan.'
        tekst=diagram(blokken,beschrijving,parallel=k=='qlora')
    uitleg=''.join(f'<p>{escape(p)}</p>' for p in alinea)
    if k!='basis':
        bijschrift='Echte gewichten uit de versie die de hoogste validatiescore haalde, afgerond op vijf decimalen.'
        tekst+=gewichtsuitsnede(k,W/k/'beste.safetensors',bijschrift)
    if k==KOP:
        tekst+='''
        <h3>Wat heb je daarvoor nodig?</h3>
        <p>In deze proef laadt <strong>MLX LM</strong> het model op een Mac met Apple Silicon. <strong>MLX</strong> berekent de kenmerken van elke trainingsmail één keer en traint daarna de kleine laag. Het bestand <code>beste.safetensors</code> bevat de tabel en de zeven startwaarden. In <code>normalisatie.safetensors</code> staat hoe de invoerwaarden op een vergelijkbare schaal zijn gebracht. Bij een nieuwe mail gebruik je dezelfde schaal.</p>
        <p>In de <a href="../zelf-aan-de-slag.html">handleiding voor de classificatielaag</a> kun je beginnen met 400 mails en 50 trainingsstappen. Daarna laat je één mail met en zonder de getrainde laag beoordelen, rechtstreeks in Terminal.</p>'''
    if k in BRONNEN:
        label,url=BRONNEN[k]
        tekst+=f'<p><a href="{url}">{label}</a></p>'
    elif k=='basis':
        tekst+='<p><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json">Modelconfiguratie van Qwen</a></p>'
    anker=' id="werking"' if k==KOP else ''
    return plek+f'<section class="chapter"{anker}><h2>{kop}</h2>{uitleg}{tekst}</section>'


PAGINATITELS = {
    'volledig': 'Het finetunen van het hele model',
    'laatste-lagen': 'Het finetunen van de laatste vier blokken',
    'lora': 'Het finetunen van Qwen met LoRA',
    'qlora': 'Het finetunen van Qwen met QLoRA',
    'bitfit': 'Het finetunen van Qwen met BitFit',
    'adapterlagen': 'Het finetunen met extra adapterlagen',
    'classificatielaag': 'Het trainen van een classificatielaag',
}


INTRO = {
    'basis': 'Bij deze nulmeting krijgt Qwen alleen de instructie en de mail. Het resultaat laat zien hoeveel ruimte er is voor verbetering door extra training.',
    'classificatielaag': 'Qwen leest de mail één keer. In plaats van een volgend woord te voorspellen, leert een kleine extra laag rechtstreeks kiezen tussen de zeven afdelingen. Alle gewichten van Qwen zelf blijven vast.',
    'lora': 'LoRA staat voor Low-Rank Adaptation. De oorspronkelijke matrices blijven vast. Naast elk van de zeven grote matrices in de laatste vier blokken leren twee kleine matrices samen een correctie.',
    'qlora': 'Dezelfde correcties als bij LoRA, met een verschil in de opslag van Qwen. De vaste matrices gebruiken hier vier bits per gewicht, plus gedeelde schaalgegevens. De adapter kan nog steeds kleine veranderingen leren.',
    'laatste-lagen': 'De eerste twintig blokken verwerken de mail zoals altijd. Alleen in blok 21 tot en met 24 mag de training de bestaande berekeningen bijstellen. De vorm van het model blijft gelijk.',
    'volledig': 'Alle 494.032.768 gewichten mogen veranderen. Ook de opzoektabel die aan het begin de tekst omzet in getallen. Om het geheugengebruik te beperken berekent MLX tijdens het terugrekenen sommige tussenresultaten opnieuw. Dat heet gradient checkpointing.',
    'bitfit': 'BitFit laat de grote matrices ongemoeid. Alleen de vaste waarden die Qwen na een vermenigvuldiging optelt, mogen veranderen. Dat zijn hier 27.648 getallen, verspreid over alle 24 blokken.',
    'adapterlagen': 'Na elk van de laatste vier blokken komt een klein netwerk. Dat krijgt de uitkomst van het hele blok en leert welke correctie het volgende blok nodig heeft. Er zijn 229.376 extra gewichten.',
}


def detail(key,r):
    paginatitel=PAGINATITELS.get(key,r['naam'])
    e=r['eind']
    assert e
    doe='../'+link(key)
    tekst=f'''<header class="tutorial-title"><p class="eyebrow">Qwen2.5 0,5B Instruct · {pct(e['goed'])} goed op de eindtest</p><h1>{escape(paginatitel)}</h1>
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
        tekst+=f'''<section class="chapter"><h2>Validatie tijdens de training</h2>
        <p>De beste versie scoorde {pct(b['goed'])} bij stap {aantal(b['stap'])}. De training liep door tot stap {aantal(stap)}. Dat komt overeen met {getal(stap/2500)} rondes van 20.000 mails. De trainingsduur was {tijd}.</p>
        <p>Elke 100 stappen tellen we de juiste keuzes op 1.000 aparte validatiemails. Bij een gelijke stand blijft de eerste versie bewaard. Na minimaal één ronde stopt de training zodra vijf controles op rij geen verbetering opleveren.</p>'''
        rijen=[[aantal(p['stap']),str(p['goed']),str(1000-p['goed']),pct(p['goed']),
                f"{p['goed']-curve[i-1]['goed']:+d}" if i else '—'] for i,p in enumerate(curve)]
        tekst+=grafiek(curve,b)+tabel('Validatie per 100 stappen',['Stap','Goed','Fout','Correct','Verschil in aantal goed'],rijen)+'</section>'
    else:
        tekst+='<p>Op de 1.000 validatiemails koos Qwen 285 keer de juiste afdeling. Er is geen trainingscurve, want de nulmeting heeft geen trainingsstappen.</p>'
    if key != 'basis':
        tekst += '<section class="chapter">' + voorbeeld(key) + '</section>'
    runtime = ('Probeer een eigen mail in het menu en kijk welke afdeling Qwen kiest.' if key == 'basis' else
               'Met het menu kun je deze mail ook zelf vóór en na het trainen laten beoordelen.')
    tekst+=f'''<section class="chapter"><h2>Probeer het zelf</h2><p>{runtime} Na de <a href="installatie.html">eenmalige installatie</a> voer je alle stappen lokaal uit in Terminal.</p>
    <p><a class="text-link" href="{doe}">Naar de commando’s voor deze proef ↗</a></p></section>'''
    return document(paginatitel+' · 1.000 mails',tekst,'methoden/reeks-'+key+'.html')


# Leertempo en opslag van de trainbare gewichten in de gepubliceerde runs.
INSTELLINGEN = {
    'classificatielaag': ('0,001', 'float32'),
    'laatste-lagen': ('0,00002', 'bfloat16'),
    'lora': ('0,0001', 'float32'),
    'qlora': ('0,0001', 'float32'),
    'adapterlagen': ('0,0003', 'bfloat16'),
    'bitfit': ('0,0005', 'bfloat16'),
    'volledig': ('0,00002', 'bfloat16'),
}


def overzicht(actief,metingen):
    assert metingen.keys()==REEKS.keys() and all(r['eind'] for r in metingen.values())
    assert INSTELLINGEN.keys()==metingen.keys()-{'basis'}
    rijen=[]
    instellingen=[]
    for k,r in sorted(metingen.items(),key=lambda item:-item[1]['eind']['goed']):
        e,t,b=r['eind'],r['training'],r['beste']
        if k!='basis':
            instellingen.append([r['naam'], *INSTELLINGEN[k]])
        tijd=duur(t['seconden']) if t else '—'
        waarden=[tijd,aantal(b['stap']) if b else '—',aantal(t['uitgevoerde_stappen']) if t else '—',
                 pct(r['score']),str(e['goed']),str(e['fout']),pct(e['goed'])]
        cellen=''.join(f'<td>{escape(v)}</td>' for v in waarden)
        rijen.append(f'<tr id="proef-{k}"><th scope="row"><a href="reeks-{k}.html">{r["naam"]}</a></th>{cellen}</tr>')
    return f'''<header class="tutorial-title"><p class="eyebrow">Qwen2.5 0,5B Instruct · {len(metingen)} metingen</p>
    <h1>Hoe goed verdeelde Qwen de mails?</h1>
    <p>Met een aparte classificatielaag kwamen 823 van de 1.000 mails bij de juiste afdeling terecht. Dat zijn er 544 meer dan bij de nulmeting. Alleen de extra laag is getraind. De gewichten van Qwen bleven gelijk.</p></header>
    <section class="chapter" id="vergelijking"><h2>De eindstand</h2>
    <p>Elke methode heeft een eigen pagina met uitleg, resultaten per afdeling en de commando’s om de proef zelf uit te voeren.</p>
    <div class="table-frame results metingen" role="region" aria-label="{len(metingen)} eindmetingen" tabindex="0">
    <table><thead><tr>{''.join('<th scope="col">'+s+'</th>' for s in ['Methode','Trainingsduur','Beste stap','Stappen','Validatie','Goed','Fout','Eindtest'])}</tr></thead><tbody>
    {''.join(rijen)}</tbody></table></div>
    <p>De trainingsduur omvat het laden, voorbereiden, trainen en valideren van de geslaagde run. De eindtest en afgebroken pogingen tellen niet mee.</p>
    <h3>Hoe lees je de tabel?</h3>
    <p>Het filter kiest altijd één van zeven afdelingen. De eerste keuze telt. Goed en fout gaan over dezelfde 1.000 eindtestmails. De kolom Validatie toont de beste score op 1.000 andere mails.</p>
    <p>Een trainingsstap verwerkt acht mails. Vanaf stap 0 volgt om de 100 stappen een controle. De eerste versie met de hoogste score blijft bewaard. Na minstens 2.500 stappen stopt de training zodra vijf controles achter elkaar geen verbetering hebben opgeleverd. De validatiescore bepaalt welke versie naar de eindtest gaat. De eindtestmails tellen bij die keuze niet mee. Dezelfde eindtest is ook gebruikt in eerdere verkennende proeven.</p>
    <h3 id="instellingen">Welke instellingen verschilden per methode?</h3>
    <p>Het leertempo bepaalt mede hoe groot de aanpassing per trainingsstap is. De precisie bepaalt hoe nauwkeurig een gewicht kan worden opgeslagen. Bij <code>float32</code> gebruikt elk getal 32 bits, bij <code>bfloat16</code> zijn dat er 16. Daardoor kunnen kleine aanpassingen bij het afronden verloren gaan.</p>
    {tabel('Instellingen per methode', ['Methode', 'Leertempo', 'Precisie van de trainbare gewichten'], instellingen)}
    <p>Bij QLoRA staan de vaste matrices van Qwen in 4 bits per gewicht. De tabel toont de precisie van de kleine matrices die tijdens de training veranderen.</p>
    <h3>Wat zeggen de verschillen?</h3>
    <p>We hebben het leertempo en de precisie niet per methode geoptimaliseerd. Daardoor kun je uit de eindstand niet afleiden welke methode in het algemeen het beste werkt.</p>
    <p>Dit is één meting per aanpak op synthetische Nederlandstalige mails. Sommige categorieën bevatten 176 mails, andere 60. De eindscore weegt elke mail even zwaar. De uitkomst geldt voor deze taak, deze verdeling en deze instellingen. Toets een kandidaat voor ingebruikname op nieuwe, echte klantmails.</p>
    <p><a href="../qwen/data/zeven/train.jsonl">20.000 trainingsmails</a> · <a href="../qwen/data/duizend/validatie.jsonl">1.000 validatiemails</a> · <a href="../qwen/data/duizend/eindtest.jsonl">1.000 eindtestmails</a></p></section>'''


def trainingstijd(key,metingen):
    if key=='basis':
        return 'Geen training'
    seconden=metingen[key]['training']['seconden']
    return duur(seconden)


def ranglijst(metingen):
    # Alleen afgeronde eindtests. Elke balk gebruikt dezelfde schaal van 0 tot 1.000.
    klaar=[(k,d) for k,d in metingen.items() if d['eind']]
    klaar.sort(key=lambda t:-t[1]['eind']['goed'])
    if len(klaar)<2:
        return ''
    titel='Eindresultaten' if len(klaar)==len(REEKS) else 'Tussenstand van de eindtests'
    delen=[f'<h3 id="vergelijking">{titel}</h3><p>Elke balk toont hoeveel van de 1.000 eindtestmails meteen bij de juiste afdeling terechtkwamen. De trainingsduur is de gemeten tijd inclusief de validaties tijdens de training.</p>']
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
    return '\n'.join(delen)


def blog(metingen):
    artikel=DOCS.parent/'index.html'
    html=artikel.read_text()
    assert html.count(BEGIN)==html.count(EINDE)==1
    links, rest=html.split(BEGIN)
    _, rechts=rest.split(EINDE)
    schrijf(artikel,links+BEGIN+ranglijst(metingen)+EINDE+rechts)


def publiceer():
    actief,metingen=stand()
    assert all(r["eind"] for r in metingen.values()), "Wacht tot alle metingen compleet zijn."
    tijden = looptijden(metingen)
    schrijf(ROOT/'docs'/INSTALLATIE, installatiepagina(tijden))
    for key,r in metingen.items():
        schrijf(DOCS/f'reeks-{key}.html',detail(key,r))
        schrijf(DOCS.parent/link(key),doe_het_zelf(key,r,tijden))
    schrijf(DOCS/'index.html',document('Meetresultaten',overzicht(actief,metingen),'methoden/index.html'))
    blog(metingen)
    print(actief)
    print({k:r['eind']['goed'] for k,r in metingen.items() if r['eind']})


if __name__=='__main__':
    publiceer()
