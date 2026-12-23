"""Publiceer alleen gecontroleerde resultaten van de seriële vergelijking."""
from datetime import datetime
from zoneinfo import ZoneInfo
from html import escape

from exporteer_finetuning import pagina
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


def detail(key,r):
    naam=r['naam']
    uitleg='1000-volledig-classificatielaag' if key==COMBI else key
    links=f'<p><a href="./">Alle metingen</a> · <a href="{uitleg}.html">Technische uitleg uit de eerdere reeks</a> · <a href="../#modelkeuze">Instructie voor Qwen</a></p>'
    tekst=f'''<header class="tutorial-title"><p class="eyebrow">Qwen2.5 0,5B Instruct · {r['status']}</p><h1>{naam}</h1>{links}</header>'''
    if key==COMBI:
        tekst+='<p>We laden de beste versie van het volledig gefinetunede model en trainen daarop alleen de classificatielaag. De vermelde tijd en stappen zijn die van de extra training.</p>'
    if key=='basis':
        tekst+='<p>Bij de nulmeting blijven alle gewichten gelijk. Qwen kiest bij elke mail één van de zeven afdelingen.</p>'
    elif r['status'].startswith('Kenmerken'):
        tekst+='<p>Qwen leest eerst de trainingsmails. Van elke mail bewaren we twee rijen getallen uit het laatste blok. Daarmee leert de classificatielaag om tussen zeven afdelingen te kiezen. De grafiek begint zodra die getallen klaarstaan.</p>'
    elif not r['curve']:
        tekst+=f"<p>Geschatte trainingstijd {r['minuten']} minuten. Na de eerste controle verschijnt de validatiescore hier.</p>"
    e=r['eind']
    if e:
        rijen=[]
        for label,titel in LABELS.items():
            subset=[a for a in e['resultaten'] if a['verwacht']==label]
            goed=sum(a['gekozen']==label for a in subset)
            rijen.append([titel,str(len(subset)),str(goed),str(len(subset)-goed),getal(100*goed/len(subset),1)+'%'])
        tekst+=f'''<section class="chapter"><h2>{e['goed']} van de 1.000 goed ({pct(e['goed'])})</h2>
        <p>Op de aparte eindtest koos Qwen bij {e['fout']} mails de verkeerde afdeling. Bij de validatie waren {r['score']} van de 1.000 keuzes goed.</p>
        {tabel('Eindtest per afdeling',['Verwachte afdeling','Mails','Goed','Fout','Correct'],rijen)}</section>'''
    curve=r['curve']
    if curve:
        b=r['beste']
        stap=curve[-1]['stap']
        tekst+=f'''<section class="chapter"><h2>Validatie tijdens de training</h2>
        <p>Beste versie bij stap {aantal(b['stap'])} met {b['goed']} van de 1.000 mails goed ({pct(b['goed'])}). Uitgevoerd tot stap {aantal(stap)}. Dat komt overeen met {getal(stap/2500)} trainingsrondes van 20.000 mails.</p>'''
        if r['training']:
            tekst+=f"<p>De training duurde {duur(r['training']['seconden'])}. We hebben de versie van stap {aantal(b['stap'])} bewaard.</p>"
        rijen=[[aantal(p['stap']),str(p['goed']),str(1000-p['goed']),pct(p['goed']),
                f"{p['goed']-curve[i-1]['goed']:+d}" if i else '—'] for i,p in enumerate(curve)]
        tekst+=grafiek(curve,b)+tabel('Validatie per 100 stappen',['Stap','Goed','Fout','Correct','Verschil in aantal goed'],rijen)+'</section>'
    return pagina(naam+' · 1.000 mails',tekst,'reeks-'+key+'.html')


def overzicht(actief,metingen):
    klaar=sum(bool(r['eind']) for r in metingen.values())
    nu=actief.get('methode')
    status='Alle proeven afgerond' if klaar==len(REEKS) else 'Wachtrij'
    if nu and not metingen[nu]['eind']:
        status=metingen[nu]['naam']+' · '+metingen[nu]['status']
    elif actief.get('fase')=='Controle nodig':
        status='Controle nodig'
    laatste=max([actief['tijd']]+[r['eind']['tijd'] for r in metingen.values() if r['eind']])
    delen=[f'''<section id="vergelijking" class="chapter">
    <header class="tutorial-title"><p class="eyebrow">Meetresultaten · {moment(laatste)} · Nederlandse tijd</p>
    <h1>Welke manier van finetunen werkt het best?</h1>
    <p>Ik vergelijk tien manieren van finetunen, één combinatie en Qwen zonder finetuning. Elke proef gebruikt dezelfde instructie. Per mail telt de eerste keuze uit zeven afdelingen.</p>
    <div style="background:#e4ede8;padding:1em 1.2em;border-radius:8px"><strong>{klaar} van {len(REEKS)} klaar</strong> · {status}
    <div style="height:7px;background:#c6d9d2;margin-top:.7em;border-radius:6px"><div style="height:100%;background:#00675e;width:{100*klaar/len(REEKS):.2f}%;border-radius:6px"></div></div></div></header>
    <div class="table-frame results" role="region" aria-label="Wachtrij met 12 proeven" tabindex="0">
    <table style="font-size:.84rem"><thead><tr><th scope="col">Methode</th><th scope="col">Voortgang</th><th scope="col">Geschat</th><th scope="col">Trainingsduur</th><th scope="col">Beste stap</th><th scope="col">Validatie</th><th scope="col">Goed</th><th scope="col">Fout</th><th scope="col">Eindtest</th></tr></thead><tbody>''']
    for k,r in metingen.items():
        e,t,b=r['eind'],r['training'],r['beste']
        voortgang=r['status']
        if t and e:
            voortgang='Klaar · '+aantal(t['uitgevoerde_stappen'])+' stappen'
        waarden=[voortgang,str(r['minuten'])+' min' if r['minuten'] else '—',duur(t['seconden']) if t else '—',
                 aantal(b['stap']) if b else '—',pct(r['score']) if r['score'] is not None else '—',
                 str(e['goed']) if e else '—',str(e['fout']) if e else '—',pct(e['goed']) if e else '—']
        bg=' style="background:#edf3ed"' if k==nu and not e else ''
        cellen=''.join(f'<td>{escape(v)}</td>' for v in waarden)
        delen.append(f'<tr id="proef-{k}"{bg}><th scope="row"><a href="reeks-{k}.html">{r["naam"]}</a></th>{cellen}</tr>')
    delen.append('''</tbody></table></div>
    <p>Goed en fout gaan over de <strong>1.000 eindtestmails</strong>. De validatiekolom toont de beste score tot nu toe op 1.000 andere mails. Klik op een methode voor de trainingsgrafiek en de uitslag per afdeling.</p>
    <h3>Hoe kies ik de beste versie?</h3>
    <p>Per stap verwerkt de training acht mails. Ik meet vanaf stap 0 elke 100 stappen op de volledige validatieset. Na ten minste één ronde van 2.500 stappen stop ik zodra vijf controles achter elkaar geen verbetering hebben opgeleverd. Ik bewaar de eerste versie met de hoogste score en controleer die na het laden nogmaals. Pas daarna volgt de eindtest.</p>
    <p>De kolom <strong>Trainingsduur</strong> toont de gemeten tijd van de volledige training, inclusief het laden van het model, het voorbereiden van de invoer en de validaties tijdens het trainen. De aparte eindtest en de wachttijd tellen niet mee. Bij de combinatie staat hier alleen de extra tijd voor de classificatielaag. In de ranglijst tel ik beide trainingen bij elkaar op.</p>
    <p>De mails zijn synthetisch. Dezelfde eindtest is ook in de eerdere LoRA-proef gebruikt. De scores laten zien hoe de methoden het op deze set doen. In een echte mailbox kan dat anders uitpakken.</p>
    <p><a href="../qwen/data/zeven/train.jsonl">20.000 trainingsmails</a> · <a href="../qwen/data/duizend/validatie.jsonl">1.000 validatiemails</a> · <a href="../qwen/data/duizend/eindtest.jsonl">1.000 eindtestmails</a></p></section>''')
    return '\n'.join(delen)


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
    delen.append('<p>Dit zijn resultaten op synthetische mails. We hebben de eindtest uit de eerdere LoRA-proef hergebruikt. Een klein verschil tussen twee methoden kan op een andere set mails anders uitvallen.</p>')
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
    for key,r in metingen.items():
        schrijf(DOCS/f'reeks-{key}.html',detail(key,r))
    index=DOCS/'index.html'
    html=index.read_text()
    if BEGIN not in html:
        marker='<section id="promptproeven"'
        html=html.replace(marker,BEGIN+EINDE+'\n'+marker,1)
        html=html.replace('<h1>Qwen vóór en na finetuning</h1>','<h2>Eerdere reeks met LoRA</h2>',1)
    assert html.count(BEGIN)==html.count(EINDE)==1
    schrijf(index,html.split(BEGIN)[0]+BEGIN+'\n'+overzicht(actief,metingen)+'\n'+EINDE+html.split(EINDE)[1])
    blog(metingen)
    print(actief)
    print({k:r['eind']['goed'] for k,r in metingen.items() if r['eind']})


if __name__=='__main__':
    publiceer()
