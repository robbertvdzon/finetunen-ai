"""Controleer meetbestanden en maak de HTML van de zeventien stappen."""
from collections import Counter
import json
from pathlib import Path
from html import escape
from plan_inlichtingen import FASEN, PLAN, tabel, AFDELINGEN

ROOT=Path(__file__).resolve().parent
W=ROOT/'proef/zeven'
DATA=ROOT/'docs/qwen/data/zeven'
DOCS=ROOT/'docs/methoden'
BRON={f'C{i}':b for i,(_,b) in enumerate(__import__('plan_inlichtingen').VARIANTEN,1)}
LABELS={x.lower().replace(" ","_"):x for x,_,_ in AFDELINGEN}
HAND='handmatig_uitzoeken'
DATASETS=dict(P1='train',P2='validatie',P3='eindtest')


def lees(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def regels(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.is_file() else []


def duur(s):
    m,s=divmod(round(s),60)
    return f"{m} min {s:02} s" if m else f"{s} s"


def getal(n,c=2):
    return f"{n:.{c}f}".replace(".",",")


def controleer(d,records):
    assert len(records)==1000 and len({r['id'] for r in records})==1000
    for key in ('met','zonder'):
        r=d[key]
        groepen=Counter()
        for m,x in zip(records,r['resultaten'],strict=True):
            assert (m['id'],m['afdeling'])==(x['id'],x['verwacht'])
            assert 0<=x['score']<=1
            keuze=list(LABELS)[ord(x['code'])-65]
            if key=='met' and x['score']<d['drempel']/100:
                keuze=HAND
            assert keuze==x['afdeling']
            goed=keuze==m['afdeling']
            if keuze==HAND:
                groep='terecht_handmatig' if goed else 'onnodig_handmatig'
            else:
                groep=('goed_' if goed else 'verkeerde_')+('klantenservice' if keuze=='klantenservice' else 'specialist')
            groepen[groep]+=1
        assert groepen==r['aantallen'] and r['totaal']==sum(groepen.values())
        fout=groepen['verkeerde_specialist']+groepen['verkeerde_klantenservice']
        assert r['foutpunten']==5*fout+groepen['onnodig_handmatig']
        assert r['goed']==1000-fout-groepen['onnodig_handmatig']
    assert abs(d['cijfer']-max(0,10*(935-d['met']['foutpunten'])/935))<1e-8


def meetrij(d):
    t=d['met']['aantallen']
    goed=t.get('goed_specialist',0)+t.get('goed_klantenservice',0)
    fout=t.get('verkeerde_specialist',0)+t.get('verkeerde_klantenservice',0)
    return [getal(100*d['zonder']['goed']/935,1)+'%',str(d['drempel'])+'%',str(goed),str(fout),str(1000-goed-fout),
            getal(d['cijfer']),getal(d['ms'],1),getal(d['gb'])+' GB',duur(d['duur'])]


def details(d):
    direct,grens,goed,fout,hand,cijfer,ms,gb,tijd=meetrij(d)
    m=d['met']
    rijen=[]
    for label,naam in {**LABELS,HAND:'Handmatig uitzoeken'}.items():
        x=[v for v in m['resultaten'] if v['verwacht']==label]
        directgoed=sum(v['afdeling']==label for v in d['zonder']['resultaten'] if v['verwacht']==label)
        h=sum(v['afdeling']==HAND for v in x)
        g=sum(v['afdeling']==label!=HAND for v in x)
        rijen.append([naam,*map(str,(len(x),directgoed,g,len(x)-g-h,h))])
    t=m['aantallen']
    return f'''<p><strong>{cijfer}/10</strong> bij een drempel van {grens}. Zonder drempel was de eerste keuze bij {d["zonder"]["goed"]} van de 935 routeerbare mails goed ({direct}).</p>
    <p>Van alle 1.000 mails gingen er {goed} automatisch goed en {fout} automatisch verkeerd. Van de {hand} handmatige beoordelingen waren er {t.get("terecht_handmatig",0)} terecht en {t.get("onnodig_handmatig",0)} onnodig.</p>
    {tabel("Bestemmingen",["Verwacht","Aantal","Direct goed","Auto goed","Auto fout","Handmatig"],rijen)}
    <p>Mediane rekentijd {ms} ms per mail in batches van acht. Meetduur {tijd}, piek in MLX {gb}. Dit is modelverwerking na opwarming, exclusief tokenisatie en HTTP.</p>'''


def publiceer(pagina,grafiek):
    status=lees(W/'status.json')
    bezig=status.get('bezig')
    data={k:regels(DATA/(v+'.jsonl')) for k,v in DATASETS.items()}
    assert list(map(len,data.values()))==[20000,1000,1000]
    assert len({r['mail'].strip().casefold() for rs in data.values() for r in rs})==22000
    resultaat={}
    for _,_,taken in FASEN:
        for code,naam,_ in taken:
            info=''
            waarden=[]
            staat="Bezig" if code==bezig else "In wachtrij"
            if code in DATASETS:
                aantallen=Counter(r['afdeling'] for r in data[code])
                assert aantallen[HAND]==(0 if code=='P1' else 65)
                info=tabel('Verdeling',['Bestemming','Aantal'],[(v,str(aantallen[k])) for k,v in {**LABELS,HAND:'Handmatig uitzoeken'}.items()])
                info+='<p>We vergelijken genormaliseerde mailteksten en opeenvolgende groepen van vijf woorden. Vanaf 72% Jaccard-overlap weren we nieuwe voorbeelden. De gegevens zijn synthetisch.</p>'
                if code!='P3' or status.get('klaar'):
                    info+=f'<p><a href="../qwen/data/zeven/{DATASETS[code]}.jsonl">Download de mails als JSONL</a></p>'
                else:
                    info+='<p>Deze set blijft apart tot de meetinstellingen vaststaan.</p>'
                staat="Klaar"
            elif code.startswith('B'):
                pad=W/code
                train=lees(pad/'training.json')
                curve=regels(pad/'validatiecurve.jsonl')
                beste=lees(pad/'beste.json')
                if curve and beste:
                    waarden=[str(beste['stap']),str(curve[-1]['stap'])]
                    if train:
                        assert train['trainingsmails']==20000 and train['uitgevoerde_stappen']==curve[-1]['stap']
                        waarden.extend([getal(train['mlx_piek_gb'])+' GB',duur(train['seconden'])])
                        staat="Klaar"
                    info=f'<p>Validatie op 1.000 mails. Beste stap tot nu toe {waarden[0]}, uitgevoerd {waarden[1]}. Eén ronde telt 2.500 stappen.</p>'
                    info+=grafiek(curve,beste,train)
                    info+=tabel('Validatie per 100 stappen',['Stap','Direct goed /935','Drempel','Cijfer'],[(str(r['stap']),str(r['goed_zonder_drempel']),str(r['drempel'])+'%',getal(r['cijfer'])) for r in curve])
                    for k,b in BRON.items():
                        if b==code and (W/(k+'-validatie.json')).exists():
                            d=lees(W/(k+'-validatie.json'))
                            controleer(d,data['P2'])
                            info+=f'<h3>Validatie voor {k}</h3>'+details(d)
            else:
                test=code.startswith('C')
                k=code if test else next(k for k,b in BRON.items() if b==code)
                d=lees(W/(k+('.json' if test else '-validatie.json')))
                if d:
                    controleer(d,data['P3' if test else 'P2'])
                    if test:
                        vast=lees(W/'vast.json')[k]
                        assert all(d[a]==vast[a] for a in ('bias','drempel'))
                    info=('<p>Nieuwe eindtest met vooraf vastgelegde instellingen.</p>' if test else '<p>Validatie voor het kiezen van de drempel.</p>')+details(d)
                    waarden=meetrij(d)
                    staat="Klaar"
            resultaat[code]=dict(status=staat,waarden=waarden,link=bool(info))
            if code.startswith('B') and waarden:
                resultaat[code]['validatie']=getal(beste['cijfer'])
            if info:
                bestand=f'zeven-{code}.html'
                tekst=f'<header class="tutorial-title"><h1>{code} · {escape(naam)}</h1><p>{staat} · <a href="{PLAN}">Testplan</a> · <a href="index.html#inlichtingen">Wachtrij</a></p></header>'+info
                (DOCS/bestand).write_text(pagina(naam,tekst,bestand))
    moment="Afgerond" if status.get('klaar') else ("Validatie van de gekozen gewichten" if bezig and bezig.startswith('V') else f"Bezig met {bezig}" if bezig else "Voorbereiding")
    (W/'publicatie.json').write_text(json.dumps(dict(moment=moment,stappen=resultaat),indent=2))
