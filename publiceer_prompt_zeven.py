"""Publiceer de lokale meetstand zonder de voorgaande reeks te wijzigen."""
from html import escape
from pathlib import Path
import json
from exporteer_finetuning import DOCS, pagina
from plan_prompt_zeven import STAND, PAGINA, FASEN, wachtrij
from zeven_pagina import LABELS, HAND, duur, getal, tabel, regels

W = STAND.parent
NAMEN = {code: naam for _,_,taken in FASEN for code,naam,_ in taken}


def voortgang():
    pad = W/'E3'
    curve = regels(pad/'validatiecurve.jsonl')
    if not curve:
        return '<p>De eerste validatie loopt.</p>'
    beste = max(curve,key=lambda r:r['goed'])
    stap = curve[-1]['stap']
    def punt(r):
        return 64+780*r['stap']/max(100,stap), 265-220*r['goed']/935
    punten = ' '.join(f'{x:.2f},{y:.2f}' for x,y in map(punt,curve))
    x,y = punt(beste)
    titel = f"Beste resultaat tot nu toe {beste['goed']} van 935 ({getal(100*beste['goed']/935,1)}%) bij stap {beste['stap']}."
    tekst = f'<p>Uitgevoerd tot en met stap {stap}. {titel} Na elke 100 stappen meten we op dezelfde validatieset.</p>'
    if (pad/'training.json').exists():
        data = json.loads((pad/'training.json').read_text())
        titel = titel.replace(' tot nu toe','')
        tekst = f"""<p>{titel} In totaal {stap} stappen, {getal(stap/2500)} rondes. De training duurde {duur(data['seconden'])}. MLX gebruikte op de piek {getal(data['mlx_piek_gb'])} GB. Reden om te stoppen was {escape(data['reden_stop'])}.</p>"""
    if stap:
        tekst += '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 325" role="img" aria-label="Percentage goede eerste keuzes per 100 trainingsstappen" style="display:block;width:100%;height:auto">'
        for label in range(0,101,20):
            yc = 265-2.2*label
            tekst += f'<path d="M64 {yc}H844" stroke="#bfd3cc"/><text x="54" y="{yc+5}" font-size="16" text-anchor="end">{label}%</text>'
        ticks = sorted({round(stap*i/500)*100 for i in range(6)})
        for t in ticks:
            tekst += f'<text x="{64+780*t/stap}" y="286" font-size="16" text-anchor="middle">{t}</text>'
        tekst += f'<polyline points="{punten}" stroke="#00675e" stroke-width="3" fill="none"/><circle cx="{x}" cy="{y}" r="6" fill="#b64022"/><text x="450" y="316" font-size="16" text-anchor="middle">Trainingsstappen</text></svg>'
    tekst += tabel('Resultaat per 100 stappen',['Stap','Goed van 935','Eerste keuze goed','Verschil in aantal goed'],
          [[str(r['stap']),str(r['goed']),getal(100*r['goed']/935,1)+'%',f"{r['goed']-curve[i-1]['goed']:+d}" if i else '—'] for i,r in enumerate(curve)])
    return '<section class="chapter"><h2>Training met de nieuwe prompt</h2>'+tekst+'</section>'


def uitslag(code, d):
    test = code.startswith('F')
    soort = 'Eindtest' if test else 'Validatie'
    bron = W/'eindtest.jsonl' if test else DOCS.parent/'qwen/data/zeven/validatie.jsonl'
    records = regels(bron)
    antwoorden = d['zonder']['resultaten']
    assert len(records) == len(antwoorden) == 1000
    assert all((m['id'],m['afdeling']) == (x['id'],x['verwacht']) for m,x in zip(records,antwoorden))
    assert all(x['afdeling'] in LABELS for x in antwoorden)
    rijen = []
    for label, naam in LABELS.items():
        subset = [x for x in antwoorden if x['verwacht']==label]
        goed = sum(x['afdeling']==label for x in subset)
        rijen.append([naam, str(len(subset)), str(goed), str(len(subset)-goed), getal(100*goed/len(subset),1)+'%'])
    n = sum(int(r[1]) for r in rijen)
    goed = sum(int(r[2]) for r in rijen)
    assert n == 935 and goed == d['zonder']['goed']
    prompt = d['prompt']
    tekst = f'''<header class="tutorial-title"><h1>{code} · {escape(NAMEN[code])}</h1>
    <p>{soort} · <a href="{PAGINA}#{prompt}">Prompt {prompt}</a> · <a href="./#promptproeven">Alle proeven</a></p></header>
    <section class="chapter"><h2>{goed} van de {n} goed ({getal(100*goed/n,1)}%)</h2>
    <p>Qwen krijgt het onderwerp en de hele mail. We vergelijken de eerste afdelingskeuze met de vooraf vastgelegde bestemming. Bij {n-goed} mails koos Qwen een andere afdeling. De 65 onduidelijke mails hebben geen juiste afdeling en staan apart vermeld.</p>
    {tabel('Eerste keuze per afdeling',['Verwachte afdeling','Mails','Goed','Fout','Goed in %'],rijen)}
    <p>De 65 onduidelijke mails horen bij een medewerker. Als het model toch een van de zeven afdelingen moet kiezen, verdeelt het ze als volgt.</p>
    {tabel('Verdeling van de 65 onduidelijke mails',['Gekozen afdeling','Mails'],[[naam,str(sum(x['verwacht']==HAND and x['afdeling']==k for x in antwoorden))] for k,naam in LABELS.items()])}
    <p>Mediane rekentijd {getal(d["ms"],1)} ms per mail in groepen van acht na opwarming, exclusief tokenisatie en HTTP. Meetduur {duur(d["duur"])}. Piekgeheugen in MLX {getal(d["gb"])} GB.</p></section>'''
    if code == 'E3':
        tekst += voortgang()
    naam = f'prompt-zeven-{code}.html'
    (DOCS/naam).write_text(pagina(NAMEN[code],tekst,naam))


def publiceer():
    stand = json.loads(STAND.read_text())
    for k,r in stand.items():
        if r['status']=='Klaar':
            uitslag(k,json.loads((W/f'{k}.json').read_text()))
            print(k,r.get('direct'),r.get('duur'))
        elif k=='E3' and r['status']=='Bezig':
            prompt = max((key for key in stand if key.startswith('D') and key!='D1'),key=lambda key:stand[key]['aantal'])
            tekst = f'<header class="tutorial-title"><h1>E3 · {NAMEN[k]}</h1><p><a href="{PAGINA}#{prompt}">Prompt {prompt}</a> · <a href="./#promptproeven">Alle proeven</a></p></header>'
            naam = 'prompt-zeven-E3.html'
            (DOCS/naam).write_text(pagina(NAMEN[k],tekst+voortgang(),naam))
    index = DOCS/'index.html'
    s = index.read_text()
    i = s.index('<section id="promptproeven"')
    j = s.index('<section id="inlichtingen"', i)
    index.write_text(s[:i]+wachtrij(stand)+'\n'+s[j:])


if __name__ == '__main__':
    publiceer()
