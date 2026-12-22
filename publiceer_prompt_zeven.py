"""Publiceer de lokale meetstand zonder de voorgaande reeks te wijzigen."""
from html import escape
from pathlib import Path
import json
from exporteer_finetuning import DOCS, pagina
from plan_prompt_zeven import STAND, PAGINA, FASEN, wachtrij
from zeven_pagina import LABELS, HAND, duur, getal, tabel, regels

W = STAND.parent
NAMEN = {code: naam for _,_,taken in FASEN for code,naam,_ in taken}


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
    <p>Qwen krijgt het onderwerp en de hele mail. We vergelijken de eerste afdelingskeuze met de vooraf vastgelegde bestemming. Bij {n-goed} mails koos Qwen een andere afdeling. De 65 onduidelijke mails hebben geen juiste afdeling en tellen hier apart mee.</p>
    {tabel('Eerste keuze per afdeling',['Verwachte afdeling','Mails','Goed','Fout','Goed in %'],rijen)}
    <p>De 65 onduidelijke mails horen bij een medewerker. Als het model toch een van de zeven afdelingen moet kiezen, verdeelt het ze als volgt.</p>
    {tabel('Verdeling van de 65 onduidelijke mails',['Gekozen afdeling','Mails'],[[naam,str(sum(x['verwacht']==HAND and x['afdeling']==k for x in antwoorden))] for k,naam in LABELS.items()])}
    <p>Mediane rekentijd {getal(d["ms"],1)} ms per mail in groepen van acht na opwarming, exclusief tokenisatie en HTTP. Meetduur {duur(d["duur"])}. Piekgeheugen in MLX {getal(d["gb"])} GB.</p></section>'''
    naam = f'prompt-zeven-{code}.html'
    (DOCS/naam).write_text(pagina(NAMEN[code],tekst,naam))


def publiceer():
    from prompt_zeven_run import klaar
    stand = json.loads(STAND.read_text())
    for k,r in stand.items():
        if r['status']=='Klaar':
            if 'aantal' not in r:
                klaar(k)
            uitslag(k,json.loads((W/f'{k}.json').read_text()))
            print(k,r.get('direct'),r.get('duur'))
    index = DOCS/'index.html'
    s = index.read_text()
    i = s.index('<section id="promptproeven"')
    j = s.index('<section id="inlichtingen"', i)
    index.write_text(s[:i]+wachtrij()+'\n'+s[j:])


if __name__ == '__main__':
    publiceer()
