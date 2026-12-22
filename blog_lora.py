"""Gebruik de actuele validatie totdat de gepaarde eindtest van Qwen en LoRA klaar is."""
from pathlib import Path
import json

from plan_prompt_zeven import STAND, PROMPTS
from prompt_duizend import VALIDATIE, EIND
from zeven_pagina import getal, lees, regels

W = STAND.parent
HER = W/'duizend'
BLOG = Path(__file__).parent/'docs/index.html'
BEGIN = '<!-- lora-resultaten -->'
EINDE = '<!-- einde-lora-resultaten -->'


def aantal(n):
    return f'{n:,}'.replace(',', '.')


def controle(d, code, mails):
    assert d['code']==code and d['prompt']=='D3'
    from prompt_zeven_run import vingerafdruk
    assert d['set']==vingerafdruk(EIND if code.startswith('F') else VALIDATIE)
    resultaten = d['zonder']['resultaten']
    assert len(resultaten)==len(mails)==1000
    assert len({m['id'] for m in mails})==1000
    assert all((m['id'],m['afdeling'])==(r['id'],r['verwacht']) for m,r in zip(mails,resultaten))
    n = sum(r['afdeling']==r['verwacht'] for r in resultaten)
    assert n==d['zonder']['goed']
    return n


def cijfers():
    stand = lees(HER/'voortgang.json')
    if stand.get('F5',{}).get('status')=='Klaar':
        from prompt_zeven_run import vingerafdruk
        vast = lees(W/'vast.json')
        assert vast['winnaar']=='D3' and vast['training']
        assert vast['mails']==vingerafdruk(EIND)
        assert vast['nieuw']==vingerafdruk(W/'E3/beste.safetensors')
        assert vast['prompts']['D3']==list(PROMPTS['D3'])
        mails = regels(EIND)
        return 'eindtest',1000,*(controle(lees(W/f'{k}.json'),k,mails) for k in ('F2','F5'))
    if stand.get('E3',{}).get('status')=='Klaar':
        mails = regels(VALIDATIE)
        return 'validatie',1000,*(controle(lees(HER/f'{k}.json'),k,mails) for k in ('D3','E3'))
    curve = regels(W/'E3/validatiecurve.jsonl')
    assert all(r['prompt']=='D3' for r in curve) and curve[0]['stap']==0
    assert curve[0]['goed']==lees(W/'D3.json')['zonder']['goed']
    return 'validatie',935,curve[0]['goed'],max(r['goed'] for r in curve)


def sectie():
    fase,n,voor,na = cijfers()
    eind = fase=='eindtest'
    totaal = aantal(n)
    curve = regels(W/'E3/validatiecurve.jsonl')
    best = max(curve,key=lambda r:r['goed'])
    training = lees(W/'E3/training.json')
    if training:
        assert training['beste_stap']==best['stap']
        status = f"Ik heb {aantal(training['uitgevoerde_stappen'])} stappen getraind. Bij stap {aantal(best['stap'])} koos Qwen op de validatiemails het vaakst de juiste afdeling. Die versie heb ik bewaard."
    else:
        status = f"Na {aantal(curve[-1]['stap'])} trainingsstappen is de versie van stap {aantal(best['stap'])} tot nu toe de beste."
    if eind:
        kop = 'Testresultaten'
        intro = 'Voor de eindtest heb ik beide versies van Qwen dezelfde 1.000 nieuwe mails voorgelegd. Het enige verschil is de LoRA-adapter. De instructie, het onderwerp en de tekst van elke mail zijn gelijk. Iedere mail telt één keer mee.'
        links = '<a href="methoden/prompt-zeven-F2.html">Eindtest zonder LoRA</a> · <a href="methoden/prompt-zeven-F5.html">Eindtest met LoRA</a>'
        slot = f'Ook met de adapter koos Qwen bij {aantal(n-na)} mails de verkeerde afdeling. De mails zijn synthetisch. Voordat ik dit filter bij een reparatiedienst zou inzetten, zou ik dezelfde vergelijking doen met echte, nagekeken klantmails.'
    else:
        kop = 'Voorlopige resultaten'
        intro = f'Voor deze tussenstand vergelijk ik Qwen vóór en na het finetunen op dezelfde {totaal} validatiemails. Ik gebruik in beide gevallen precies dezelfde instructie. Per mail kijk ik of Qwen meteen de juiste afdeling kiest.'
        if n==935:
            intro += ' De training begon met 935 beoordeelbare mails. Voor de volgende meting heb ik daar 65 nieuwe mails met een duidelijke bestemming aan toegevoegd.'
        links = '<a href="methoden/prompt-zeven-E3.html">Bekijk de trainingsgrafiek</a>'
        slot = 'Met de validatiemails kies ik welke versie ik bewaar. Daardoor kan de score op die mails extra gunstig uitvallen. De definitieve vergelijking volgt op 1.000 aparte eindtestmails.'
    verschil = na-voor
    winst = f'Met LoRA koos Qwen bij <strong>{aantal(abs(verschil))} mails {"meer" if verschil>0 else "minder"}</strong> de juiste afdeling.' if verschil else 'Beide modellen kozen even vaak de juiste afdeling.'
    return f'''<h2>{kop}</h2>
        <p>{status} {intro}</p>
        <div class="table-frame results" role="region" aria-label="Qwen voor en na LoRA" tabindex="0">
          <table>
            <caption>{fase.capitalize()} op {totaal} mails met één juiste afdeling</caption>
            <thead><tr><th scope="col">Resultaat</th><th scope="col">Zonder finetuning</th><th scope="col">Met LoRA</th></tr></thead>
            <tbody>
              <tr><th scope="row">Juiste afdeling</th><td>{aantal(voor)}</td><td>{aantal(na)}</td></tr>
              <tr><th scope="row">Verkeerde afdeling</th><td>{aantal(n-voor)}</td><td>{aantal(n-na)}</td></tr>
              <tr><th scope="row">Percentage correct</th><td><strong>{getal(100*voor/n,1)}%</strong></td><td><strong>{getal(100*na/n,1)}%</strong></td></tr>
              <tr><th scope="row">Totaal</th><td>{totaal}</td><td>{totaal}</td></tr>
            </tbody>
          </table>
        </div>
        <p>{winst} {slot}</p>
        <p>{links}</p>'''


def publiceer():
    html = BLOG.read_text()
    assert html.count(BEGIN)==html.count(EINDE)==1
    links, rest = html.split(BEGIN)
    _, rechts = rest.split(EINDE)
    nieuw = links+BEGIN+'\n        '+sectie()+'\n        '+EINDE+rechts
    if nieuw != html:
        BLOG.write_text(nieuw)
    print(cijfers())


if __name__ == '__main__':
    publiceer()
