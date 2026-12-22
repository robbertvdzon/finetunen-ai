"""Werk uitsluitend het testplan, de nieuwe metingen en hun wachtrij bij."""
from exporteer_finetuning import pagina, grafiek, DOCS, plan
from zeven_pagina import publiceer

if __name__=="__main__":
    publiceer(pagina,grafiek)
    pad=DOCS/'index.html'
    s=pad.read_text()
    begin=s.index('<section id="inlichtingen"')
    eind=s.index('<section class="chapter"><h2>Waar in Qwen',begin)
    pad.write_text((s[:begin]+plan.wachtrij()+'\n    '+s[eind:]).replace('Nieuw testplan voor zeven afdelingen','Testplan voor zeven afdelingen').replace('Bekijk de geplande proeven','Bekijk de voortgang'))
    (DOCS/plan.PLAN).write_text(pagina("Testplan voor zeven afdelingen",plan.artikel(),plan.PLAN))
    print(plan.stand()['moment'])
    for k,r in plan.stand()['stappen'].items():
        if r['link']:
            assert f'zeven-{k}.html' in pad.read_text()
            print(k,r['status'],*r['waarden'])
