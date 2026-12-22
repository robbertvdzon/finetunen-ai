"""Controleer de validatieproeven en bouw de bijbehorende pagina’s."""
from html import escape
import json
from meet_prompts import W, DATA, router, beoordeel, nummer, handmatig_cijfer
from exporteer_finetuning import pagina, DOCS, METHODEN, hoofd
from promptwachtrij import fasen


def vergelijk_pagina(k, naam, mails, status):
    rijen=[]
    for bestand, titel in [("referentie.json","Oorspronkelijk"), ("meting.json","Met voorbeelden")]:
        d=json.loads((W/k/bestand).read_text())
        antwoorden=d["zonder_drempel"]["resultaten"]
        controle=beoordeel(mails,antwoorden)
        assert all(d[v]==x for v,x in controle.items())
        met=d["met_drempel"]
        a=met["aantallen"]
        goed=a.get("goed_specialist",0)+a.get("goed_klantenservice",0)
        fout=a.get("verkeerde_specialist",0)+a.get("verkeerde_klantenservice",0)
        score=nummer(handmatig_cijfer(met),2)
        cijfers=[titel,d["zonder_drempel"]["goed"],str(d["drempel"])+"%",goed,fout,1000-goed-fout,score]
        print(k,*cijfers)
        rijen.append("<tr>"+"".join(f"<td>{x}</td>" for x in cijfers)+"</tr>")
    assert status[k]["cijfer"]==score
    inhoud=f"""<header class="tutorial-title"><h1>{escape(naam)}</h1>
    <p>Dezelfde opgeslagen gewichten en dezelfde 1.000 validatiemails in MLX. Alleen de instructie verandert. We meten de eerste tokenkeuze of bij een classificatielaag de directe afdelingskeuze.</p></header>
    <div class="table-frame"><table><thead><tr><th>Instructie</th><th>Goed zonder drempel</th><th>Drempel</th><th>Automatisch goed</th><th>Automatisch fout</th><th>Handmatig</th><th>Cijfer</th></tr></thead>
    <tbody>{''.join(rijen)}</tbody></table></div>
    <p>Per instructie kiezen we de drempel met de minste foutpunten. Alles handmatig levert 0 op. Deze validatie dient voor de selectie. De eindtest volgt apart.</p>
    <h2>Nieuwe instructie</h2><div class="command"><pre><code>{escape(d['prompt'])}</code></pre></div>
    <p><a href="./#promptproeven">Bekijk alle proeven</a></p>"""
    bestand="prompt-"+k+".html"
    (DOCS/bestand).write_text(pagina(naam,inhoud,bestand))


def publiceer():
    mails=router.lees(DATA/"validatie-1000.jsonl")
    status=json.loads((W/"voortgang.json").read_text())
    for _,_,taken in fasen(METHODEN)[:3]:
        for k,naam in taken.items():
            if status.get(k,{}).get("status")!="Klaar":
                continue
            if k.startswith("model-"):
                vergelijk_pagina(k,naam,mails,status)
                continue
            d=json.loads((W/k/"meting.json").read_text())
            bron="voorbeelden" if k=="vorm-letter" else k
            antwoorden=router.lees(W/bron/"antwoorden.jsonl")
            assert len(antwoorden)==1000 and [r["id"] for r in antwoorden]==[m["id"] for m in mails]
            assert all(d[v]==x for v,x in beoordeel(mails,antwoorden).items())
            met=d["met_drempel"]
            a=d["zonder_drempel"]["aantallen"]
            goed=a.get("goed_specialist",0)+a.get("goed_klantenservice",0)
            score=nummer(handmatig_cijfer(met),2)
            assert score==status[k]["cijfer"]
            print(k,goed,met["ongeldige_codes"],score,status[k]["meetduur"])
            bestand="prompt-"+k+".html"
            uitleg="We gebruiken de kans op de letter. We laten maximaal 32 tokens toe om ook ongevraagde tekst te ontdekken."
            if k.startswith("vorm-") and k!="vorm-letter":
                uitleg="We vermenigvuldigen de kansen van de tokens die de afdelingsnaam bevatten. We laten maximaal 96 tokens toe."
            if k=="vorm-letter":
                uitleg+=" Deze rij hergebruikt de meting met twaalf voorbeelden."
            inhoud=f"""<header class="tutorial-title"><h1>{escape(naam)}</h1>
            <p>Qwen2.5 0,5B Instruct · 1.000 validatiemails · temperatuur 0</p></header>
            <p>Zonder drempel koos Qwen {goed} keer de juiste afdeling. Er waren {met['ongeldige_codes']} ongeldige antwoorden. Deze gaan naar handmatige beoordeling.</p>
            <p>{uitleg} Bij de gekozen drempel van {d['drempel']}% gingen {status[k]['automatisch_goed']} mails automatisch naar de juiste afdeling. Het validatiecijfer is {score}/10. Volledig handmatig verwerken scoort 0.</p>
            <h2>De instructie</h2><div class="command"><pre><code>{escape(d['prompt'])}</code></pre></div>
            <p>Het onderwerp en de mailtekst volgen in een apart bericht. <a href="./#promptproeven">Vergelijk alle proeven</a>.</p>"""
            (DOCS/bestand).write_text(pagina(naam,inhoud,bestand))
    hoofd()


if __name__=="__main__":
    publiceer()
