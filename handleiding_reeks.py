"""Stel per methode een zelfstandige, zichtbare Bash-handleiding samen."""
from html import escape
from textwrap import indent
from pathlib import Path
from reeks_duizend import REEKS, COMBI, W, ROOT
from zeven_pagina import lees
from exporteer_finetuning import pagina

BRON = ROOT / 'handleiding'
KOP = 'classificatielaag'
LOKAAL = {KOP, COMBI, 'adapterlagen'}
VOORBEELD = 'Even checken'
MAIL = 'Waarom is de afgesproken korting niet op de rekening voor de magnetron verwerkt?\nHet modelnummer is van de sticker afgesleten.'
INSTELLING = {
    'basis': '',
    KOP: 'q.freeze()',
    COMBI: '''q.load_weights("volledig/beste.safetensors")
q.freeze()''',
    'volledig': '''mx.set_cache_limit(256 * 1024**2)
q.unfreeze()
leertempo = 2e-5''',
    'laatste-lagen': '''q.freeze()
for laag in q.layers[-4:]:
    laag.unfreeze()
leertempo = 2e-5''',
    'bitfit': '''q.freeze()
for _, laag in q.named_modules():
    if "bias" in laag:
        laag.unfreeze(keys=["bias"], recurse=False)
leertempo = 5e-4''',
    'adapterlagen': '''q.freeze()
for i in range(20, 24):
    q.model.layers[i] = Adapter(q.layers[i], 896, q.model.embed_tokens.weight.dtype)
leertempo = 3e-4''',
    'ia3': '''q.freeze()
for laag in q.layers:
    laag.self_attn.k_proj = Schaal(laag.self_attn.k_proj, False)
    laag.self_attn.v_proj = Schaal(laag.self_attn.v_proj, False)
    laag.mlp.down_proj = Schaal(laag.mlp.down_proj, True)
leertempo = 3e-4''',
}
INSTELLING['lora'] = '''from mlx_lm.tuner.utils import linear_to_lora_layers
q.freeze()
linear_to_lora_layers(q, 4, {"rank": 8, "scale": 20.0, "dropout": 0.0})
leertempo = 1e-4'''
INSTELLING['qlora'] = '''from mlx_lm.utils import quantize_model, dequantize_model
q, config = quantize_model(q, config, group_size=64, bits=4)
''' + INSTELLING['lora']

def stuk(naam):
    return (BRON / (naam+'.py')).read_text().strip()


def programma(k):
    vast = lees(W/'vast.json')
    systeem, prompt = vast['instructie']
    prompt = prompt.replace('[onderwerp]\n[mailtekst]', '{bericht}')
    delen = [f'''methode = "{k}"
namen = {vast["afdelingen"]!r}
woorden = {vast["antwoorden"]!r}
systeem = """{systeem}"""
vraag = """{prompt}"""''', stuk('invoer')]
    if k in ('adapterlagen','ia3'):
        bron = (ROOT/'docs/qwen/vergelijk.py').read_text()
        start,einde = ('Adapter','Schaal') if k=='adapterlagen' else ('Schaal','VoorloopCache')
        delen.append(bron[bron.index('class '+start):bron.index('class '+einde)].strip())
    if k=='basis':
        delen.append('''q.eval()
if sys.argv[1] == "meet":
    for setnaam in ("validatie", "eindtest"):
        mails = lees(setnaam)
        print(setnaam, tel(mails, basis(q, mails)), "goed van", len(mails))''')
    else:
        delen += [INSTELLING[k], stuk('selectie'), stuk('kop' if k.endswith(KOP) else 'taal'), stuk('draai')]
        if k in LOKAAL:
            delen.append('elif sys.argv[1] == "serve":\n'+indent(stuk('server'),'    '))
    return '\n\n'.join(delen)


def export(k):
    # Dit blok komt in hetzelfde script, onder de functies uit de eerste stap.
    body = stuk('gguf_maken')+'\n\n'
    if k in LOKAAL or k=='basis':
        body += 'schrijf_gguf(load("qwen")[0], "basis")'
    else:
        body += '''herstel()
schrijf_gguf(load("qwen")[0], "basis")
'''
        if k in ('lora','qlora','ia3'):
            fuse = 'laag.fuse()' if k=='ia3' else 'laag.fuse(dequantize=True)'
            body += f'''fusies = [(k, {fuse}) for k, laag in q.named_modules() if hasattr(laag, "fuse")]
q.update_modules(tree_unflatten(fusies))
'''
        if k=='qlora':
            body += 'q = dequantize_model(q)\n'
        body += 'schrijf_gguf(q, methode)'
    body += f'''

mail = {dict(onderwerp=VOORBEELD,mail=MAIL)!r}
for naam in {"['basis']" if k in LOKAAL or k=='basis' else "['basis', methode]"}:
    verzoek = dict(model="post-" + naam, prompt=tekst(mail), raw=True,
                   stream=False, keep_alive=0, options=dict(temperature=0, num_predict=1))
    Path(naam + ".json").write_text(json.dumps(verzoek))'''
    return 'if sys.argv[1] == "export":\n'+indent(body,'    ')


def commando(s):
    return '<div class="command terminal"><pre tabindex="0"><code>'+escape(s.strip(),quote=False)+'</code></pre></div>'


def installatie():
    return r'''(
set -eu
mkdir -p "$HOME/qwen-post"
cd "$HOME/qwen-post"
if ! command -v uv >/dev/null; then
  curl -fsSL https://astral.sh/uv/0.11.26/install.sh -o uv-install.sh
  UV_UNMANAGED_INSTALL="$PWD/tools" sh uv-install.sh
  export PATH="$PWD/tools:$PATH"
fi
test -x .venv/bin/python || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'mlx-lm==0.32.2' 'mlx==0.33.0' \
  'transformers==5.27.1' 'huggingface-hub==2.8.0' 'numpy==2.5.5' 'gguf==0.19.0'
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json --local-dir qwen
site=https://robbertvdzon.github.io/finetunen-ai/qwen/data
for pad in zeven/train.jsonl duizend/validatie.jsonl duizend/eindtest.jsonl; do
  curl -fsSL --retry 3 "$site/$pad" -o "${pad##*/}"
done
shasum -a 256 -c <<'HASH'
''' + '\n'.join(v+'  '+k+'.jsonl' for k,v in lees(W/'vast.json').items() if k in ('train','validatie','eindtest')) + '\nHASH\n)'


def aanroep(k):
    varianten = 'basis' if k in LOKAAL or k=='basis' else 'basis '+k
    return f'''(
set -euo pipefail
cd "$HOME/qwen-post"
export OLLAMA_HOST=127.0.0.1:11434
curl -fsS http://127.0.0.1:11434/api/version
.venv/bin/python export-{k}.py export
for variant in {varianten}; do
  echo "FROM ./$variant.gguf" > "Modelfile.$variant"
  ollama create "post-$variant" -f "Modelfile.$variant"
  echo "$variant"
  curl -fsS http://127.0.0.1:11434/api/generate \\
    -H 'Content-Type: application/json' --data-binary "@$variant.json" |
    plutil -extract response raw -
done
)'''


def herhaal(k):
    return 'cd "$HOME/qwen-post" && ' + '\n'.join(
        'curl -fsS http://127.0.0.1:11434/api/generate '+chr(92)+'\n  -H ' + "'Content-Type: application/json' --data-binary @" + v + ".json |\n  plutil -extract response raw -"
        for v in (['basis'] if k=='basis' or k in LOKAAL else ['basis',k]))


def lokaal():
    return r'''for route in zonder met; do
  echo "$route"
  curl -fsS "http://127.0.0.1:8765/$route" \
    -H 'Content-Type: application/json' \
    -d '{"onderwerp":"Even checken","mail":"Waarom is de afgesproken korting niet op de rekening voor de magnetron verwerkt?\nHet modelnummer is van de sticker afgesleten."}'
  echo
done'''


def link(k):
    return 'zelf-aan-de-slag.html' if k==KOP else 'methoden/zelf-'+k+'.html'


def stappen(k):
    regels = ['(', 'set -eu', 'cd "$HOME/qwen-post"', f"cat > {k}.py <<'PY'", programma(k), 'PY']
    if k!='basis':
        regels += [f'caffeinate -i .venv/bin/python -u {k}.py train',
                   f'.venv/bin/python -u {k}.py zonder']
    regels += [f'.venv/bin/python -u {k}.py meet', ')']
    return '\n'.join(regels)


def omzetting(k):
    return f"""(
set -eu
cd "$HOME/qwen-post"
cat {k}.py - > export-{k}.py <<'PY'

{export(k)}
PY
)"""


def document(titel, inhoud, pad):
    html=pagina(titel,inhoud,pad.split('/')[-1])
    html=html.replace('../meetresultaten.html','../methoden/').replace('v=qwen-route','v=praktijk3')
    if pad=='methoden/index.html':
        html=html.replace('/methoden/index.html','/methoden/').replace('href="../methoden/"','href="./" aria-current="page"')
        html=html.replace('<a href="./">Vergelijk alle methoden</a>', '<a href="../">Terug naar het artikel</a>')
    if pad=='zelf-aan-de-slag.html':
        html=html.replace('/methoden/zelf-aan-de-slag.html','/zelf-aan-de-slag.html')
        html=html.replace('href="../"','href="./"').replace('href="../','href="')
        html=html.replace('href="zelf-aan-de-slag.html"', 'href="zelf-aan-de-slag.html" aria-current="page"')
        html=html.replace('href="./">Vergelijk alle methoden','href="methoden/">Vergelijk alle methoden')
    if 'class="command terminal"' in html:
        src=('../' if pad.startswith('methoden/') else '')+'kopieer.js'
        html=html.replace('</body>',f'<script src="{src}" defer></script>\n</body>')
    return "\n".join(line.rstrip() for line in html.split("\n"))


def doe_het_zelf(k, r):
    naam=r['naam']
    basis=k=='basis'
    kop=k.endswith(KOP)
    root='' if k==KOP else '../'
    titel='Zelf een classificatielaag trainen' if k==KOP else ('De nulmeting uitvoeren' if basis else naam+' zelf proberen')
    keuze=''.join(f'<li><a href="{root}{link(m)}">{n}</a></li>' for m,(n,_) in REEKS.items() if m!=k)
    intro=('Qwen leest de mail. Je traint zelf de zeven rijen die bepalen waar die mail naartoe gaat. In de proef duurde dat ruim dertien minuten. Daarna kun je een eigen mail twee keer versturen en de antwoorden vergelijken.' if k==KOP else
           'Meet hoe vaak het oorspronkelijke model de juiste afdeling kiest.' if basis else
           'Train met 20.000 mails, kies een versie met 1.000 validatiemails en vergelijk die met het basismodel op 1.000 eindtestmails.')
    runtime=('Voor deze uitgang heb je twee reeksen interne waarden uit Qwen nodig. De standaard-API van Ollama geeft die combinatie niet terug.' if kop else
             'De vier extra lagen veranderen de berekening in Qwen. De standaardversie in Ollama kent die tussenstappen niet.')
    runtime+=' De vergelijking met en zonder training draait daarom via één lokale MLX-server. Wil je beide versies rechtstreeks in Ollama gebruiken? Volg dan de <a href="'+root+'methoden/zelf-laatste-lagen.html">handleiding voor de laatste vier blokken</a>.'
    if k not in LOKAAL:
        runtime='De meting draait in MLX. Daarna zet je '+('het model' if basis else 'beide versies')+' om naar GGUF en stuur je met <code>curl</code> een mail naar Ollama.'
    vooraf=''
    if k==COMBI:
        vooraf='<aside class="kanttekening"><strong>Eerst het hele model</strong><p>Doorloop eerst stap 1 en 2 van <a href="zelf-volledig.html">het hele model finetunen</a>. Laat <code>volledig/beste.safetensors</code> staan. Dit recept begint bij die gewichten en traint alleen een extra classificatielaag. De nulmeting gebruikt de oorspronkelijke Qwen.</p></aside>'
    html=f'''<header class="tutorial-title"><p class="eyebrow">Terminal · Mac met Apple Silicon</p>
    <h1>{titel}</h1><p>{intro}</p><p>{runtime}</p>
    <p><a href="{root}methoden/reeks-{k}.html">Uitleg en meetresultaten voor deze proef</a></p></header>
{vooraf}
    <section class="chapter"><h2>1. Zet je werkmap klaar</h2>
    <p>Gebruik een Mac met een M-chip, een recente versie van macOS en enkele GB vrije schijfruimte. Je hebt <a href="https://ollama.com/download/mac">Ollama</a> pas nodig bij de Ollama-stap. Sluit zware modellen tijdens de training.</p>
    <p>Plak elk blok in Terminal en wacht tot het klaar is. Bash en zsh werken allebei. Gebruik de eerste keer een lege map <code>~/qwen-post</code>. Dit blok installeert zo nodig <a href="https://docs.astral.sh/uv/">uv</a>, maakt een Python 3.12-omgeving en haalt MLX, de originele Qwen-gewichten en de drie databestanden op. Van deze site komen alleen de mails met hun labels. Alle code staat hieronder.</p>
    {commando(installatie())}
    <p>Drie keer <code>OK</code> betekent dat de bestanden kloppen. Bij de volgende methode kun je deze stap overslaan. Alle blokken gebruiken dezelfde werkmap.</p></section>
    <section class="chapter"><h2>2. {'Meet het basismodel' if basis else 'Start de training en de vergelijking'}</h2>
    <p>Het blok schrijft <code>{k}.py</code> en voert het meteen uit. Python koppelt MLX aan de zeven mogelijke antwoorden. Je hoeft geen code aan te vullen.</p>'''
    if not basis:
        html+=f'''<p>{'Het berekenen van de kenmerken kost de meeste tijd. Zodra alle mails zijn verwerkt, volgen de trainingsstappen snel achter elkaar.' if kop else 'Na het inlezen en omzetten van de mails kan het een paar minuten duren voor je de eerste score ziet.'} Het programma meet vanaf stap 0 elke 100 stappen en bewaart de eerste versie met de hoogste score. De training stopt na minimaal 2.500 stappen zodra vijf metingen op rij geen verbetering geven. De bovengrens is 50.000 stappen.</p>'''
    html+=commando(stappen(k))
    if not basis:
        html+=f'''<h3>Wat staat er nu op schijf?</h3>
        <p>In <code>~/qwen-post/{k}/</code> staan de gekozen gewichten in <code>beste.safetensors</code> en de validatiescore in <code>validatie.txt</code>. {'De schaal per kenmerk staat in <code>normalisatie.safetensors</code>. Bewaar beide gewichtsbestanden.' if kop else 'De oorspronkelijke modelmap <code>qwen</code> blijft intact.'} Een bestaande resultaatmap blokkeert een nieuwe training. Geef die map eerst een andere naam als je bewust opnieuw wilt beginnen.</p>
        <p>Het programma laadt de gekozen versie opnieuw, controleert de validatiescore en telt de goede antwoorden op de eindtest. In de blog waren dat <strong>279 zonder en {r["eind"]["goed"]} met training</strong>. Hardware en afronding kunnen de uitkomst beïnvloeden. Alleen de telling nog eens uitvoeren kan zo.</p>'''
        html+=commando(f'''(
set -eu
cd "$HOME/qwen-post"
.venv/bin/python {k}.py zonder
.venv/bin/python {k}.py meet
)''')
    else:
        html+='<p>In de proef waren 285 validatiemails en 279 eindtestmails goed ingedeeld. Beide bestanden bevatten 1.000 mails.</p>'
    html+='</section>'
    if k in LOKAAL:
        html+=f'''<section class="chapter"><h2>3. Verstuur dezelfde mail met en zonder training</h2>
        <p>Start de server in de eerste terminal. Hij luistert alleen op je eigen computer. De twee routes gebruiken de oorspronkelijke Qwen en je eigen getrainde versie. De keuze zit in de URL. Je hoeft bij een aanvraag geen bestanden mee te sturen.</p>
        {commando(f'cd "$HOME/qwen-post" && .venv/bin/python -u {k}.py serve')}
        <p>Wacht op <code>Klaar op http://127.0.0.1:8765</code>. Open een tweede terminal en plak dit blok.</p>
        {commando(lokaal())}
        <p>In deze proef gaf <code>/zonder</code> voor deze mail <code>{{"afdeling": "nazorg"}}</code> terug en <code>/met</code> gaf <code>{{"afdeling": "facturatie"}}</code>. Vervang het onderwerp en de tekst om een eigen mail te testen. Stop de server daarna in de eerste terminal met <kbd>Ctrl</kbd> + <kbd>C</kbd>.</p></section>'''
    alleen=basis or k in LOKAAL
    ollama='4. Optioneel · Het basismodel in Ollama' if k in LOKAAL else '3. '+('Start Qwen in Ollama' if basis else 'Zet beide modellen in Ollama')
    html+=f'''<section class="chapter"><h2>{ollama}</h2>
    <p>{'Deze stap laat alleen de oorspronkelijke Qwen in Ollama draaien. De getrainde variant gebruik je in stap 3.' if k in LOKAAL else 'Voor Ollama maken we per model één GGUF-bestand met de gewichten en de woordenlijst.'} {'De LoRA-correcties worden vooraf in de gewichten verwerkt.' if k in ('lora','qlora') else 'De schaalfactoren worden vooraf in de bijbehorende gewichten verwerkt.' if k=='ia3' else ''} De omzetter hieronder hoort specifiek bij Qwen2.5 0,5B Instruct. Hij gebruikt het pakket <code>gguf</code> uit stap 1.</p>
    <p>Open de Ollama-app. Gebruik je alleen de commandline, start dan <code>ollama serve</code> in een aparte terminal. Eén draaiende server is genoeg.</p>
    <h3>Maak het exportprogramma</h3>
    <p>Dit blok combineert de code uit stap 2 met de omzetter. Het schrijft <code>export-{k}.py</code>. Bij het exporteren wordt er geen training gestart.</p>
    {commando(omzetting(k))}
    <h3>Importeer en stuur de mail met curl</h3>
    <p><code>ollama create</code> registreert <code>post-basis</code>{'' if alleen else ' en de getrainde versie <code>post-'+k+'</code>'}. Gebruik deze namen alleen als ze vrij zijn of je ze wilt vervangen. De eerste API-aanvraag laadt het model. Met <code>keep_alive</code> op nul komt het geheugen na de aanroep weer vrij.</p>
    {commando(aanroep(k))}
    <p><code>plutil</code> toont het veld <code>response</code> uit het JSON-antwoord. Voor de mail over de korting gaf het basismodel in Ollama <code>controle</code> terug. {'' if alleen else 'De geëxporteerde versie gaf <code>'+('controle' if k=='ia3' else 'geld')+'</code> terug.'} De volgende keer volstaat deze aanroep. Vervang voor een eigen voorbeeld de klantmail in het veld <code>prompt</code> van het JSON-bestand. Laat de instructie en de speciale tokens staan.</p>
    {commando(herhaal(k))}
    <p><strong>Wat meet deze aanroep?</strong> Ollama genereert één token uit de hele woordenschat. De cijfers in het artikel komen uit MLX, dat de keuze beperkt tot zeven tokens of zeven afdelingsscores. Een vrije generatie kan dus iets anders opleveren. Zie ook <a href="https://docs.ollama.com/import">GGUF importeren</a> en <a href="https://docs.ollama.com/api/generate">de Ollama-API</a>.</p></section>'''
    html+=f'<section class="chapter"><h2>Een andere methode proberen</h2><ul class="keuzes">{keuze}</ul></section>'
    return document(titel,html,link(k))
