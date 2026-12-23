"""Maak de gedeelde installatiepagina en de MLX-handleidingen voor Terminal."""
from html import escape
from reeks_duizend import REEKS, W, ROOT
from zeven_pagina import duur, lees
from exporteer_finetuning import pagina

BRON = ROOT / 'handleiding'
KOP = 'classificatielaag'
INSTALLATIE = 'methoden/installatie.html'
INSTELLING = {
    'basis': '',
    KOP: 'q.freeze()',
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
}
INSTELLING['lora'] = '''from mlx_lm.tuner.utils import linear_to_lora_layers
q.freeze()
linear_to_lora_layers(q, 4, {"rank": 8, "scale": 20.0, "dropout": 0.0})
leertempo = 1e-4'''
INSTELLING['qlora'] = '''from mlx_lm.utils import quantize_model
q, config = quantize_model(q, config, group_size=64, bits=4)
''' + INSTELLING['lora']

def stuk(naam):
    return (BRON / (naam+'.py')).read_text().strip()


def programma(k):
    vast = lees(W/'vast.json')
    systeem, prompt = vast['instructie']
    prompt = prompt.replace('[onderwerp]\n[mailtekst]', '{bericht}')
    acties = ['mail', 'meet'] if k == 'basis' else ['mail', 'meet', 'train', 'zonder']
    hulp = '100 mails per set' if k == 'basis' else '400 mails, 50 stappen'
    opties = f'parser.add_argument("--kort", action="store_true", help="{hulp}")'
    delen = [f'''import argparse

methode = "{k}"
namen = {vast["afdelingen"]!r}
woorden = {vast["antwoorden"]!r}
systeem = """{systeem}"""
vraag = """{prompt}"""

parser = argparse.ArgumentParser()
parser.add_argument("actie", choices={acties!r})
{opties}'''.rstrip(), stuk('invoer')]
    if k=='adapterlagen':
        bron = (ROOT/'docs/qwen/vergelijk.py').read_text()
        delen.append(bron[bron.index('class Adapter'):bron.index('class Schaal')].strip())
    if k != 'basis':
        delen += [INSTELLING[k], stuk('selectie'), stuk('kop' if k==KOP else 'taal'), stuk('draai')]
    return '\n\n'.join(delen)


def commando(s):
    return '<div class="command terminal"><pre tabindex="0"><code>'+escape(s.strip(),quote=False)+'</code></pre></div>'


def installatie():
    vast = lees(W/'vast.json')
    hashes = '\n'.join(f'{vast[k]}  {k}.jsonl' for k in ('train','validatie','eindtest'))
    return r'''(
set -eu
mkdir -p "$HOME/qwen-post"
cd "$HOME/qwen-post"
echo "Werkmap: $PWD"
export PATH="$PWD/tools:$PATH"
if ! command -v uv >/dev/null; then
  curl -fsSL https://astral.sh/uv/0.11.26/install.sh -o uv-install.sh
  UV_UNMANAGED_INSTALL="$PWD/tools" sh uv-install.sh
fi
test -x .venv/bin/python || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'mlx-lm==0.32.2' 'mlx==0.33.0' \
  'transformers==5.27.1' 'huggingface-hub==2.8.0' 'numpy==2.5.5'
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json --local-dir qwen
site=https://robbertvdzon.github.io/finetunen-ai/qwen/data
for pad in zeven/train.jsonl duizend/validatie.jsonl duizend/eindtest.jsonl; do
  curl -fsSL --retry 3 "$site/$pad" -o "${pad##*/}"
done
shasum -a 256 -c <<'HASH'
''' + hashes + '''
HASH
echo "Klaar. De bestanden staan in $PWD"
ls -lh qwen/model.safetensors train.jsonl validatie.jsonl eindtest.jsonl
)'''


def link(k):
    return 'zelf-aan-de-slag.html' if k==KOP else 'methoden/zelf-'+k+'.html'


def document(titel, inhoud, pad):
    html=pagina(titel,inhoud,pad.split('/')[-1])
    html=html.replace('../meetresultaten.html','../methoden/').replace('v=qwen-route','v=praktijk3')
    html=html.replace('href="../zelf-aan-de-slag.html">Zelf aan de slag',
                      'href="../methoden/installatie.html">Zelf aan de slag')
    if pad==INSTALLATIE:
        html=html.replace('href="../methoden/installatie.html"', 'href="installatie.html" aria-current="page"')
    if pad=='methoden/index.html':
        html=html.replace('/methoden/index.html','/methoden/').replace('href="../methoden/"','href="./" aria-current="page"')
        html=html.replace('<a href="./">Vergelijk alle methoden</a>', '<a href="../">Terug naar het artikel</a>')
    if pad=='zelf-aan-de-slag.html':
        html=html.replace('/methoden/zelf-aan-de-slag.html','/zelf-aan-de-slag.html')
        html=html.replace('href="../"','href="./"').replace('href="../','href="')
        html=html.replace('href="./">Vergelijk alle methoden','href="methoden/">Vergelijk alle methoden')
    if 'class="command terminal"' in html:
        src=('../' if pad.startswith('methoden/') else '')+'kopieer.js'
        html=html.replace('</body>',f'<script src="{src}" defer></script>\n</body>')
    return "\n".join(line.rstrip() for line in html.split("\n"))


def looptijden(metingen):
    # Het tijdverschil tussen de twee opgeslagen scores is één ronde van 1.000 mails.
    ronde = {k: r['eind']['tijd'] - lees(W/k/'validatie.json')['tijd']
             for k, r in metingen.items()}
    tijden = {}
    for k, r in metingen.items():
        # meet: de validatie en eindtest, plus de nulmeting op de eindtest bij getrainde varianten.
        meet = 2 * ronde[k] + (ronde['basis'] if k != 'basis' else 0)
        totaal = meet + (r['training']['seconden'] if r['training'] else 0)
        tijden[k] = (duur(round(totaal / 5) * 5) if k == 'basis' else f'{round(totaal / 60)} min',
                     duur(round(meet / 5) * 5))
    return tijden


def kortetijd(k):
    if k == KOP:
        return '35 s'
    if k == 'basis':
        return '± 10–20 s'
    return '± 2–4 min' if k in ('volledig', 'qlora') else '± 1–3 min'


def keuzelijst(root, tijden, behalve=None):
    regels = [f'<li><a href="{root}{link(k)}">{naam}</a> · '
              f'kort {kortetijd(k)} · volledig ± {tijden[k][0]}</li>'
              for k, (naam, _) in REEKS.items() if k != behalve]
    return '<ul class="keuzes">' + ''.join(regels) + '</ul>'


def installatiepagina(tijden):
    proef = r'''cd "$HOME/qwen-post" &&
.venv/bin/mlx_lm.generate --model ./qwen --max-tokens 24 \
  --prompt "Wat is de hoofdstad van Nederland? Antwoord met één woord."'''
    titel = 'MLX en Qwen installeren op je Mac'
    html = f'''<header class="tutorial-title"><p class="eyebrow">Zelf aan de slag · eenmalige installatie</p>
    <h1>{titel}</h1>
    <p>Met één blok commando’s zet je het taalmodel, de software en de voorbeeldmails klaar. Daarna kun je alle proeven vanuit Terminal uitvoeren. Je hebt een Mac met een M-chip, een recente versie van macOS en enkele GB vrije schijfruimte nodig.</p>
    <p>Heb je de bestanden al in <code>~/qwen-post</code>? Dan kun je meteen <a href="../zelf-aan-de-slag.html">de korte proef met de classificatielaag doen</a>.</p></header>
    <section class="chapter"><h2>Hoe draait Qwen op je laptop?</h2>
    <p><strong>Qwen</strong> is het taalmodel. <a href="https://github.com/ml-explore/mlx">MLX</a> is de software van Apple die de berekeningen op je Mac uitvoert. Met <a href="https://github.com/ml-explore/mlx-lm">MLX LM</a> kun je een taalmodel laden, tekst laten genereren en het model bijtrainen.</p>
    <p>In deze handleidingen start je het programma vanaf de commandline. Het laadt Qwen uit een lokale map, voert je opdracht uit en toont het resultaat in Terminal. Daarna stopt het programma. MLX LM kan ook een <a href="https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md">REST-API</a> aanbieden. Voor deze proeven heb je die niet nodig.</p></section>
    <section class="chapter"><h2>1. Installeer de software en download de bestanden</h2>
    <p>Open Terminal. Je kunt in elke map beginnen. Het blok maakt zelf <strong><code>~/qwen-post</code></strong> aan in je thuismap. Door de haakjes rond het blok kom je na afloop terug in de map waar je begon. Die mag dus nog leeg zijn.</p>
    <ul>
      <li><strong>uv en Python 3.12.</strong> Als <a href="https://docs.astral.sh/uv/">uv</a> ontbreekt, komt het in <code>tools/</code>. Het maakt een aparte Python-omgeving in <code>.venv/</code>.</li>
      <li><strong>Python-pakketten.</strong> MLX, MLX LM en NumPy doen het rekenwerk. Transformers en Hugging Face Hub helpen bij het inlezen van tekst en het ophalen van het model.</li>
      <li><strong>Qwen2.5 0,5B Instruct.</strong> De gewichten, instellingen en tokenizer komen van Hugging Face en staan in <code>qwen/</code>. Het model is ongeveer 1 GB groot.</li>
      <li><strong>Voorbeeldmails.</strong> Van deze site komen <code>train.jsonl</code> (20.000 mails), <code>validatie.jsonl</code> (1.000) en <code>eindtest.jsonl</code> (1.000). Iedere regel bevat een mail en de gewenste afdeling.</li>
    </ul>
    <p>Kopieer het hele blok, plak het in Terminal en druk op Enter. Dit werkt in zsh en Bash. Het blok start nog geen training.</p>
    {commando(installatie())}
    <p>Als de drie databestanden kloppen, zie je drie keer <code>OK</code>. Daarna toont Terminal het volledige pad en de bestandsgroottes. Met <code>open ~/qwen-post</code> open je de map in Finder.</p></section>
    <section class="chapter"><h2>2. Stel Qwen een vraag</h2>
    <p>Met dit commando controleer je of MLX LM het model kan laden. Zodra er een antwoord in Terminal staat, kun je verder.</p>
    {commando(proef)}</section>
    <section class="chapter"><h2>3. Kies een proef</h2>
    <p>Begin bijvoorbeeld met <a href="../zelf-aan-de-slag.html">de classificatielaag in 50 stappen</a>. Je ziet meteen hoe je dezelfde mail vóór en na het trainen laat beoordelen. Het volledige script staat op de pagina van elke proef.</p>
    <p>Elke methode heeft een korte en een volledige proef. Met <code>--kort</code> gebruiken alle scripts dezelfde steekproef. De tijden zijn grove schattingen op basis van de volledige proeven, inclusief de vergelijking na het trainen. De korte proef met de classificatielaag duurde 35 seconden.</p>
    {keuzelijst('../', tijden)}</section>'''
    return document(titel, html, INSTALLATIE)


def maak_script(k):
    return f'''(
set -eu
cd "$HOME/qwen-post"
cat > {k}.py <<'PY'
{programma(k)}
PY
echo "Opgeslagen in $PWD/{k}.py"
)'''


def uitvoeren(k, *acties, kort=False):
    script = f'.venv/bin/python -u {k}.py' + (' --kort' if kort else '')
    regels = ['(', 'set -eu', 'cd "$HOME/qwen-post"']
    for actie in acties:
        voor = 'caffeinate -i ' if actie == 'train' else ''
        regels.append(f'{voor}{script} {actie}')
    return commando('\n'.join([*regels, ')']))


def mailvoorbeeld(k, kort=False):
    return uitvoeren(k, '''mail \\
  "Afspraak verzetten" \\
  "Kan mijn afspraak van dinsdag naar maandag?"''', kort=kort)


def genereren(k):
    if k in (KOP, 'adapterlagen'):
        reden = (
            'Na blok 24 slaat het mailfilter de gewone taaluitgang over. De classificatielaag gebruikt '
            '1.792 waarden per mail om zeven afdelingsscores te berekenen. '
            '<code>mlx_lm.generate</code> zou de gewone taaluitgang van Qwen gebruiken en de '
            'getrainde laag overslaan. Dat geldt voor de korte én de volledige proef.'
            if k == KOP else
            'Na elk van de laatste vier blokken voert ons script een extra berekening uit. '
            'De standaardversie van Qwen in MLX LM bevat die lagen niet. Ook met '
            '<code>--adapter-path</code> kan MLX LM deze extra berekeningen niet toevoegen.'
        )
        return f'''<section class="chapter"><h2>Waarom werkt <code>mlx_lm.generate</code> hier niet?</h2>
        <p>{reden}</p>
        <p>Gebruik voor een eigen mail het commando met <code>{k}.py mail</code> hierboven. Het laadt je bewaarde gewichten en toont de keuze vóór en na training.</p></section>'''

    html = '''<section class="chapter"><h2>Een mail beoordelen met <code>mlx_lm.generate</code></h2>
    <p>Je kunt Qwen ook rechtstreeks vanuit Terminal één antwoordtoken laten genereren. Het script uit de vorige stappen vergelijkt alleen de zeven toegestane antwoorden. Bij <code>mlx_lm.generate</code> kan Qwen uit zijn hele woordenschat kiezen. Gebruik voor de cijfers uit het artikel daarom de opdracht <code>meet</code>.</p>'''
    model = './qwen'
    if k != 'basis':
        if k in ('lora', 'qlora'):
            instellingen = '{"fine_tune_type":"lora","num_layers":4,"lora_parameters":{"rank":8,"scale":20.0,"dropout":0.0}}'
            uitleg = 'MLX LM voegt de kleine matrices toe aan de laatste vier blokken. De instellingen hieronder horen bij de training uit deze handleiding.'
        else:
            instellingen = '{"fine_tune_type":"full"}'
            uitleg = ('MLX LM leest met <code>full</code> vervangende gewichten voor bestaande onderdelen van Qwen. '
                      'Alleen de gewichten die in het bestand staan worden vervangen. De rest blijft gelijk.')
        html += f'''<h3>Eenmalig na de training</h3>
        <p>{uitleg} Voer dit blok uit na de korte of de volledige training. Het maakt in elke beschikbare resultaatmap een map <code>mlx</code> met de instellingen en een verwijzing naar je beste gewichten. Herhaal dit als je later de andere variant traint. Je hoeft niets opnieuw te trainen. De oorspronkelijke bestanden blijven intact.</p>'''
        voorbereiding = f'''(
set -eu
cd "$HOME/qwen-post"
test -f {k}-kort/beste.safetensors || test -f {k}/beste.safetensors || {{ echo "Train eerst deze methode."; exit 1; }}
for map in {k}-kort {k}; do
  test -f "$map/beste.safetensors" || continue
  mkdir -p "$map/mlx"
  if [ ! -L "$map/mlx/adapters.safetensors" ]; then
    ln -s ../beste.safetensors "$map/mlx/adapters.safetensors"
  fi
  cat > "$map/mlx/adapter_config.json" <<'JSON'
{instellingen}
JSON
  echo "Klaar: $map/mlx"
done
)'''
        html += commando(voorbereiding)
        if k == 'qlora':
            model = './qwen-4bit'
            html += '''<p>Maak ook eenmalig dezelfde compacte basis als bij de training. Elke groep van 64 gewichten gebruikt 4 bits per gewicht en gedeelde schaalgegevens. De oorspronkelijke map <code>qwen</code> blijft staan.</p>'''
            html += commando(r'''cd "$HOME/qwen-post" &&
.venv/bin/mlx_lm.convert --hf-path ./qwen --mlx-path ./qwen-4bit \
  -q --q-bits 4 --q-group-size 64''')
        html += f'''<h3>Gebruik de getrainde versie</h3>
        <p>Het argument <code>--adapter-path</code> wijst naar de map <code>mlx</code> van de gekozen proef. Voor de oorspronkelijke Qwen gebruik je alleen <code>--model ./qwen</code> en laat je <code>--adapter-path</code> weg.</p>'''
        model += ' \\\n  --adapter-path ./' + k + '/mlx'
    systeem, prompt = lees(W/'vast.json')['instructie']
    prompt = prompt.replace('[onderwerp]\n[mailtekst]', 'Afspraak verzetten\nKan mijn afspraak van dinsdag naar maandag?')
    html += '''<p>Pas de twee regels onder <code>Klantmail:</code> aan om een andere mail te proberen. Het gewenste antwoord is hier <code>planning</code>.</p>'''
    opdracht = rf'''cd "$HOME/qwen-post" &&
.venv/bin/mlx_lm.generate --model {model} \
  --temp 0 --max-tokens 1 --verbose false \
  --system-prompt '{systeem}' \
  --prefill-response 'Trefwoord:' \
  --prompt '{prompt}' '''.rstrip()
    if k != 'basis':
        html += '<h3>Na de korte proef</h3>' + commando(opdracht.replace(f'./{k}/mlx', f'./{k}-kort/mlx'))
        html += '<h3>Na de volledige proef</h3>'
    html += commando(opdracht)
    return html + '</section>'


def korte_proef(k, totaal):
    kop = k == KOP
    tijd = '35 s (gemeten)' if kop else kortetijd(k) + ' (geschat)'
    uitleg = ('Voordat de training begint, leest Qwen de mails en vat het script elke mail samen in 1.792 getallen. Dat kost de meeste tijd. ' if kop else '')
    start = ('de nieuw aangemaakte classificatielaag met willekeurige gewichten' if kop else 'de versie vóór de eerste aanpassing')

    return f'''<section class="chapter"><h2>2. Probeer het in 50 stappen</h2>
    <p>{uitleg}Met <code>--kort</code> nemen we een kleinere steekproef uit elk bestand. Bij herhaling krijg je dezelfde mails.</p>
    <div class="table-frame results"><table>
      <thead><tr><th scope="col">Wat vergelijken we?</th><th scope="col">Korte proef</th><th scope="col">Volledige proef</th></tr></thead>
      <tbody>
        <tr><th scope="row">Totale duur</th><td>{tijd}</td><td>± {totaal} (geschat)</td></tr>
        <tr><th scope="row">Trainingsmails</th><td>400</td><td>20.000</td></tr>
        <tr><th scope="row">Trainingsstappen</th><td>50</td><td>Minimaal 2.500</td></tr>
        <tr><th scope="row">Validatie</th><td>100 mails per 10 stappen</td><td>1.000 mails per 100 stappen</td></tr>
        <tr><th scope="row">Eindtest</th><td>100 mails</td><td>1.000 mails</td></tr>
      </tbody>
    </table></div>
    <p>Bij elke stap past het programma de trainbare gewichten aan op basis van acht mails. Na 50 stappen zijn alle 400 mails één keer aan bod gekomen. We bewaren de eerste versie met de hoogste validatiescore.</p>
    <p>De totale duur omvat beide commando’s op de laptop uit het artikel. Het commando <code>train</code> start de training. Daarna vergelijkt <code>meet</code> de beste versie met de oorspronkelijke Qwen op dezelfde 100 eindtestmails. De resultaten komen in <code>~/qwen-post/{k}-kort/</code>.</p>
    {uitvoeren(k, 'train', 'meet', kort=True)}
    <h3>Wat zie je in Terminal?</h3>
    <p>Bij <code>Stap 0</code> zie je de validatiescore van {start}. Bij <code>Zonder training</code> zie je de score van Qwen met zijn eigen taaluitgang. Vergelijk die regel met <code>Met training</code>. Beide aantallen gaan over dezelfde 100 eindtestmails.</p>
    <p>De kleine proef is bedoeld om de stappen te leren kennen. Het percentage kan flink verschillen van de uitkomst op de volledige dataset.</p></section>
    <section class="chapter"><h2>3. Laat je eigen mail beoordelen</h2>
    <p>Reken op enkele seconden per aanroep, inclusief het laden van Qwen. De eerste tekst is het onderwerp, de tweede is de mail. Vervang ze gerust. Het programma toont de afdeling die Qwen kiest en daarna de keuze van de getrainde versie. Voor deze mail is <code>planning</code> het gewenste antwoord.</p>
    {mailvoorbeeld(k, kort=True)}
    <p>Je kunt dit zo vaak herhalen als je wilt. Elke keer laadt het programma de bewaarde gewichten uit <code>~/qwen-post/{k}-kort/</code>. Er wordt niets opnieuw getraind.</p></section>'''


def doe_het_zelf(k, r, tijden):
    basis, kop = k == 'basis', k == KOP
    totaal, meet = tijden[k]
    root = '' if kop else '../'
    titel = 'Zelf een classificatielaag trainen' if kop else ('De nulmeting uitvoeren' if basis else r['naam']+' zelf proberen')
    if kop:
        intro = ('Laat Qwen een mail lezen en train een extra laag die uit zeven afdelingen kiest. '
                 'Qwen zelf blijft ongewijzigd. Begin met een korte proef van 50 stappen of ga na stap 1 '
                 'meteen naar stap 4 voor de volledige training.')
    elif basis:
        intro = 'Probeer het oorspronkelijke model op één mail en meet daarna hoe vaak het de juiste afdeling kiest.'
    else:
        intro = 'Probeer het eerst met 400 mails of ga na stap 1 direct naar stap 4. Train daar met 20.000 mails en laat het script de beste versie kiezen op 1.000 validatiemails. Vergelijk die met Qwen op 1.000 eindtestmails.'
    tijd = f'Korte proef {kortetijd(k)} · Volledig ± {totaal}'
    html = f'''<header class="tutorial-title"><p class="eyebrow">Terminal · Mac met Apple Silicon · {tijd}</p>
    <h1>{titel}</h1><p>{intro}</p>
    <p>De eerste keer? <a href="{root}{INSTALLATIE}">Installeer MLX en download Qwen en de mails</a>. Als je <code>~/qwen-post</code> al hebt ingericht, kun je direct beginnen.</p>
    <p><a href="{root}methoden/reeks-{k}.html">Uitleg en meetresultaten voor deze proef</a></p></header>
    <section class="chapter"><h2>1. Sla het script op</h2>
    <p>Plak dit hele blok in Terminal. Je schrijft hiermee <code>~/qwen-post/{k}.py</code>. Bestaat dat script al, dan vervang je het. Je opgeslagen resultaten blijven staan. Je hoeft de code maar één keer te kopiëren.</p>
    {commando(maak_script(k))}</section>'''
    if basis:
        html += f'''<section class="chapter"><h2>2. Probeer één mail</h2>
        <p>Reken op enkele seconden voor het laden van Qwen en het beoordelen van de mail. Het programma kiest uit zeven antwoorden en toont de afdeling in Terminal. Probeer daarna ook een eigen mail.</p>
        {mailvoorbeeld(k)}</section>
        <section class="chapter"><h2>3. Doe een korte nulmeting</h2>
        <p>Met <code>--kort</code> gebruik je dezelfde 100 validatiemails en 100 eindtestmails als bij de korte trainingen. Reken op {kortetijd(k)}.</p>
        {uitvoeren(k, 'meet', kort=True)}</section>
        <section class="chapter"><h2>4. Voer de volledige nulmeting uit</h2>
        <p>Reken op ongeveer {meet} voor de twee metingen samen. Het script telt de juiste antwoorden voor de validatieset en de eindtest afzonderlijk. Het gebruikt geen trainingsmails.</p>
        {uitvoeren(k, 'meet')}
        <p>In de proef waren 285 van de 1.000 validatiemails en 279 van de 1.000 eindtestmails goed ingedeeld.</p></section>'''
    else:
        html += korte_proef(k, totaal)
        html += f'''<section class="chapter"><h2>4. Optioneel · Train met alle 20.000 mails</h2>
        <p>Op de laptop uit het artikel duurde de training <strong>{duur(r["training"]["seconden"])}</strong>. Reken inclusief de vergelijking op ongeveer <strong>{totaal}</strong>.</p>
        <p>Deze training begint opnieuw met de oorspronkelijke Qwen. Je korte proef blijft apart bewaard. De voortgang verschijnt in Terminal. Het commando <code>caffeinate</code> houdt de Mac wakker zolang de training loopt.</p>
        <p>Na elke 100 stappen controleren we de score op 1.000 validatiemails. Na minimaal 2.500 stappen stopt de training zodra vijf controles achter elkaar geen verbetering opleveren. De bovengrens is 50.000 stappen.</p>
        {uitvoeren(k, 'train', 'meet')}
        <p>Het script laadt de beste versie en vergelijkt die met het basismodel op 1.000 eindtestmails. In het artikel gingen er <strong>279 zonder en {r["eind"]["goed"]} met training</strong> naar de juiste afdeling. Door afronding en verschillen tussen computers kan je resultaat afwijken.</p>
        <h3>Probeer een eigen mail met de volledige versie</h3>
        <p>Reken op enkele seconden per aanroep. Vervang het onderwerp en de tekst tussen de aanhalingstekens. Het programma toont beide keuzes in Terminal.</p>
        {mailvoorbeeld(k)}</section>'''
        kort = (' Bewaar in beide mappen ook <code>normalisatie.safetensors</code>. Dat bestand bevat de schaal per kenmerk.' if kop else '')
        html += f'''<section class="chapter"><h2>Je resultaten opnieuw gebruiken</h2>
        <p>In <code>~/qwen-post/{k}-kort/</code> of <code>~/qwen-post/{k}/</code> staan de gekozen gewichten in <code>beste.safetensors</code> en de validatiescore in <code>validatie.txt</code>.{kort} De originele modelmap <code>qwen/</code> blijft intact.</p>
        <p>De opdracht <code>train</code> stopt als de resultaatmap al bestaat. Geef die map alleen een andere naam als je bewust opnieuw wilt trainen. Met <code>meet</code> kun je de vergelijking herhalen zonder training.</p>'''
        html += '<h3>Korte proef</h3><p>Reken op ongeveer 10 tot 20 seconden.</p>' + uitvoeren(k, 'meet', kort=True) + '<h3>Volledige proef</h3>'
        html += f'<p>De vergelijking zonder opnieuw te trainen duurt naar schatting {meet}.</p>'
        html += uitvoeren(k, 'meet') + '</section>'
    html += genereren(k)
    html += f'<section class="chapter"><h2>Een andere methode proberen</h2>{keuzelijst(root, tijden, k)}</section>'
    return document(titel, html, link(k))
