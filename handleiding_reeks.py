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
    opties = 'parser.add_argument("--kort", action="store_true", help="400 mails, 50 stappen")' if k == KOP else ''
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


def keuzelijst(root, tijden, behalve=None):
    regels = [f'<li><a href="{root}{link(k)}">{naam}</a> · '
              f'{"35 s kort / " if k == KOP else ""}± {tijden[k][0]}</li>'
              for k, (naam, _) in REEKS.items() if k != behalve]
    return '<ul class="keuzes">' + ''.join(regels) + '</ul>'


def installatiepagina(tijden):
    proef = r'''cd "$HOME/qwen-post" &&
.venv/bin/mlx_lm.generate --model ./qwen --max-tokens 24 \
  --prompt "Wat is de hoofdstad van Nederland? Antwoord met één woord."'''
    titel = 'MLX en Qwen installeren op je Mac'
    html = f'''<header class="tutorial-title"><p class="eyebrow">Zelf aan de slag · eenmalige installatie</p>
    <h1>{titel}</h1>
    <p>Met één blok commando’s zet je het taalmodel, de software en de voorbeeldmails klaar. Daarna kun je alle acht proeven vanuit Terminal uitvoeren. Je hebt een Mac met een M-chip, een recente versie van macOS en enkele GB vrije schijfruimte nodig.</p>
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
    <p>De tijden zijn schattingen voor de laptop uit het artikel, inclusief de vergelijking na het trainen. De korte proef met de classificatielaag duurde 35 seconden.</p>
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


def korte_proef(totaal):
    return f'''<section class="chapter"><h2>2. Probeer het in 50 stappen</h2>
    <p>Voordat de training begint, leest Qwen de mails en vat het script elke mail samen in 1.792 getallen. Dat kost de meeste tijd. Met <code>--kort</code> nemen we daarom ook een kleinere steekproef uit elk bestand. Bij herhaling krijg je dezelfde mails.</p>
    <div class="table-frame results"><table>
      <thead><tr><th scope="col">Wat vergelijken we?</th><th scope="col">Korte proef</th><th scope="col">Volledige proef</th></tr></thead>
      <tbody>
        <tr><th scope="row">Totale duur</th><td>35 s (gemeten)</td><td>± {totaal} (geschat)</td></tr>
        <tr><th scope="row">Trainingsmails</th><td>400</td><td>20.000</td></tr>
        <tr><th scope="row">Trainingsstappen</th><td>50</td><td>Minimaal 2.500</td></tr>
        <tr><th scope="row">Validatie</th><td>100 mails per 10 stappen</td><td>1.000 mails per 100 stappen</td></tr>
        <tr><th scope="row">Eindtest</th><td>100 mails</td><td>1.000 mails</td></tr>
      </tbody>
    </table></div>
    <p>Bij elke stap past het programma de gewichten van de classificatielaag aan op basis van acht mails. Na 50 stappen zijn alle 400 mails één keer aan bod gekomen. We bewaren de eerste versie met de hoogste validatiescore.</p>
    <p>De totale duur omvat beide commando’s op de laptop uit het artikel. Het commando <code>train</code> traint de laag. Daarna vergelijkt <code>meet</code> de beste versie met de oorspronkelijke Qwen op dezelfde 100 eindtestmails. De resultaten komen in <code>~/qwen-post/classificatielaag-kort/</code>.</p>
    {uitvoeren(KOP, 'train', 'meet', kort=True)}
    <h3>Wat zie je in Terminal?</h3>
    <p>Bij <code>Stap 0</code> zie je de score van de nieuw aangemaakte classificatielaag met willekeurige gewichten. Pas bij <code>Zonder training</code> zie je de score van Qwen met zijn eigen taaluitgang. Vergelijk die regel met <code>Met training</code>. Beide aantallen gaan over dezelfde 100 eindtestmails.</p>
    <p>De kleine proef is bedoeld om de stappen te leren kennen. Het percentage kan flink verschillen van de uitkomst op de volledige dataset.</p></section>
    <section class="chapter"><h2>3. Laat je eigen mail beoordelen</h2>
    <p>Reken op enkele seconden per aanroep, inclusief het laden van Qwen. De eerste tekst is het onderwerp, de tweede is de mail. Vervang ze gerust. Het programma toont de afdeling die Qwen kiest en daarna de keuze van je getrainde laag. Voor deze mail is <code>planning</code> het gewenste antwoord.</p>
    {mailvoorbeeld(KOP, kort=True)}
    <p>Je kunt dit zo vaak herhalen als je wilt. Elke keer laadt het programma de bewaarde laag uit <code>~/qwen-post/classificatielaag-kort/</code>. Er wordt niets opnieuw getraind.</p></section>'''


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
        intro = 'Train met 20.000 mails en laat het script de beste versie kiezen op 1.000 validatiemails. Vergelijk die met Qwen op 1.000 eindtestmails.'
    tijd = f'Korte proef 35 s · Volledig ± {totaal}' if kop else f'Geschatte duur ± {totaal}'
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
        <section class="chapter"><h2>3. Voer de nulmeting uit</h2>
        <p>Reken op ongeveer {meet} voor de twee metingen samen. Het script telt de juiste antwoorden voor de validatieset en de eindtest afzonderlijk. Het gebruikt geen trainingsmails.</p>
        {uitvoeren(k, 'meet')}
        <p>In de proef waren 285 van de 1.000 validatiemails en 279 van de 1.000 eindtestmails goed ingedeeld.</p></section>'''
    else:
        if kop:
            html += korte_proef(totaal)
        vervolg = ('Deze training begint met een nieuwe laag. Je korte proef blijft apart bewaard.' if kop else
                   'Het kan een paar minuten duren voor je de eerste score ziet.')
        nummer = 4 if kop else 2
        html += f'''<section class="chapter"><h2>{nummer}. {'Optioneel · ' if kop else ''}Train met alle 20.000 mails</h2>
        <p>Op de laptop uit het artikel duurde de training <strong>{duur(r["training"]["seconden"])}</strong>. Reken inclusief de vergelijking op ongeveer <strong>{totaal}</strong>.</p>
        <p>{vervolg} De voortgang verschijnt in Terminal. Het commando <code>caffeinate</code> houdt de Mac wakker zolang de training loopt.</p>
        <p>Na elke 100 stappen controleren we de score op 1.000 validatiemails. Na minimaal 2.500 stappen stopt de training zodra vijf controles achter elkaar geen verbetering opleveren. De bovengrens is 50.000 stappen.</p>
        {uitvoeren(k, 'train', 'meet')}
        <p>Het script laadt de beste versie en vergelijkt die met het basismodel op 1.000 eindtestmails. In het artikel gingen er <strong>279 zonder en {r["eind"]["goed"]} met training</strong> naar de juiste afdeling. Door afronding en verschillen tussen computers kan je resultaat afwijken.</p>
        <h3>Probeer een eigen mail met de volledige versie</h3>
        <p>Reken op enkele seconden per aanroep. Vervang het onderwerp en de tekst tussen de aanhalingstekens. Het programma toont beide keuzes in Terminal.</p>
        {mailvoorbeeld(k)}</section>'''
        kort = (' De korte proef staat apart in <code>~/qwen-post/classificatielaag-kort/</code>. '
                'Bewaar in beide mappen ook <code>normalisatie.safetensors</code>. Dat bestand bevat de schaal per kenmerk.' if kop else '')
        html += f'''<section class="chapter"><h2>Je resultaten opnieuw gebruiken</h2>
        <p>In <code>~/qwen-post/{k}/</code> staan de gekozen gewichten in <code>beste.safetensors</code> en de validatiescore in <code>validatie.txt</code>.{kort} De originele modelmap <code>qwen/</code> blijft intact.</p>
        <p>De opdracht <code>train</code> stopt als de resultaatmap al bestaat. Geef die map alleen een andere naam als je bewust opnieuw wilt trainen. Met <code>meet</code> kun je de vergelijking herhalen zonder training.</p>'''
        if kop:
            html += '<h3>Korte proef</h3><p>Reken op ongeveer 10 tot 15 seconden.</p>' + uitvoeren(k, 'meet', kort=True) + '<h3>Volledige proef</h3>'
        html += f'<p>De vergelijking zonder opnieuw te trainen duurt naar schatting {meet}.</p>'
        html += uitvoeren(k, 'meet') + '</section>'
    html += f'<section class="chapter"><h2>Een andere methode proberen</h2>{keuzelijst(root, tijden, k)}</section>'
    return document(titel, html, link(k))
