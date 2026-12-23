"""Maak de gedeelde installatiepagina en de MLX-handleidingen voor Terminal."""
from html import escape
from reeks_duizend import REEKS, W, ROOT
from zeven_pagina import lees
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


def menutekst(k, tijd):
    regels = [f"Qwen2.5 0,5B Instruct — {REEKS[k][0]}", "", "1. Probeer Qwen zonder finetuning"]
    if k != 'basis':
        regels += [f"2. Start korte training ({kortetijd(k)})",
                   f"3. Start volledige training (± {tijd})",
                   "4. Probeer Qwen met korte training",
                   "5. Probeer Qwen met volledige training"]
    return "\n".join(regels + ["0. Afsluiten"])


def programma(k, tijd):
    vast = lees(W/'vast.json')
    systeem, prompt = vast['instructie']
    prompt = prompt.replace('[onderwerp]\n[mailtekst]', '{bericht}')
    acties = ['mail', 'meet', 'basis-mail']
    if k != 'basis':
        acties += ['train', 'zonder', 'getrainde-mail']
    hulp = '100 mails per set' if k == 'basis' else '400 mails, 50 stappen'
    opties = f'parser.add_argument("--kort", action="store_true", help="{hulp}")'
    delen = [f'''import argparse

methode = "{k}"
namen = {vast["afdelingen"]!r}
woorden = {vast["antwoorden"]!r}
systeem = """{systeem}"""
vraag = """{prompt}"""

keuzelijst = """{menutekst(k, tijd)}"""
{stuk('menu')}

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
        if 'kopieer-mail' in html:
            html=html.replace('v=praktijk3', 'v=praktijk4')
            src+='?v=mail'
        html=html.replace('</body>',f'<script src="{src}" defer></script>\n</body>')
    return "\n".join(line.rstrip() for line in html.split("\n"))


def looptijden(metingen):
    return {k: str(round(r['training']['seconden'] / 60)) + ' min' if r['training'] else ''
            for k, r in metingen.items()}


def kortetijd(k):
    if k == KOP:
        return '35 s'
    return '± 2–4 min' if k in ('volledig', 'qlora') else '± 1–3 min'


def keuzelijst(root, tijden, behalve=None):
    regels = []
    for k, (naam, _) in REEKS.items():
        if k == 'basis':
            doel = '#start-menu' if behalve == k else root + link(k)
            regels.append(f'<li><a href="{doel}">Qwen zonder finetuning proberen</a></li>')
        elif k != behalve:
            tijd = f'kort {kortetijd(k)} · volledig ± {tijden[k]}'
            regels.append(f'<li><a href="{root}{link(k)}">{naam}</a> · {tijd}</li>')
    return '<ul class="keuzes">' + ''.join(regels) + '</ul>'


def installatiepagina(tijden):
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
    <section class="chapter"><h2>2. Kies een proef</h2>
    <p>Begin bijvoorbeeld met <a href="../zelf-aan-de-slag.html">de classificatielaag in 50 stappen</a>. Je ziet meteen hoe je dezelfde mail vóór en na het trainen laat beoordelen. Het volledige script staat op de pagina van elke proef.</p>
    <p>Kopieer bij de gekozen methode het script en start het menu. Kies 1 om een mail in te voeren. Bij de trainingsmethoden start je met 2 de korte training en probeer je met 4 dezelfde mail opnieuw. De tijden zijn schattingen voor de laptop uit het artikel. De 35 seconden voor de classificatielaag zijn gemeten inclusief de toenmalige eindtest.</p>
    {keuzelijst('../', tijden)}</section>'''
    return document(titel, html, INSTALLATIE)


def maak_script(k, tijd):
    return f'''(
set -eu
cd "$HOME/qwen-post"
cat > {k}.py <<'PY'
{programma(k, tijd)}
PY
echo "Opgeslagen in $PWD/{k}.py"
)'''


# Eén regel per mail, gecontroleerd via het menu zonder apart onderwerp.
# Mail, oorspronkelijke keuze, juiste afdeling, ook met de korte training gecontroleerd.
VOORBEELDEN = {
    'classificatielaag': (
        'Repareren jullie ook inbouwovens van andere merken?',
        'Nazorg', 'Inlichtingen', True),
    'laatste-lagen': (
        'Ik wil de droger door jullie laten herstellen. Er is nog geen afspraak gemaakt.',
        'Planning', 'Nieuwe reparaties', True),
    'adapterlagen': (
        'Kan ik een kopie van mijn factuur krijgen en mijn afspraak van dinsdag verzetten?',
        'Nazorg', 'Klantenservice', False),
    'lora': (
        'Ik heb vorige week een deurrubber besteld. Wanneer wordt het bezorgd?',
        'Planning', 'Onderdelen', True),
    'bitfit': (
        'Ik ben morgen onverwacht weg. Kunnen jullie de afspraak van morgen annuleren?',
        'Nazorg', 'Planning', False),
    'qlora': (
        'De monteur heeft een uur gewerkt, maar op de factuur staan drie uren. Klopt dat?',
        'Nazorg', 'Facturatie', False),
    'volledig': (
        'Kunt u mij een kopie van de factuur voor de reparatie van mijn droger sturen?',
        'Klantenservice', 'Facturatie', False),
}


def voorbeeld(k, menu=False):
    mail, voor, na, kort = VOORBEELDEN[k]
    uitleg = ('Ook na de korte training koos het filter voor dezelfde afdeling.' if kort else
              'Dit voorbeeld is alleen met de volledige training gecontroleerd.')
    instructie = ''
    if menu:
        instructie = '<p>Kies <strong>1</strong> in het menu. Plak de tekst bij <code>E-mail:</code> en druk op Enter.</p>'
    kop = 'Probeer deze mail' if menu else 'Een mail vóór en na de training'
    return f'''<h3>{kop}</h3>{instructie}
    <div class="voorbeeldbrief{' kopieer-mail' if menu else ''}"><blockquote>{escape(mail)}</blockquote></div>
    <p>Zonder training koos Qwen <strong>{voor}</strong>. Na de volledige training ging de mail naar de juiste afdeling, <strong>{na}</strong>. {uitleg}</p>'''


def doe_het_zelf(k, r, tijden):
    basis = k == 'basis'
    root = '' if k == KOP else '../'
    tijd = tijden[k]
    titel = 'Zelf een classificatielaag trainen' if k == KOP else ('Qwen zonder finetuning proberen' if basis else r['naam']+' zelf proberen')
    intro = ('Typ een mail en kijk welke afdeling Qwen kiest.' if basis else
             'Probeer dezelfde mail vóór en na het trainen. Je hebt hiervoor alleen het menu in Terminal nodig.')
    start = f'''cd "$HOME/qwen-post" &&
.venv/bin/python {k}.py'''
    html = f'''<header class="tutorial-title"><p class="eyebrow">Terminal · Mac met Apple Silicon</p>
    <h1>{titel}</h1><p>{intro}</p>
    <p>De eerste keer? <a href="{root}{INSTALLATIE}">Installeer MLX en download Qwen en de mails</a>. Staat alles al in <code>~/qwen-post</code>? Dan kun je meteen beginnen.</p>
    <p><a href="{root}methoden/reeks-{k}.html">Uitleg en meetresultaten voor deze proef</a></p></header>
    <section class="chapter"><h2>1. Sla het script op</h2>
    <p>Kopieer het hele blok en plak het in Terminal. Dit maakt of vervangt <code>~/qwen-post/{k}.py</code>. Eerder getrainde gewichten blijven bewaard. Deze stap hoef je maar één keer te doen.</p>
    {commando(maak_script(k, tijd))}</section>
    <section class="chapter"><h2 id="start-menu">2. Start het menu</h2>
    {commando(start)}
    <p>In Terminal verschijnt dit menu.</p>
    <pre style="white-space:pre-wrap"><code>{escape(menutekst(k, tijd))}</code></pre>'''
    if basis:
        html += '<p>Kies <strong>1</strong> en druk op Enter. Typ bijvoorbeeld <em>Kan mijn afspraak van dinsdag naar maandag?</em> en druk opnieuw op Enter. Na enkele seconden zie je de gekozen afdeling. Daarna verschijnt het menu weer.</p>'
    else:
        html += voorbeeld(k, menu=True)
        html += '''<h3>Een training starten</h3>
        <p>Kies <strong>2</strong> voor de korte training of <strong>3</strong> voor de volledige training. Zodra het menu terugkomt, kies je <strong>4</strong> (kort) of <strong>5</strong> (volledig) en plak je dezelfde mail opnieuw.</p>
        <p>Beide trainingen beginnen bij het oorspronkelijke model. De korte proef gebruikt 400 mails in 50 stappen, de volledige proef 20.000 mails in minstens 2.500 stappen. Tijdens het trainen zie je de validatiescore. Het menu voert geen eindtest uit.</p>'''
    html += '''<p>Met <strong>0</strong> sluit je af. Om later verder te gaan hoef je alleen het menu opnieuw te starten.</p></section>
    <section class="chapter"><h2>Hoe start het script Qwen?</h2>
    <p>Na je keuze start het script een apart Python-proces. Met <code>load("qwen", return_config=True)</code> leest MLX LM het model en de tokenizer uit de lokale map <code>qwen</code>. Het script combineert je mail met de instructie van de reparatiedienst. Qwen hoeft dus niet op de achtergrond te draaien.</p>'''
    if not basis:
        extra = (' Het script laadt ook <code>normalisatie.safetensors</code> om de invoer voor de classificatielaag op dezelfde schaal te brengen als tijdens de training.' if k == KOP else '')
        html += f'''<p>De training bewaart de versie met de hoogste validatiescore in <code>beste.safetensors</code>. Bij keuze 4 laadt het script die gewichten uit <code>{k}-kort/</code>, bij keuze 5 uit <code>{k}/</code>.{extra} Bij keuze 1 gebruikt het alleen de oorspronkelijke Qwen.</p>'''
    html += '</section>'
    html += f'<section class="chapter"><h2>Een andere methode proberen</h2>{keuzelijst(root, tijden, k)}</section>'
    return document(titel, html, link(k))
