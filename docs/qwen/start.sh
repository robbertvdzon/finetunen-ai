#!/bin/bash
# Voer vanuit een nieuwe werkmap uit met /bin/bash start.sh
set -euo pipefail
trap 'echo "Gestopt bij regel $LINENO. Lees de melding hierboven. Je bestanden blijven in $PWD." >&2' ERR
stop() { echo "$1" >&2; exit 1; }
[[ $(uname -sm) == 'Darwin arm64' ]] || stop "Gebruik Terminal op een Mac met Apple Silicon, zonder Rosetta."
export OLLAMA_HOST=127.0.0.1:11434
command -v ollama >/dev/null || export PATH="/Applications/Ollama.app/Contents/Resources:$PATH"
command -v ollama >/dev/null || stop "Open Ollama en installeer de opdracht ollama via de app."
curl -fsS --max-time 5 http://127.0.0.1:11434/api/version >/dev/null || stop "Open de Ollama-app en probeer het opnieuw."
for item in .venv basis adapter afgestemd llama.cpp oefendata router.py prompt.txt *.gguf *.jsonl; do
  [[ ! -e "$item" ]] || stop "Gebruik een nieuwe map. Hier staat al $item."
done
echo "Werkmap $PWD"
echo "1/5 · Python en de trainingssoftware installeren"
download() { curl --fail --silent --show-error --location --retry 3 "$1" -o "$2"; }
if ! command -v uv >/dev/null; then
  download https://astral.sh/uv/0.11.26/install.sh uv-install.sh
  UV_UNMANAGED_INSTALL="$PWD/.tools" /bin/sh uv-install.sh
  export PATH="$PWD/.tools:$PATH"
fi
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --only-binary :all: 'mlx-lm==0.32.2' 'mlx==0.33.0' 'transformers==5.27.1' \
  'torch==2.10.0' 'sentencepiece==0.2.3' 'protobuf==7.37.1' 'huggingface-hub==2.8.0' requests

echo "2/5 · Voorbeeldmails en Qwen downloaden"
site=https://robbertvdzon.github.io/reparatiedienst-ai/qwen
for pad in router.py prompt.txt data/train.jsonl data/validatie.jsonl data/eindtest.jsonl; do
  download "$site/$pad" "${pad##*/}"
done
shasum -a 256 -c <<'HASHES'
28a3029a379add1ad526fb87566fd37bb999b4f971534c5a387097a502922560  router.py
ffe8e0e89bb4b93d1e0c54ddd2763663fe28c9553ed8277cc2d46114d0a7a2d8  prompt.txt
f1123a5d5419f8e960df6e464538a19621cbfc3c26c3b822cf30956f2c9a99ad  train.jsonl
bc06c34d2374625d9f59e75a22ef3af7aed26f8e6f4de810e8868c617f15e9d4  validatie.jsonl
17f0201cab5a0ee01f151e0e149293e03d1f646265b32e1559cb9a82fd3d3aa9  eindtest.jsonl
HASHES
python router.py voorbereiden
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --include '*.json' --include '*.safetensors' --include 'merges.txt' --local-dir basis

echo "3/5 · Trainen met LoRA (250 stappen)"
mlx_lm.lora --model ./basis --train --data oefendata --mask-prompt \
  --num-layers 4 --batch-size 8 --iters 250 --learning-rate 0.0001 \
  --steps-per-eval 125 --save-every 125 --max-seq-length 512 \
  --seed 42 --adapter-path adapter
mlx_lm.fuse --model ./basis --adapter-path adapter --save-path afgestemd

echo "4/5 · Twee modellen maken voor Ollama"
omzetter=a1798caa4710c4e0a59bdad63f2e8aae69e1b65f
download "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$omzetter" llama.tar.gz
mkdir llama.cpp
tar -xzf llama.tar.gz --strip-components=1 -C llama.cpp
serie=$(date +%Y%m%d-%H%M%S)
for variant in basis afgestemd; do
  python llama.cpp/convert_hf_to_gguf.py "$variant" --outtype f16 --outfile "$variant.gguf"
  printf 'FROM ./%s.gguf\n' "$variant" > "Modelfile.$variant"
  naam="reparatiemail-$variant-$serie"
  ollama create "$naam" -f "Modelfile.$variant"
  echo "$naam" > "$variant.naam"
done

echo "5/5 · Dezelfde 300 mails per model testen in Ollama"
python -u - <<'PY' | tee resultaat.txt
import json, subprocess
from pathlib import Path
import router

mails = router.lees('eindtest.jsonl')
scores = []
for versie in ('basis', 'afgestemd'):
    naam = Path(versie + '.naam').read_text().strip()
    print(naam)
    rijen = []
    try:
        for i, mail in enumerate(mails, 1):
            antwoord = router.routeer(naam, mail)
            gekozen = router.AFDELINGEN.get(antwoord['code'], 'ongeldig')
            rijen.append(dict(id=mail['id'], verwacht=mail['afdeling'], gekozen=gekozen))
            if i % 100 == 0:
                print(f'  {i} mails verwerkt')
    finally:
        subprocess.run(['ollama', 'stop', naam], check=False)
    Path(versie + '.json').write_text(json.dumps(rijen, indent=2))
    goed = sum(r['gekozen'] == r['verwacht'] for r in rijen)
    scores.append(goed)
    print(f'{versie}  {goed}/{len(mails)} goed ({goed/len(mails):.1%})')
    print('Mail 0013 over de droger ging naar', rijen[12]['gekozen'], '(gewenst: planning)')
print(f'Verschil na training  {scores[1]-scores[0]:+d} juiste keuzes op {len(mails)} mails')
PY
echo "Klaar. Je vindt de vergelijking in $PWD/resultaat.txt"
