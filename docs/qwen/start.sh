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
for item in .venv qwen basis lora volledig classificatielaag adapter afgestemd llama.cpp oefendata router.py prompt.txt *.gguf *.jsonl; do
  [[ ! -e "$item" ]] || stop "Gebruik een nieuwe map. Hier staat al $item."
done
methode=${1:-lora}
modus=${2:-standaard}
case "$methode" in
  lora|volledig|classificatielaag) ;;
  *) stop "Kies lora, volledig of classificatielaag." ;;
esac
case "$modus" in
  kort) stappen=300 ;;
  standaard) stappen=50000 ;;
  *) stop "Kies kort of standaard." ;;
esac
echo "Werkmap $PWD"
echo "$methode" > methode.txt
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

echo "2/5 · De trainingsset, validatieset en Qwen downloaden"
site=https://robbertvdzon.github.io/reparatiedienst-ai/qwen
for pad in router.py vergelijk.py zeven.py data/zeven/prompt.txt data/zeven/train.jsonl data/zeven/validatie.jsonl; do
  download "$site/$pad" "${pad##*/}"
done
shasum -a 256 -c <<'HASHES'
28a3029a379add1ad526fb87566fd37bb999b4f971534c5a387097a502922560  router.py
eba2ce645745dab4f8f75837d348c82141b6c8492d256fc80d985696311848cf  vergelijk.py
a8e683cb1c27abe5f1da1824fbe5e4d880246b77e8f1b9972617e8b09bc81a2f  zeven.py
25c34992ac188b6d97a186c4f9b7f8b94a323dae302055e4fccf326ab2d5ff6d  prompt.txt
fa9894effeb2e4ebd6e699c22b2d20c0edaa49b1ba16a3908f53cd6f2e38e472  train.jsonl
88c52c2daf9ea87a9e34a79d975d573daac8a2e658ccd2315ff6733cbcbfd739  validatie.jsonl
HASHES
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --include '*.json' --include '*.safetensors' --include 'merges.txt' --local-dir qwen

echo "3/5 · Trainen met $methode ($modus)"
python -u zeven.py train "$methode" --stappen "$stappen"

echo "4/5 · Op 1.000 validatiemails de drempels kiezen"
python -u zeven.py valideer basis
python -u zeven.py valideer "$methode"

echo "5/5 · Eerst de eindtest, daarna de modellen voor eigen mails"
download "$site/data/zeven/eindtest.jsonl" eindtest.jsonl
echo "24be81be51b0ed92d7de50349e93561f76889c89ca9ee147934fdfe74a7aac7a  eindtest.jsonl" | shasum -a 256 -c -
python -u zeven.py test basis
python -u zeven.py test "$methode"
python zeven.py resultaat "$methode" | tee resultaat.txt
echo "Je resultaten staan in $PWD/resultaat.txt"
if [[ "$methode" == classificatielaag ]]; then
  echo 'De classificatielaag gebruikt MLX. Probeer python zeven.py mail classificatielaag'
  exit 0
fi
echo "Beide varianten in Ollama installeren"
python zeven.py exporteer "$methode"
omzetter=a1798caa4710c4e0a59bdad63f2e8aae69e1b65f
download "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$omzetter" llama.tar.gz
mkdir llama.cpp
tar -xzf llama.tar.gz --strip-components=1 -C llama.cpp
serie=$(date +%Y%m%d-%H%M%S)
for variant in basis "$methode"; do
  bron=qwen
  if [[ "$variant" != basis ]]; then bron="$methode/model"; fi
  python llama.cpp/convert_hf_to_gguf.py "$bron" --outtype f16 --outfile "$variant.gguf"
  printf 'FROM ./%s.gguf\n' "$variant" > "Modelfile.$variant"
  naam="reparatiemail-$variant-$serie"
  ollama create "$naam" -f "Modelfile.$variant"
  echo "$naam" > "$variant.naam"
done
for variant in basis "$methode"; do
  echo "Voorbeeldmail in Ollama · $variant"
  python zeven.py verzoek "$variant" > verzoek.json
  curl -fsS http://127.0.0.1:11434/api/generate -H 'Content-Type: application/json' --data-binary @verzoek.json |
    python -c 'import json,sys; print("Antwoord:", repr(json.load(sys.stdin)["response"].strip()))'
  ollama stop "$(cat "$variant.naam")"
done
cat resultaat.txt
echo "Klaar. Werkmap $PWD"
