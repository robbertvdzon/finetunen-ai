"""Hermeet de bewaarde checkpoints met een aparte bestemming voor handmatig uitzoeken."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from vergelijk_finetuning import DATA, ROOT, VOLGORDE, WERK, meet, meet_server, python, wacht_op_pid

WERK_HERMETING = WERK / "hermeting"
EXTRA_PROEF = "volledig-classificatielaag"
WACHTRIJ = ("basis", *VOLGORDE, EXTRA_PROEF)


def lees_json(pad):
    return json.loads(pad.read_text(encoding="utf-8"))


def bewaar_voortgang(statussen):
    tijdelijk = WERK_HERMETING / "voortgang.tmp"
    tijdelijk.write_text(json.dumps(statussen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tijdelijk.replace(WERK_HERMETING / "voortgang.json")


def hermeet(methode, model, pad, log):
    bron = WERK / methode
    oude_meting = lees_json(bron / "meting.json")
    runtime = oude_meting.get("runtime", "ollama")
    if runtime == "lokaal":
        meet_server(methode, model, bron, log, meting_pad=pad, handmatig=True)
    else:
        modelnaam = oude_meting["model"]
        try:
            meet(modelnaam, pad, runtime, log, handmatig=True)
        finally:
            subprocess.run(["ollama", "stop", modelnaam], stdout=log, stderr=log, check=False)


def train_kop_op_finetune(model, pad, log, statussen):
    basisgewichten = WERK / "volledig" / "beste.safetensors"
    if not (pad / "training.json").is_file():
        statussen[EXTRA_PROEF] = {"status": "trainen"}
        bewaar_voortgang(statussen)
        subprocess.run(
            python("vergelijk.py", "train", "classificatielaag", "--model", model, "--uitvoer", pad,
                   "--basisgewichten", basisgewichten, "--trainmails", ROOT / "data" / "train-20000.jsonl",
                   "--validatie", DATA / "validatie.jsonl"),
            cwd=ROOT, stdout=log, stderr=log, check=True,
        )
    statussen[EXTRA_PROEF] = {"status": "eindtest"}
    bewaar_voortgang(statussen)
    meet_server("classificatielaag", model, pad, log, basisgewichten=basisgewichten, handmatig=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wacht-op-pid", type=int)
    args = parser.parse_args()
    WERK_HERMETING.mkdir(parents=True, exist_ok=True)
    statussen = {m: {"status": "in wachtrij"} for m in WACHTRIJ}
    bewaar_voortgang(statussen)
    wacht_op_pid(args.wacht_op_pid)
    origineel = lees_json(WERK / "voortgang.json")
    nog_bezig = [m for m in WACHTRIJ[:-1] if origineel.get(m, {}).get("status") not in {"klaar", "mislukt"}]
    if nog_bezig:
        raise SystemExit(f"De oorspronkelijke wachtrij is nog niet afgerond: {', '.join(nog_bezig)}")
    for methode in WACHTRIJ:
        pad = WERK_HERMETING / methode
        pad.mkdir(exist_ok=True)
        if (pad / "meting.json").is_file():
            statussen[methode] = {"status": "klaar"}
            bewaar_voortgang(statussen)
            continue
        statussen[methode] = {"status": "eindtest"}
        bewaar_voortgang(statussen)
        try:
            with (pad / "proef.log").open("a", encoding="utf-8") as log:
                if methode == EXTRA_PROEF:
                    train_kop_op_finetune(args.model.resolve(), pad, log, statussen)
                else:
                    hermeet(methode, args.model.resolve(), pad, log)
            statussen[methode] = {"status": "klaar"}
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as fout:
            statussen[methode] = {"status": "mislukt", "fout": str(fout)}
        bewaar_voortgang(statussen)
        subprocess.run([sys.executable, str(ROOT / "exporteer_finetuning.py")], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
