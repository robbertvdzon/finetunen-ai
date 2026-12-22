"""Voer de afgesproken modelproeven één voor één uit en bewaar lokale meetbestanden."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "docs" / "qwen"
DATA = SCRIPTS / "data"
WERK = ROOT / "proef" / "finetune-vergelijking"
VOLGORDE = (
    "lora", "classificatielaag", "laatste-lagen", "qlora", "adapterlagen",
    "ia3", "bitfit", "prompt-tuning", "prefix-tuning", "volledig",
)
LOKALE_SERVER = {"classificatielaag", "adapterlagen", "prefix-tuning"}


def python(script, *args):
    return [sys.executable, str(SCRIPTS / script), *map(str, args)]


def schrijf_status(gegevens):
    pad = WERK / "voortgang.json"
    tijdelijk = pad.with_suffix(".tmp")
    tijdelijk.write_text(json.dumps(gegevens, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tijdelijk.replace(pad)
    generator = ROOT / "exporteer_finetuning.py"
    if generator.is_file():
        subprocess.run([sys.executable, str(generator)], cwd=ROOT, check=False)


def wacht_op_pid(pid):
    while pid is not None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(12)


def meet(model, pad, via, log, *, poort=8000, handmatig=False):
    achtervoegsel = "-1000" if handmatig else ""
    command = python("meet-finetune.py", "meten", model, "--via", via,
                     "--validatie", DATA / f"validatie{achtervoegsel}.jsonl",
                     "--eindtest", DATA / f"eindtest{achtervoegsel}.jsonl", "--poort", poort)
    if handmatig:
        command.append("--handmatig")
    tijdelijk = pad / "meting.tmp"
    with tijdelijk.open("w", encoding="utf-8") as file:
        subprocess.run(command, cwd=ROOT, stdout=file, stderr=log, check=True)
    json.loads(tijdelijk.read_text(encoding="utf-8"))
    tijdelijk.replace(pad / "meting.json")


def meet_server(methode, model, pad, log, *, meting_pad=None, basisgewichten=None, handmatig=False):
    poortbestand = pad / "poort.txt"
    poortbestand.unlink(missing_ok=True)
    command = python("serve-finetune.py", methode, "--model", model, "--uitvoer", pad,
                     "--poort", 0, "--poortbestand", poortbestand)
    if basisgewichten is not None:
        command.extend(("--basisgewichten", str(basisgewichten)))
    server = subprocess.Popen(
        command,
        cwd=ROOT, stdout=log, stderr=log,
    )
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError(f"Lokale modelserver stopte met code {server.returncode}.")
            try:
                poort = int(poortbestand.read_text(encoding="utf-8"))
                with urlopen(f"http://127.0.0.1:{poort}/gezond", timeout=1) as response:
                    if json.load(response)["methode"] == methode:
                        break
            except (URLError, OSError, TimeoutError, ValueError, KeyError):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError("De lokale modelserver is nog niet bereikbaar.")
        meet(methode, meting_pad or pad, "lokaal", log, poort=poort, handmatig=handmatig)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=20)


def meet_ollama(methode, model, omzetter, omzet_python, pad, log):
    command = python("vergelijk.py", "exporteer", methode, "--model", model, "--uitvoer", pad)
    subprocess.run(command, cwd=ROOT, stdout=log, stderr=log, check=True)
    gguf = pad / "model.gguf"
    subprocess.run([omzet_python, str(omzetter), str(pad / "model"), "--outtype", "f16", "--outfile", str(gguf)],
                   cwd=ROOT, stdout=log, stderr=log, check=True)
    modelnaam = f"reparatie-vergelijk-{methode}"
    modelfile = pad / "Modelfile"
    modelfile.write_text("FROM ./model.gguf\n", encoding="utf-8")
    subprocess.run(["ollama", "create", modelnaam, "-f", str(modelfile)], cwd=pad,
                   stdout=log, stderr=log, check=True)
    try:
        meet(modelnaam, pad, "zachte-prompt" if methode == "prompt-tuning" else "ollama", log)
    finally:
        subprocess.run(["ollama", "stop", modelnaam], stdout=log, stderr=log, check=False)


def hoofd():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--omzetter", type=Path, required=True)
    parser.add_argument("--omzet-python", default=sys.executable)
    parser.add_argument("--wacht-op-pid", type=int)
    parser.add_argument("--eerst", action="append", choices=VOLGORDE, default=[],
                        help="Voer deze methoden eerst uit, in de opgegeven volgorde.")
    args = parser.parse_args()
    model, omzetter = args.model.resolve(), args.omzetter.resolve()
    WERK.mkdir(parents=True, exist_ok=True)
    gegevens = {m: {"status": "in wachtrij"} for m in VOLGORDE}
    if args.wacht_op_pid:
        gegevens["lora"]["status"] = "eerste run bezig"
    schrijf_status(gegevens)
    wacht_op_pid(args.wacht_op_pid)
    volgorde = dict.fromkeys((*args.eerst, *VOLGORDE, "basis"))
    for methode in volgorde:
        pad = WERK / methode
        pad.mkdir(parents=True, exist_ok=True)
        if methode == "basis":
            # De eerdere nulmeting had nog geen gemeten totale testduur.
            gegevens[methode] = {"status": "eindtest"}
            schrijf_status(gegevens)
            try:
                with (pad / "eindtest.log").open("a", encoding="utf-8") as log:
                    try:
                        meet("reparatiemail-basis", pad, "ollama", log)
                    finally:
                        subprocess.run(["ollama", "stop", "reparatiemail-basis"],
                                       stdout=log, stderr=log, check=False)
                gegevens[methode]["status"] = "klaar"
            except (ValueError, OSError, subprocess.SubprocessError) as fout:
                gegevens[methode] = {"status": "mislukt", "fout": str(fout)}
            schrijf_status(gegevens)
            continue
        if (pad / "training.json").exists() and (pad / "meting.json").exists():
            gegevens[methode]["status"] = "klaar"
            schrijf_status(gegevens)
            continue
        try:
            if not (pad / "training.json").is_file():
                gegevens[methode]["status"] = "trainen"
                schrijf_status(gegevens)
                command = python("vergelijk.py", "train", methode, "--model", model, "--uitvoer", pad,
                                 "--trainmails", ROOT / "data" / "train-20000.jsonl",
                                 "--validatie", DATA / "validatie.jsonl")
                with (pad / "train.log").open("a", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=log, check=True)
            gegevens[methode]["status"] = "eindtest"
            schrijf_status(gegevens)
            with (pad / "eindtest.log").open("a", encoding="utf-8") as log:
                if methode in LOKALE_SERVER:
                    meet_server(methode, model, pad, log)
                else:
                    try:
                        meet_ollama(methode, model, omzetter, args.omzet_python, pad, log)
                    except (ValueError, OSError, subprocess.SubprocessError) as fout:
                        print(f"Ollama-proef mislukt: {fout}. Probeer dezelfde gewichten via de lokale REST-server.",
                              file=log, flush=True)
                        meet_server(methode, model, pad, log)
                        gegevens[methode]["ollama"] = "Ollama-proef mislukt"
            gegevens[methode]["status"] = "klaar"
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as fout:
            gegevens[methode] = {"status": "mislukt", "fout": str(fout)}
        schrijf_status(gegevens)


if __name__ == "__main__":
    hoofd()
