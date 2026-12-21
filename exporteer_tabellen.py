"""Publiceer leesbare UTF-8-tabellen vanuit de vier JSONL-bestanden."""

import json
from pathlib import Path

ROOT = Path(__file__).parent
TABELLEN = {
    "train": ("id", "afdeling", "onderwerp", "mail"),
    "validatie": ("id", "afdeling", "onderwerp", "mail"),
    "eindtest": ("id", "onderwerp", "mail"),
    "eindtest-antwoorden": ("id", "afdeling"),
}


def cel(waarde):
    return waarde.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def main():
    doel = ROOT / "docs" / "data"
    doel.mkdir(parents=True, exist_ok=True)
    for tabel, velden in TABELLEN.items():
        bron = ROOT / "data" / f"{tabel}.jsonl"
        with bron.open(encoding="utf-8") as invoer, (doel / f"{tabel}.tsv").open(
            "w", encoding="utf-8", newline="\n"
        ) as uitvoer:
            uitvoer.write("\t".join(velden) + "\n")
            for regel in invoer:
                rij = json.loads(regel)
                uitvoer.write("\t".join(cel(rij[veld]) for veld in velden) + "\n")


if __name__ == "__main__":
    main()
