"""Controleer metingen en genereer de publieke tabellen en het meetbestand."""

from html import escape
import json

from proef import AANTAL_LATENTIEMAILS, MODELLEN, ROOT, VARIANTEN, WORK, lees

NAMEN = {
    "smol135": "SmolLM2 135M",
    "smol360": "SmolLM2 360M",
    "qwen": "Qwen2.5 0,5B",
}
BEGIN = "<!-- MODELMETING BEGIN -->"
EIND = "<!-- MODELMETING EIND -->"


def meting(model, naam):
    pad = WORK / model / f"{naam}.json"
    inhoud = json.loads(pad.read_text(encoding="utf-8"))
    modelnaam, revisie = MODELLEN[model]
    if (inhoud["model"], inhoud["revisie"]) != (modelnaam, revisie):
        raise ValueError(f"Model of revisie wijkt af in {pad.relative_to(ROOT)}")
    return inhoud


def verzamel():
    sleutel = {record["id"]: record["afdeling"] for record in lees("eindtest-antwoorden")}
    eerste_mails = lees("eindtest")[1 : AANTAL_LATENTIEMAILS + 1]
    modellen = {}
    for model in MODELLEN:
        varianten = {}
        for variant in VARIANTEN:
            resultaat = meting(model, f"eindtest-{variant}")
            rijen = resultaat["resultaten"]
            if len(rijen) != len(sleutel) or {rij["id"] for rij in rijen} != sleutel.keys():
                raise ValueError(f"De eindtest is niet compleet voor {model}/{variant}")
            if resultaat["set"] != "eindtest" or resultaat["variant"] != variant:
                raise ValueError(f"De variant of dataset klopt niet voor {model}/{variant}")
            juist = sum(rij["voorspeld"] == sleutel[rij["id"]] for rij in rijen)
            geldig = sum(rij["voorspeld"] is not None for rij in rijen)
            if (juist, geldig) != tuple(
                sum(rij[veld] for rij in resultaat["per_afdeling"].values())
                for veld in ("juist", "geldig")
            ):
                raise ValueError(f"De totaaltelling wijkt af voor {model}/{variant}")
            varianten[variant] = {**resultaat, "juist": juist, "geldig": geldig}
        latentie = meting(model, "latentie-adapter")
        if [rij["id"] for rij in latentie["metingen"]] != [rij["id"] for rij in eerste_mails]:
            raise ValueError(f"De latentiemails wijken af voor {model}")
        modellen[model] = {
            "training": meting(model, "training"), "latentie": latentie, "varianten": varianten,
        }
    return modellen, len(sleutel)


def getal(waarde, decimalen=0):
    return f"{waarde:.{decimalen}f}".replace(".", ",")


def tijd(seconden):
    minuten, rest = divmod(round(seconden), 60)
    return f"{minuten} min {rest:02} s"


def geheugen(bytes_):
    return f"{getal(bytes_ / 1024**3, 2)} GiB"


def tabel(kop, kolommen, rijen):
    kolomkoppen = "".join(f'<th scope="col">{escape(veld)}</th>' for veld in kolommen)
    regels = []
    for model, *waarden in rijen:
        cellen = "".join(f"<td>{escape(waarde)}</td>" for waarde in waarden)
        regels.append(f'<tr><th scope="row">{escape(model)}</th>{cellen}</tr>')
    inhoud = "\n                ".join(regels)
    return f"""          <div class="table-frame" tabindex="0" role="region" aria-label="{escape(kop)}">
            <table>
              <caption>{escape(kop)}</caption>
              <thead><tr>{kolomkoppen}</tr></thead>
              <tbody>
                {inhoud}
              </tbody>
            </table>
          </div>"""


def tabellen(modellen, totaal):
    kwaliteit, snelheid, training, formaat = [], [], [], []
    for model, gegevens in modellen.items():
        varianten = gegevens["varianten"]
        latentie = gegevens["latentie"]
        adapter = varianten["adapter"]
        trein = gegevens["training"]
        kwaliteit.append((NAMEN[model], *(f"{v['juist']} / {totaal}" for v in varianten.values())))
        formaat.append((NAMEN[model], *(f"{v['geldig']} / {totaal}" for v in varianten.values())))
        snelheid.append((
            NAMEN[model], f"{getal(latentie['p50_ms'])} ms", f"{getal(latentie['p90_ms'])} ms",
            f"{getal(adapter['mails_per_seconde'], 2)}", geheugen(latentie["mlx_piek_bytes"]),
        ))
        training.append((
            NAMEN[model], tijd(trein["trainingsduur_seconden"]),
            geheugen(trein["mlx_piek_bytes"]), geheugen(adapter["mlx_piek_bytes"]),
        ))

    per_afdeling = []
    afdelingen = next(iter(modellen.values()))["varianten"]["adapter"]["per_afdeling"]
    for afdeling in afdelingen:
        tellingen = [model["varianten"]["adapter"]["per_afdeling"][afdeling] for model in modellen.values()]
        per_afdeling.append((
            afdeling.replace("_", " ").capitalize(),
            *(f"{telling['juist']} / {telling['totaal']}" for telling in tellingen),
        ))
    kolommen = ("Model", "Instructie", "Zes voorbeelden", "LoRA")
    return "\n".join((
        '        <div class="model-tables">',
        tabel(f"Juiste afdelingen op dezelfde {totaal} eindmails", kolommen, kwaliteit),
        tabel("Inferentie met LoRA", ("Model", "P50 per mail", "P90 per mail", "Mails/s in batches", "Piek MLX per mail"), snelheid),
        "        </div>",
        '        <details class="department-overview model-tables">',
        '          <summary>Bekijk trainingskosten, geldige antwoorden en scores per afdeling</summary>',
        tabel("Trainingsduur en actief MLX-piekgeheugen", ("Model", "Trainingsduur", "Piek training", "Piek batchevaluatie"), training),
        tabel(f"Antwoorden met exact één toegestaan label in JSON, uit {totaal}", kolommen, formaat),
        tabel("Juiste routes per afdeling met LoRA", ("Afdeling", *NAMEN.values()), per_afdeling),
        "        </details>",
    ))


def main():
    modellen, totaal = verzamel()
    folder = ROOT / "docs" / "meting"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "modellen.json").write_text(
        json.dumps(modellen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    artikel = ROOT / "docs" / "index.html"
    voor, markering, rest = artikel.read_text(encoding="utf-8").partition(BEGIN)
    _, slot, na = rest.partition(EIND)
    if not (markering and slot):
        raise ValueError("De markeringen van de modelmeting ontbreken in het artikel.")
    artikel.write_text(
        f"{voor}{BEGIN}\n{tabellen(modellen, totaal)}\n        {EIND}{na}", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
