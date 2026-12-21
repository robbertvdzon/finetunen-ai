# Reparatiedienst AI

Synthetische Nederlandstalige e-mails voor een fictieve reparatiedienst voor huishoudelijke apparaten. Alle berichten komen binnen in één algemene mailbox. Het model krijgt uitsluitend het onderwerp en de mailtekst en kiest één afdeling.

| Bestand | Aantal | Gebruik |
|---|---:|---|
| [train.jsonl](data/train.jsonl) | 3.000 | Voorbeelden voor LoRA-training, 500 per afdeling. |
| [validatie.jsonl](data/validatie.jsonl) | 250 | 41 of 42 per afdeling. Gebruik deze voor vergelijking van prompts, trainingsgroottes en checkpoints. |
| [eindtest.jsonl](data/eindtest.jsonl) | 300 | Verse mails voor de eindmeting, 50 per afdeling. |
| [eindtest-antwoorden.jsonl](data/eindtest-antwoorden.jsonl) | 300 | Antwoordsleutel voor de evaluator. Koppel de bestanden op `id`. |

## Routeerafspraken

Kies de afdeling die de expliciete vervolgvraag in de nieuwste mail kan afhandelen. Een gemeld defect kan de achtergrond zijn bij een vraag over een afspraak of een factuur.

| Label | Welke vraag hoort hier? |
|---|---|
| `klantenservice` | Algemene informatie over werkgebied, tarieven, voorwaarden of garantie. Ook bij ontbrekende informatie of een onduidelijke vervolgvraag. Een medewerker vraagt dan gericht door. |
| `nieuwe_reparaties` | Eerste verzoek om een apparaat te onderzoeken of repareren. |
| `planning` | Een bestaande afspraak bevestigen, wijzigen of annuleren, of toegangsdetails doorgeven. |
| `nazorg` | Een verzoek om uitgevoerd werk te beoordelen of een eerder reparatiedossier te heropenen. |
| `onderdelen` | Een los onderdeel zoeken, bestellen, omruilen of navragen. |
| `facturatie` | Een vraag over een concrete factuur, betaling, creditnota of terugbetaling. |

Een oven die na reparatie opnieuw stuk is, gaat naar Nazorg als de klant vraagt om het werk na te kijken. Vraagt dezelfde klant een al geboekt vervolgbezoek te verplaatsen, dan gaat de mail naar Planning. Bij twee verzoeken zonder duidelijke hoofdvraag gaat de mail naar Klantenservice voor beoordeling.

## Herkomst en formaat

Elke regel is een JSON-object. `onderwerp` kan leeg zijn. `mail` bevat de tekst, eventueel met regeleinden en een geciteerd ouder bericht. `afdeling` is de doelwaarde. `scenario` en `kenmerken` zijn annotaties voor de analyse en horen buiten de modelinvoer. Die velden staan voor de eindtest in de antwoordsleutel, samen met `id`.

De generator combineert per set apart geschreven situaties, defecten, onderdelen en context met gedeelde mailstijlen. Er zijn korte mails, mails in kleine letters of met typefouten, berichten met citaten en twijfelgevallen met ontbrekende informatie. Validatie en eindtest bevatten ook handgeschreven contrastgevallen, waarin één wijziging in de klantvraag tot een andere bestemming leidt.

De aantallen slaan op unieke gegenereerde mails. Meerdere mails delen een geschreven basissituatie. De eindtest meet prestaties op dit synthetische materiaal; de spreiding en prestaties bij werkelijke klantmails vragen een aparte meting.

## Opnieuw genereren

Draai `python3 maak_dataset.py` vanuit deze repo. Het script gebruikt een vaste seed en schrijft de vier JSONL-bestanden opnieuw. Het controleert aantallen per afdeling, unieke mailteksten en ID's en de scheiding van scenario-ID's tussen sets.

## Artikel en leesbare tabellen

Lees het [artikel en de doorzoekbare dataset](https://robbertvdzon.github.io/reparatiedienst-ai/) op GitHub Pages. De bronbestanden voor de site staan in [docs](docs/). De tabellen zijn ook beschikbaar als platte UTF-8-tekst met tabs tussen de kolommen.

- [Training als TSV](docs/data/train.tsv)
- [Validatie als TSV](docs/data/validatie.tsv)
- [Eindtest als TSV](docs/data/eindtest.tsv)
- [Antwoordsleutel als TSV](docs/data/eindtest-antwoorden.tsv)

Eén mail per regel. In een cel staan de oorspronkelijke regeleinden als `\n`. Werk de exports bij met `python3 exporteer_tabellen.py` na het genereren van de JSONL-bestanden.

## De lokale proef uitvoeren

Op Apple Silicon vergelijk ik SmolLM2 135M, SmolLM2 360M en Qwen2.5 0,5B met MLX LM op vastgezette modelrevisies. De drie varianten per model gebruiken dezelfde 300 eindmails. Iedere run schrijft eigen resultaten en adapters onder `proef/<model>/`.

```sh
uv sync --locked
for model in smol135 smol360 qwen; do
  uv run --locked python proef.py train --model "$model"
  uv run --locked python proef.py basis --model "$model" --set eindtest
  uv run --locked python proef.py voorbeelden --model "$model" --set eindtest
  uv run --locked python proef.py adapter --model "$model" --set eindtest
  uv run --locked python proef.py latentie --model "$model"
done
```

Zonder `--set eindtest` meet de CLI de routering op de validatieset. De latentiemeting gebruikt 36 vaste eindmails en één opwarmmail. MLX registreert het piekgeheugen bij training, batchevaluatie en het verwerken van één mail tegelijk. De meting omvat de actieve buffers van MLX en geeft geen totaal voor macOS en overige applicaties.

Gebruik na alle vijftien runs `uv run --locked python exporteer_modelmeting.py` om te controleren of de eindtest en latentiemails voor elk model compleet zijn. De exporter schrijft het publieke [meetbestand](docs/meting/modellen.json) en werkt de tabellen in het artikel bij.
