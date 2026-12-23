# Een lokaal model finetunen

[Artikel](https://robbertvdzon.github.io/finetunen-ai/) · [Zelf trainen](https://robbertvdzon.github.io/finetunen-ai/zelf-aan-de-slag.html) · [Acht metingen](https://robbertvdzon.github.io/finetunen-ai/methoden/)

De blog vergelijkt zeven aanpakken met de standaardversie van Qwen2.5 0,5B Instruct. Bij de best scorende aanpak bleven alle gewichten van Qwen gelijk en trainden we alleen de classificatielaag. Gebruik voor de blog [20.000 trainingsmails](docs/qwen/data/zeven/train.jsonl), [1.000 validatiemails](docs/qwen/data/duizend/validatie.jsonl) en [1.000 eindtestmails](docs/qwen/data/duizend/eindtest.jsonl). De classificatielaag haalde 823 van de 1.000 goed. De handleidingen tonen alle code. De instructies voor de publicatie staan onderaan in [ZEVEN.md](ZEVEN.md).

## Archief van de verkennende proeven

De oudere proeven hieronder hebben eigen meetsets en andere uitkomsten.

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

Lees [Een lokaal model finetunen](https://robbertvdzon.github.io/finetunen-ai/) voor het artikel en [Zelf aan de slag](https://robbertvdzon.github.io/finetunen-ai/zelf-aan-de-slag.html) voor de stappen en voorbeeldmails. De [eerste proef met generatieve modellen](https://robbertvdzon.github.io/finetunen-ai/eerste-proef.html) blijft als archief beschikbaar. De tabellen zijn ook beschikbaar als platte UTF-8-tekst met tabs tussen de kolommen.

- [Training als TSV](docs/data/train.tsv)
- [Validatie als TSV](docs/data/validatie.tsv)
- [Eindtest als TSV](docs/data/eindtest.tsv)
- [Antwoordsleutel als TSV](docs/data/eindtest-antwoorden.tsv)

Eén mail per regel. In een cel staan de oorspronkelijke regeleinden als `\n`. Werk de exports bij met `python3 exporteer_tabellen.py` na het genereren van de JSONL-bestanden.

## Vervolgproef met 20.000 trainingsmails

[train-20000.jsonl](data/train-20000.jsonl) bevat de 4.200 eerder gebruikte Qwen-trainingsmails en 15.800 nieuwe synthetische voorbeelden. Maak de set opnieuw met `python3 maak_train20k.py`. De generator controleert de verdeling en de scheiding met validatie en eindtest.

`vergelijk_finetuning.py` voert de proeven na elkaar uit. De lokale meetbestanden staan onder `proef/finetune-vergelijking/`. De oude exporteur schrijft ook naar de huidige resultatenpagina. Gebruik voor de blog alleen `publiceer_reeks.py`.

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

## Vervolgproef met kortere labels, prompts en RAG

De eerste publicatie blijft de referentie. De vervolgproef bevat 1.200 extra trainingsmails uit twintig apparaatcontexten. Binnen een groep komen verschillende afdelingen voor terwijl de tekst over het defect gelijk blijft. `routeverbetering.py` traint elke LoRA-adapter om één van zes letters te kiezen. De evaluator vergelijkt alleen de zes logitwaarden. JSON schrijven is daarmee onafhankelijk van de routekeuze.

De nieuw geschreven [hertoets](data/hertoets.jsonl) heeft 120 mails en 20 verwachte routes per afdeling. Houd die buiten training, de voorbeeldindex en het kiezen van instellingen. Gebruik de bestaande 250 validatiemails om checkpoint, prompt en regularisatie van de lineaire uitkomstlaag te kiezen.

De opdrachten hieronder gaan ervan uit dat de drie oorspronkelijke adapters al zijn getraind. Dat is nodig voor de vergelijking met de uitgebreide prompt en voor de lineaire uitkomstlaag.

```sh
for model in smol135 smol360 qwen; do
  stappen=425
  set -- 125 250 375
  if [ "$model" = qwen ]; then
    stappen=250
    set -- 125
  fi
  uv run --locked python routeverbetering.py train --model "$model" --stappen "$stappen"
  for stap in "$@"; do
    uv run --locked python routeverbetering.py adapter --model "$model" --stap "$stap"
  done
  uv run --locked python routeverbetering.py adapter --model "$model"
  uv run --locked python routeverbetering.py adapter --model "$model" --prompt uitgebreid
  uv run --locked python routekop.py --model "$model"
done
for rag in nabij per-afdeling; do
  for variant in basis adapter; do
    uv run --locked python routeverbetering.py "$variant" --model smol135 --rag "$rag"
  done
done
uv run --locked python meet_verbetering.py kies
uv run --locked python meet_verbetering.py toets
uv run --locked python meet_verbetering.py rapport
```

De RAG-pilot kiest tussen zes lexicaal nabije trainingsvoorbeelden of het beste voorbeeld per afdeling. Op de hertoets krijgt een basismodel met RAG dezelfde opgehaalde voorbeelden als het overeenkomstige model met RAG en LoRA. Een aparte proef bevat 36 korte verzoeken waarvan de vervolgactie alleen in een fictieve dossiernotitie staat. Daar wordt de notitie op exacte referentie opgehaald. De resultaten staan in `proef/verbetering/hertoets-resultaten.json`.

De aanvullende modelpilot gebruikt uitsluitend de validatieset, met dezelfde korte instructie en dezelfde zes vaste trainingsvoorbeelden. De drie opdrachten doen geen fine-tuning.

```sh
for model in qwen25 qwen35 eurollm; do
  uv run --locked python modelverkenning.py --model "$model"
done
```

De onderzoekersmetingen en uitkomsten per mail staan in [de vervolgproef](onderzoek/vervolgproef.md). Voor Qwen2.5 is het bewaarde checkpoint op 250 updates gebruikt nadat Metal de langere training afbrak. Ook de pilot, keuzes en ruwe voorspellingen staan bij het verslag.

## Taalproef · Nederlands en Engels

[De taalproef](data/taalproef.tsv) bevat 72 fictieve scenario's met telkens dezelfde klantvraag in het Nederlands en het Engels. Per afdeling zijn er twaalf paren. Deze mails worden niet gebruikt voor training, voor het zoeken van voorbeelden of voor het kiezen van een checkpoint.

Qwen2.5 en Qwen3.5 gebruiken elk hun bestaande letteradapter op 250 trainingsupdates. SmolLM2 360M met zijn bestaande adapter vormt een extra controle op taaleffecten. Per model worden het basismodel en de adapter gemeten in drie condities: Nederlandse mail met Nederlandse prompt, Engelse mail met Nederlandse prompt en Engelse mail met Engelse prompt. De codes A–F en verwachte afdeling zijn in alle condities gelijk. Alle adapters zijn op Nederlandse mails getraind.

Voer de opdrachten na elkaar uit op één Mac:

```sh
uv run --locked python routeverbetering.py train --model qwen35 --stappen 250
for model in qwen35 qwen smol360; do
  for variant in basis adapter; do
    uv run --locked python taalproef.py --model "$model" --variant "$variant"
  done
done
```

Per adapter meet het script ook de wachttijd en het actieve MLX-piekgeheugen bij één mail tegelijk, na opwarming. De antwoorden bestaan intern uit één van zes tokens. Deze tijden zijn daarom een meting van de routekeuze en hebben een ander uitvoerformaat dan de eerdere JSON-metingen.

De uitslagen, gematchte taalverschillen en shortlist staan in [de taalproef](onderzoek/taalproef.md). `uv run --locked python exporteer_taalproef.py` controleert de resultaten en exporteert de meetgegevens.

## Drie modellen en betere trainingsmails

Schaapje 2B en Qwen3.5 2B krijgen elk een instructie met en zonder zes voorbeelden. RobBERT-2023 gebruikt een getrainde classificatielaag. In een tweede proef vervangen we 72 van de 2.016 trainingsmails door handgeschreven grensgevallen, met dezelfde aantallen per afdeling. Er is een Nederlandse en een Engelse variant, plus een aparte toets met 48 nieuwe situaties in beide talen. De datasets, keuzes en uitslagen per mail staan bij [het proefverslag](onderzoek/nieuwe-modellen.md).

Draai de metingen achter elkaar:

```sh
uv run --locked python modelverkenning.py --model schaapje --taalparen
uv run --locked python modelverkenning.py --model qwen35-2b --taalparen
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --locked --with torch==2.10.0 python robbertproef.py --verbeterd
```

## RobBERT-2023 en RobBERT-2026

[De RobBERT-vergelijking](onderzoek/robbert-2026.md) gebruikt voor de drie encoders dezelfde mails en classifier. Draai de opdrachten één voor één. De eerste ronde bewaart de encoderrepresentaties voor de scores. Herhaal de opdrachten om inferentie te meten in aparte processen die deze representaties uit de cache halen.

```sh
for model in robbert robbert26 robbert26-retrieval; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --locked --with torch==2.10.0 python robbertproef.py --model "$model" --verbeterd --meet
done
```

## LoRA en een drempel voor automatisch doorsturen

De Qwen3.5 2B-proef gebruikt voor en na LoRA dezelfde instructie. Het model vergelijkt de zes antwoordtokens. Een tweede trainingsronde geeft een extra straf aan een verkeerde doorverwijzing naar een specialistische afdeling. Daarna wordt op de 250 validatiemails een drempel gekozen. Bij een score boven die drempel mag de mail automatisch door. Anders gaat de mail naar klantenservice. [Meetverslag en tellingen](onderzoek/finetuning-routering.md)

Voer de training en metingen na elkaar uit.

```sh
uv run --locked python finetune_router.py --stappen 200
uv run --locked python finetune_router.py --stappen 50 --risico
uv run --locked python routeer_betrouwbaar.py meet
uv run --locked python routeer_betrouwbaar.py meet --adapter risico-adapter
```

Een losse mail volgt dezelfde drempel als in de meting van de gekozen adapter.

```sh
uv run --locked python routeer_betrouwbaar.py routeer --adapter risico-adapter --onderwerp 'Afspraak' --mail 'Kan het bezoek naar vrijdag?'
```

## Achttien proeven met vaste foutkosten

De [modelmatrix](onderzoek/modelmatrix.md) vergelijkt zes modellen met een prompt, een getrainde classificatielaag en LoRA. Iedere rij meet dezelfde 300 eindtestmails. Een verkeerde specialist kost vijf punten en een onnodige doorverwijzing naar klantenservice één punt. De kwaliteitsaanduiding geeft het aantal foutpunten per honderd mails. Lager is beter.

De wachtrij draait één meting tegelijk. Na een onderbreking worden de al opgeslagen resultaten hergebruikt.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --locked --with torch==2.10.0 python -u modelmatrix.py
uv run --locked python exporteer_modelmatrix.py
```
