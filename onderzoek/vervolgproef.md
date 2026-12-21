# Vervolgproef · Betere routering en RAG

Het beste resultaat op de 120 nieuwe mails was **86 juiste routes met Qwen2.5 en een lineaire uitkomstlaag**, tegenover 67 met de oorspronkelijke LoRA-adapter. De uitkomstlaag gebruikt de verborgen kenmerken van het bestaande LoRA-model en leert uit trainingsmails welke van de zes afdelingen hoort. Beide kleinere modellen verbeterden op dezelfde mails.

[Ruwe voorspellingen, gekozen instellingen en modelpilot](vervolgproef.json) · [De 120 nieuwe mails](../data/hertoets.jsonl)

## Hertoets · juiste routes uit 120

| Model | Oude LoRA | Oude LoRA + uitgebreidere prompt | Uitkomstlaag | Basis | Alleen RAG | Nieuwe LoRA | Nieuwe LoRA + RAG |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M | 38 | 31 | 63 | 22 | 66 | 40 | 65 |
| SmolLM2 360M | 59 | 52 | 75 | 23 | 70 | 58 | 68 |
| Qwen2.5 0,5B | 67 | 59 | 86 | 21 | 30 | 75 | 54 |

De uitgebreidere instructie voor de oude adapter gaf bij alle drie meer fouten. Met de nieuwe LoRA-adapters en zes vaste antwoordcodes steeg de score van het basismodel, maar het ophalen van voorbeelden verhoogde de score na fine-tuning niet bij Qwen. Bij beide SmolLM2-modellen hielp ophalen ten opzichte van nieuwe LoRA alleen. Hun basismodellen met RAG haalden vervolgens iets meer juiste routes dan de combinatie.

Het juiste label kwam in **113 van de 120** gevallen voor onder de zes opgehaalde voorbeelden. Het label van het best passende voorbeeld leverde 78 juiste routes op. Een meerderheidsstem over de opgehaalde labels deed het met **84 van de 120** bijna even goed als de beste uitkomstlaag. Dat laat zien dat de taalmodellen de beschikbare voorbeelden in deze opzet niet optimaal gebruikten.

## Dossierproef · juiste routes uit 36

| Model | Basis | Alleen dossier-RAG | LoRA | LoRA + dossier-RAG |
|---|---:|---:|---:|---:|
| SmolLM2 135M | 7 | 6 | 6 | 5 |
| SmolLM2 360M | 7 | 6 | 7 | 5 |
| Qwen2.5 0,5B | 6 | 5 | 6 | 16 |

In deze aparte set noemt de mail alleen een referentie en vraagt de klant om een eerder verzoek af te handelen. Een fictieve dossiernotitie bevat de gevraagde actie zonder afdelingslabel. De exacte dossiercode haalde bij iedere RAG-meting de juiste notitie op. Alleen de Qwen-combinatie profiteerde duidelijk van de notities, met 16 juiste routes uit 36.

## Modelpilot · juiste routes uit 250 validatiemails

| Model | Instructie | Instructie + zes vaste voorbeelden |
|---|---:|---:|
| Qwen2.5 0,5B | 38 | 41 |
| Qwen3.5 0,8B | 72 | 57 |
| EuroLLM 1,7B | 43 | 42 |

Qwen3.5 is de sterkste van deze basismodellen onder de twee geteste prompts. EuroLLM ondersteunt expliciet Nederlands en scoorde in deze pilot ongeveer gelijk aan Qwen2.5. De twee nieuwe modellen zijn alleen zonder fine-tuning en zonder RAG op validatie gemeten.

## Afbakening

- De classificatiemethode en checkpoints zijn per model op de bestaande validatieset gekozen. De nieuwe hertoets telt 20 handgeschreven fictieve mails per afdeling en is buiten training en retrieval gehouden.
- De oorspronkelijke metingen op 300 mails zijn een andere test. Gebruik geen cijfers uit die set en de hertoets als één verbeterreeks.
- Het best passende voorbeeld per afdeling en zes lexicaal nabije voorbeelden zijn op de kleinste variant gepilot. De lexicaal nabije voorbeelden gingen vervolgens naar beide modelcondities bij de eindmeting.
- De eerste proeven overlapten op dezelfde Mac. Metal onderbrak de Qwen2.5-training voordat stap 375 was opgeslagen. Ik gebruikte het bewaarde checkpoint op 250 stappen. Dit verslag vergelijkt de nauwkeurigheid. Doorvoer en latentie zijn buiten de vergelijking gehouden.

## Modelkaarten en methode

- [Qwen3.5 0,8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [EuroLLM 1,7B Instruct 2512](https://huggingface.co/utter-project/EuroLLM-1.7B-Instruct-2512)
- [Liu et al. over het zoeken van voorbeelden voor de prompt](https://aclanthology.org/2022.deelio-1.10/)
