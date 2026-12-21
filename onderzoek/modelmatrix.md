# Zes modellen, achttien routeringsproeven

Alle rijen gebruiken dezelfde 300 eindtestmails. De 32 gewone klantvragen en 18 twijfelgevallen die bij klantenservice horen, zijn apart geteld. De overige 250 mails horen bij een specialistische afdeling.

| Model | Proef | Mediaan per mail | Goed specialist | Terecht klantenservice | Terecht twijfel | Verkeerde specialist | Onnodig klantenservice | Foutpunten per 100 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RobBERT-2023 Base | Prompt | 61,0 ms | 0,3% | 10,7% | 6,0% | 0,0% | 83,0% | 83,0 |
| RobBERT-2023 Base | Classificatielaag | 41,5 ms | 61,3% | 9,0% | 6,0% | 8,3% | 15,3% | 57,0 |
| RobBERT-2023 Base | LoRA | 46,3 ms | 70,3% | 10,3% | 5,7% | 1,3% | 12,3% | 19,0 |
| RobBERT-2026 | Prompt | 57,0 ms | 0,0% | 10,7% | 6,0% | 0,0% | 83,3% | 83,3 |
| RobBERT-2026 | Classificatielaag | 37,0 ms | 47,7% | 10,7% | 5,7% | 3,3% | 32,7% | 49,3 |
| RobBERT-2026 | LoRA | 36,1 ms | 49,7% | 10,7% | 5,7% | 1,3% | 32,7% | 39,3 |
| Qwen3.5 0,8B | Prompt | 88,5 ms | 0,3% | 10,7% | 6,0% | 1,0% | 82,0% | 87,0 |
| Qwen3.5 0,8B | Classificatielaag | 37,1 ms | 45,7% | 10,3% | 6,0% | 0,7% | 37,3% | 40,7 |
| Qwen3.5 0,8B | LoRA | 84,3 ms | 0,3% | 10,7% | 6,0% | 0,3% | 82,7% | 84,3 |
| Qwen3.5 2B | Prompt | 196,1 ms | 1,0% | 10,7% | 6,0% | 0,0% | 82,3% | 82,3 |
| Qwen3.5 2B | Classificatielaag | 79,3 ms | 64,3% | 10,7% | 6,0% | 4,0% | 15,0% | 35,0 |
| Qwen3.5 2B | LoRA | 217,6 ms | 1,7% | 10,7% | 6,0% | 0,3% | 81,3% | 83,0 |
| Qwen3.5 4B | Prompt | 827,1 ms | 67,3% | 10,0% | 6,0% | 4,7% | 12,0% | 35,3 |
| Qwen3.5 4B | Classificatielaag | 187,3 ms | 72,3% | 10,0% | 6,0% | 2,3% | 9,3% | 21,0 |
| Qwen3.5 4B | LoRA | 867,3 ms | 73,0% | 10,7% | 5,7% | 2,0% | 8,7% | 18,7 |
| Qwen3.5 9B | Prompt | 1577,3 ms | 79,0% | 10,0% | 6,0% | 1,7% | 3,3% | 11,7 |
| Qwen3.5 9B | Classificatielaag | 345,4 ms | 69,7% | 10,7% | 6,0% | 1,3% | 12,3% | 19,0 |
| Qwen3.5 9B | LoRA | 1574,5 ms | 81,0% | 9,7% | 6,0% | 1,3% | 2,0% | 8,7 |

**Laagste foutkosten:** Qwen3.5 9B met LoRA. 243 van de 247 automatische doorverwijzingen waren correct. 6 mails belandden onnodig bij klantenservice.

Bij 1 van die mails hield de drempel een juiste eerste keuze tegen. Bij 1 hield de drempel een verkeerde eerste keuze tegen. Bij de overige 4 was klantenservice zelf de eerste keuze.

## Wat finetuning toevoegde bij RobBERT-2023

Zonder routeringsdrempel scoorde de getrainde classificatielaag 248/300. Na het verder trainen van de classificatielaag tegelijk met LoRA werd dat 279/300 (93,0%). Verkeerde specialistische routes daalden daarbij van 52 naar 21. Dit is de vergelijking vóór de extra routeringsregel.

## Hoe gemeten

- Elke verkeerde doorverwijzing telt voor vijf foutpunten en elke onnodige mail bij klantenservice voor één. We delen de totale foutkosten door het aantal mails en vermenigvuldigen met 100. Lager is beter. Alles naar klantenservice sturen zou 83,3 foutpunten per 100 opleveren.
- De promptvariant kiest uit een korte en een uitgebreide instructie. Qwen vergelijkt zes antwoordletters; RobBERT vult één maskertoken in en vergelijkt op validatie lettercodes met natuurlijke afdelingswoorden. Er staan geen trainingsvoorbeelden in de prompt.
- De getrainde varianten gebruiken dezelfde 768 mails, 128 per afdeling. Per afdeling zijn dat 80 oorspronkelijke trainingsmails, 36 contrastmails en 12 handgeschreven grensgevallen. De lineaire classificatielaag leert op bevroren modelrepresentaties. Bij RobBERT start LoRA vanaf die classificatielaag en leert de laag samen met LoRA verder. Bij Qwen leert LoRA rechtstreeks de zes antwoordletters. Beide LoRA-proeven passen één encoder- of decoderblok aan, met rank 8 en twee trainingsrondes.
- De prompt, regularisatie, trainingsronde, temperatuur en routeringsdrempel zijn uitsluitend op 250 validatiemails gekozen. Iedere configuratie krijgt een eigen drempel. Alles onder of op de drempel gaat naar klantenservice. De JSON bevat ook de resultaten zonder drempel.
- De tijd is de mediaan van 36 vooraf gekozen eindtestmails, één mail per keer na zes opwarmmails. De meting omvat tokenisatie, modelberekening en routekeuze. Alle modellen draaiden na elkaar op een Apple M1 Max. RobBERT gebruikt PyTorch MPS in float32 en Qwen gebruikt MLX met 4-bit gewichten.
- De tijdmeting van Qwen 4B met prompt is herhaald met een begrensde MLX-cache nadat de eerste meting onder geheugendruk draaide. De routeeruitslagen zijn van dezelfde modelversie en prompt.

[Aantallen, P90, instellingen en voorspellingen per mail](modelmatrix.json)
