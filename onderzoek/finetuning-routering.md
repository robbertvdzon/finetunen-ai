# Finetunen met klantenservice als terugval

Qwen3.5 2B kiest welke afdeling de gevraagde actie kan uitvoeren. De proef vergelijkt het basismodel met hetzelfde model na LoRA. Beide krijgen dezelfde Nederlandse instructie en mail. De route volgt uit zes antwoordtokens. Een tweede ronde leert verder met een extra straf op de kansmassa van verkeerde routes naar specialistische afdelingen.

## Winst door LoRA

| Set | Basismodel | Gewone LoRA zonder drempel |
|---|---:|---:|
| Validatie | 72/250 | 141/250 |
| Oorspronkelijke eindtest | 112/300 | 207/300 |
| Hertoets | 65/120 | 90/120 |
| Nederlandse taalparen | 35/72 | 60/72 |
| Nieuwe Nederlandse grensgevallen | 22/48 | 38/48 |

De validatiescores na 50, 100, 150 en 200 updates waren respectievelijk 92, 141, 135 en 130. De eindtest is gemeten met het checkpoint op 100 updates. Op de M1 Max duurden de 200 updates samen 12 min 40 s, inclusief tokenisatie en initialisatie van de eerste update en exclusief de evaluaties. Het actieve MLX-piekgeheugen van de run was 20,76 GiB.

Van de 63 verkeerde verwijzingen naar een andere afdeling na LoRA gingen er 27 van nazorg naar nieuwe reparaties en 13 van planning naar nieuwe reparaties. De voorspelling behandelt die mails als nieuwe aanvragen, terwijl de afzender om opvolging van eerder werk of een bestaande afspraak vraagt.

## Routering op de 300 eindtestmails

| Instelling | Onterecht naar klantenservice | Goed naar andere afdeling | Onterecht naar andere afdeling | Terecht naar klantenservice |
|---|---:|---:|---:|---:|
| Basismodel, zonder drempel | 41 | 97 | 147 | 15 |
| Gewone LoRA, zonder drempel | 30 | 165 | 63 | 42 |
| Gewone LoRA, score boven 77% | 154 | 90 | 6 | 50 |
| LoRA met extra foutstraf, zonder drempel | 26 | 158 | 73 | 43 |
| LoRA met extra foutstraf, score boven 80% | 181 | 66 | 3 | 50 |

Op de validatieset stuurden beide drempels nul mails verkeerd door. De gewone LoRA-adapter stuurde er 35 correct door en de adapter met extra foutstraf 24. Op de eindtest ging dat naar 90 van 96 correct (93,75%) en 66 van 69 correct (95,65%). Die hogere precisie bij de tweede variant gaat samen met 27 extra mails die bij klantenservice uitkomen. Op de 48 aparte grensgevallen stuurde de gewone variant bij zijn drempel 19 mails correct en één verkeerd door. De tweede variant stuurde er 12 correct en nul verkeerd door.

De extra foutstraf en de andere drempel zijn samen gemeten. Bij automatisch doorsturen zonder drempel maakte de extra getrainde variant juist meer fouten dan de gewone LoRA-adapter. Bij de gewone adapter met drempel zijn vier resterende verkeerde routes van nazorg naar nieuwe reparaties en twee van facturatie naar onderdelen.

## Meting

- De training gebruikt de 3.000 oorspronkelijke mails, 1.200 contrastmails en 72 handgeschreven Nederlandse situaties. De LoRA-adapter past vier lagen aan met rank 8. Het basismodel en het chattemplate zijn in elke conditie gelijk.
- De gewone adapter kiest een checkpoint op het aantal juiste routes op de 250 validatiemails. Met de extra foutstraf kiest de evaluator op het aantal correct automatisch doorgestuurde validatiemails bij het hogere precisiedoel.
- Voor een gekalibreerde modelscore krijgt elke adapter een temperatuur die op de validatiemails wordt bepaald. De eerste keuze is de hoogste uitvoerscore van zes mogelijke antwoorden. Als de gekozen afdeling klantenservice is of de score de ingestelde drempel niet overschrijdt, komt de mail bij klantenservice.
- Het standaardprofiel zoekt op validatie naar minstens 98% precisie bij doorgestuurde mails en kiest daarbinnen de drempel die de meeste mails correct doorstuurt. De eindtest meet wat die drempel doet met 300 aparte mails. Er zijn ook profielen voor 95% en 100% validatieprecisie.
- De router telt vier gevallen. **Onterecht klantenservice** is een mail voor een specialistische afdeling die bij klantenservice komt. **Goed andere afdeling** is een juiste automatische doorverwijzing. **Onterecht andere afdeling** telt iedere verkeerde automatische doorverwijzing, inclusief mails die bij klantenservice thuishoren. **Terecht klantenservice** telt mails die daar volgens het label thuishoren en daar aankomen.

[Voorspellingen en tellingen per toets](finetuning-routering.json) · [Opdrachten om de proef te herhalen](../README.md#lora-en-een-drempel-voor-automatisch-doorsturen)
