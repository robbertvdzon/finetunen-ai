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
