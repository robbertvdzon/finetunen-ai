# Drie modellen en betere trainingsmails

RobBERT met een getrainde classificatielaag scoorde het hoogst op de 250 Nederlandse validatiemails. Qwen3.5 2B kwam het verst op de 72 Engelse mailversies. In de RobBERT-proef steeg de score op 48 nieuwe Engelse grensgevallen van 17 naar 32 juiste routes door 72 trainingsmails te vervangen door gerichte Engelse voorbeelden.

[Trainingsmails als TSV](../data/grensgevallen-v2.tsv) · [Aparte grensgevallentoets als TSV](../data/grensgevallen-v2-test.tsv) · [Voorspellingen per mail als JSON](nieuwe-modellen.json)

## Vergelijking van drie modellen

| Model en methode | NL-validatie · instructie | NL-validatie · zes voorbeelden | NL-validatie · getrainde laag | 72 NL | 72 EN |
|---|---:|---:|---:|---:|---:|
| Schaapje 2B, generatief | **53/250** | 49/250 | — | 20/72 | 29/72 |
| Qwen3.5 2B, generatief | 72/250 | **131/250** | — | 58/72 | **62/72** |
| RobBERT-2023, encoder | — | — | **209/250** | **62/72** | 25/72 |

- Schaapje en Qwen vergelijken de logits van dezelfde zes antwoordtokens. Per model bepaalt de validatiescore welke prompt naar de taalproef gaat. Daar volgt de instructietaal de taal van de mail. Qwen behoudt in beide talen dezelfde zes Nederlandstalige voorbeelden. Beide generatieve modellen gebruiken hun bestaande gewichten. [Schaapje 2B](https://huggingface.co/robinsmits/Schaapje-2B-Chat-SFT-V1.0) · [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- RobBERT maakt een representatie van de mail. Een lineaire classificatielaag leert de zes routes uit 2.016 gelabelde mails. De encoder blijft bevroren. Van vier vooraf gekozen waarden voor ridge-regularisatie gaf 64 de hoogste score op de validatiemails. Deze rij vergelijkt dus een getrainde router met twee routers die voorbeelden in de prompt krijgen. [RobBERT-2023 Dutch Base](https://huggingface.co/DTAI-KULeuven/robbert-2023-dutch-base)
- De 72 mailparen en de 250 validatiemails zijn dezelfde als in de eerdere taalproef. In die proef haalde Qwen3.5 0,8B met LoRA 157/250 op validatie en 54/72 Nederlands en 58/72 Engels. De drie nieuwe kandidaten zijn één voor één gemeten. [Eerdere taalproef](taalproef.md)

## Effect van betere trainingsmails

De 72 handgeschreven trainingsparen bevatten twaalf situaties per afdeling. Sommige mails beginnen met hetzelfde onderwerp en dezelfde klacht, terwijl het gevraagde vervolg verschilt. Bij `Re: diepvries` wil de klant bijvoorbeeld weten of het merk wordt aangenomen, een monteur laten komen, een afspraak verplaatsen of een onderdeel bestellen. Andere gevallen bevatten een onduidelijke vraag, twee losse verzoeken of een oude reparatie die alleen als achtergrond wordt genoemd. Het TSV-bestand bevat per paar een korte motivatie voor de bestemming. De modelinvoer bestaat uit het onderwerp en de mailtekst.

Voor beide taalvarianten zijn dezelfde 72 oude voorbeelden vervangen. Elke variant telt 2.016 mails en behoudt dezelfde afdelingsverdeling. De encoder, invoeropbouw en regularisatie zijn gelijk. De 48 apart geschreven toetsparen, acht per afdeling, zijn buiten de training en de keuze van instellingen gehouden.

| Trainingsset voor de RobBERT-laag | NL-validatie | 72 NL | 72 EN | 48 nieuwe NL | 48 nieuwe EN |
|---|---:|---:|---:|---:|---:|
| Oorspronkelijk | 209/250 | 62/72 | 25/72 | 39/48 | 17/48 |
| 72 Nederlandse vervangingen | 205/250 | 62/72 | 29/72 | **42/48** | 17/48 |
| 72 Engelse vervangingen | 210/250 | 61/72 | **46/72** | 41/48 | **32/48** |

De Nederlandse vervangingen hielpen bij vier nieuwe Nederlandse mails en kostten één juiste route. De score op de 250 bestaande validatiemails daalde met vier. Bij de Engelse vervangingen werden zestien nieuwe Engelse mails goed die eerder fout zaten en ging één juiste keuze verloren. De stijging is ook zichtbaar op de eerdere 72 Engelse mails. De trainingsset bleef grotendeels Nederlandstalig. Deze proef meet wat 72 gerichte vervangingen doen op fictieve mails.

De vastgelegde modelrevisies en SHA-256-hashes van de twee nieuwe datasets staan in het JSON-bestand. De [README](../README.md#drie-modellen-en-betere-trainingsmails) bevat de opdrachten om de proef lokaal te herhalen.
