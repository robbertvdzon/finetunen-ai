# RobBERT-2026 als router voor reparatiemails

RobBERT-2023 Base bleef het sterkst op de 250 Nederlandse validatiemails. De nieuwere Retrieval-variant scoorde het hoogst op de aparte Nederlandse grensgevallen en op de Engelse mails na training met Engelse voorbeelden. De drie modellen zijn na elkaar gemeten op dezelfde Mac.

[Voorspellingen en timings per mail](robbert-2026.json) · [Trainingsvoorbeelden](../data/grensgevallen-v2.tsv) · [Aparte grensgevallen](../data/grensgevallen-v2-test.tsv)

## Met dezelfde oorspronkelijke trainingsset

| Encoder | NL-validatie | 72 NL | 72 EN | 48 nieuwe NL | 48 nieuwe EN |
|---|---:|---:|---:|---:|---:|
| RobBERT-2023 Base | **209/250** | 62/72 | 25/72 | 39/48 | 17/48 |
| RobBERT-2026 | 178/250 | 60/72 | 23/72 | 41/48 | **22/48** |
| RobBERT-2026 Retrieval | 171/250 | **65/72** | **29/72** | **42/48** | 19/48 |

Op de validatieset was het verschil vooral zichtbaar bij planning. RobBERT-2023 routeerde daar 40 van de 42 mails correct, RobBERT-2026 routeerde er 26 en de Retrieval-variant 22. Het voordeel van de Retrieval-variant op de eerste 72 Nederlandse mailparen is drie juiste routes. De uitkomst hangt daarmee af van welke mails we testen.

## Met 72 gerichte vervangingen

| Encoder | NL-validatie met NL-voorbeelden | 48 nieuwe NL met NL-voorbeelden | 72 EN met EN-voorbeelden | 48 nieuwe EN met EN-voorbeelden |
|---|---:|---:|---:|---:|
| RobBERT-2023 Base | **205/250** | 42/48 | 46/72 | 32/48 |
| RobBERT-2026 | 183/250 | 43/48 | 41/72 | 31/48 |
| RobBERT-2026 Retrieval | 170/250 | **45/48** | **49/72** | **33/48** |

Per taalvariant verving ik dezelfde 72 mails in de set van 2.016 gelabelde voorbeelden. Het aantal mails per afdeling bleef gelijk. Bij alle modellen bleef de encoder bevroren. De classificatielaag kreeg het gemiddelde van de tokenrepresentaties, exclusief padding, en de representatie van het eerste token. Dezelfde vier waarden voor ridge-regularisatie zijn op validatie vergeleken. Alle drie kwamen uit op 64, ook gebruikt voor de varianten met vervangingen. De 72 taalparen en 48 aparte grensgevallen zijn buiten training en keuze van instellingen gehouden. [Eerdere proef met de datasets](nieuwe-modellen.md)

De Retrieval-variant is door de makers verder getraind om verwante teksten dicht bij elkaar te representeren. Hier kreeg hij dezelfde lineaire classifier. Elke voorspelling gebruikt alleen de betreffende mail. [RobBERT-2026 Base](https://huggingface.co/pdelobelle/robbert-2026) · [RobBERT-2026 Retrieval](https://huggingface.co/pdelobelle/robbert-2026-retrieval)

## Lokale snelheid en geheugen

| Encoder | Mediaan per mail | P90 per mail | Encodergewichten | MPS-driver, hoogst gemeten |
|---|---:|---:|---:|---:|
| RobBERT-2023 Base | 39,39 ms | 55,09 ms | 472 MiB | 1,03 GiB |
| RobBERT-2026 | 29,78 ms | 36,52 ms | 903 MiB | 1,03 GiB |
| RobBERT-2026 Retrieval | 30,10 ms | 39,13 ms | 903 MiB | 1,03 GiB |

Mac met M1 Max en 64 GiB unified memory, PyTorch 2.10.0 op MPS met float32. Elk model kwam in een eigen proces op de GPU. De meting omvat tokenisatie, encoder, pooling en classifier voor één mail per keer. Na zes opwarmmails kreeg elk model dezelfde 48 Nederlandstalige validatiemails in dezelfde volgorde. Voor de snelheidsronde werden de representaties voor de evaluatie uit de lokale cache geladen. De getimede mails zelf zijn opnieuw verwerkt. Het drivergeheugen is na iedere voorspelling bemonsterd. De kolom geeft de hoogste waargenomen waarde van die steekproeven en omvat de reserveringen van de MPS-driver. Totaal procesgeheugen en kortstondige pieken vallen buiten deze meting.

[Opdrachten om de meting te herhalen](../README.md#robbert-2023-en-robbert-2026)
