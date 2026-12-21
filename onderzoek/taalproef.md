# Taalproef · Nederlands tegenover Engels

Qwen3.5 0,8B met LoRA scoorde op de 72 taalparen hoger dan Qwen2.5 0,5B en SmolLM2 360M met LoRA. Voor Qwen3.5 hielp Engelse mail op deze set enigszins. De bestaande, Nederlandstalig getrainde adapters van Qwen2.5 en SmolLM2 scoorden juist lager op de Engelse versies.

[De 72 mailparen als TSV](../data/taalproef.tsv) · [De volledige uitslagen per mail als JSON](taalproef.json)

## Meting

| Model | Variant | NL-validatie | NL-mail en NL-prompt | EN-mail en NL-prompt | EN-mail en EN-prompt |
|---|---|---:|---:|---:|---:|
| Qwen2.5 0,5B | basis | 38/250 | 9/72 | 12/72 | 26/72 |
| Qwen2.5 0,5B | adapter | 141/250 | 48/72 | 38/72 | 36/72 |
| Qwen3.5 0,8B | basis | 73/250 | 31/72 | 32/72 | 28/72 |
| Qwen3.5 0,8B | adapter | 157/250 | 54/72 | 59/72 | 58/72 |
| SmolLM2 360M | basis | 40/250 | 11/72 | 15/72 | 12/72 |
| SmolLM2 360M | adapter | 121/250 | 40/72 | 19/72 | 13/72 |

| Model met LoRA | Mediane tijd NL | Mediane tijd EN | Actief MLX-piekgeheugen |
|---|---:|---:|---:|
| Qwen2.5 0,5B | 47 ms | 38 ms | 1,28 GiB |
| Qwen3.5 0,8B | 75 ms | 63 ms | 1,76 GiB |
| SmolLM2 360M | 57 ms | 40 ms | 1,10 GiB |

Bij dezelfde Nederlandse prompt had Qwen3.5 met LoRA 52 paren in beide talen goed, 2 alleen in het Nederlands en 7 alleen in het Engels. Bij 11 zaten beide versies fout. Een Engelse prompt bij de Engelse versie veranderde onderling negen keuzes en gaf netto één juiste route minder. Bij Qwen2.5 en SmolLM2 waren de verschillen bij uitsluitend Engelse mail respectievelijk tien en 21 juiste routes minder.

## Wat de proef meet

- Maak onderscheid tussen de taal van de klantmail, de taal van de prompt en de taal van de trainingsset. In deze vergelijking zijn alle adapters getraind op Nederlandse mails. De proef meet overdracht naar Engels, met en zonder Engelse instructie. Voor een Engelstalige bedrijfsproef is een nieuwe adapter op aparte Engelstalige trainingsmails de directe vervolgvergelijking.
- De 72 fictieve situaties zijn nieuw, met twaalf per afdeling. De twee versies van een situatie hebben dezelfde verwachte bestemming. De testmails zijn buiten de training en checkpointkeuze gehouden. De validatiekolom gebruikt de bestaande 250 Nederlandstalige mails.
- Qwen3.5 en Qwen2.5 zijn beide vergeleken na 250 updates met een batchgrootte van 8. Het trainingsbestand bevat 4.200 Nederlandstalige voorbeelden waaruit de batches worden samengesteld. SmolLM2 gebruikte de eerder getrainde adapter op 425 updates. Qwen3.5 gebruikte het eigen chattemplate. Bij het meten is de redeneermodus expliciet uitgezet, zodat de router zes lettertokens vergelijkt. Het trainingsantwoord bevatte bij dat model ook de afsluittokens van het lege redeneerblok.
- De Qwen3.5-training duurde 15 min 06 s en bereikte 20,55 GiB actief MLX-piekgeheugen. De modellen zijn één voor één gedraaid. De inferentietijden zijn medianen van achttien opgewarmde, gepaarde mails per taal, één mail per keer. Daarin zitten tokenisatie en de keuze uit zes tokens. MLX-piekgeheugen omvat de modelgewichten. Dat is een deel van het geheugengebruik van het systeem.
- Het voordeel van vier mails voor Qwen3.5 met een volledig Engelse invoer en prompt is een waarneming op deze set. Een groter, onafhankelijk experiment met een Engelstalig getrainde adapter is nodig voordat ik de taal van de hele proef zou wijzigen.

## Verdere modellen om te screenen

| Model | Waarom meenemen |
|---|---|
| [RobBERT-2023 Dutch Base](https://huggingface.co/DTAI-KULeuven/robbert-2023-dutch-base) | Een Nederlandstalige encoder met een Nederlandse tokenizer. Zet er een classificatielaag met zes uitkomsten op. Dit sluit aan bij de winst die de eerder gemeten uitkomstlaag gaf. |
| [Schaapje 2B Chat SFT](https://huggingface.co/robinsmits/Schaapje-2B-Chat-SFT-V1.0) | Een generatief model gebaseerd op Granite dat verder is getraind op Nederlands en op Nederlandse instructies. De modelkaart vermeldt Apache 2.0. |
| [Fietje 2 Instruct](https://huggingface.co/BramVanroy/fietje-2-instruct) | Een tweede, generatieve Nederlandse kandidaat van 2,7 miljard parameters, gebaseerd op Phi-2. De huidige modelkaart vermeldt CC BY-NC 4.0. |
| [Qwen3.5 2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Een grotere meertalige variant uit dezelfde familie. Gebruik die om te onderzoeken hoeveel extra modelcapaciteit hier helpt. |

Begin bij een volgende ronde met één goedkope validatiemeting per kandidaat op dezelfde 250 mails. Kies daarna per vraag één vervolgproef. RobBERT voor pure Nederlandstalige classificatie, of een tweetalige vergelijking met Qwen als het bedrijf in het Engels werkt.
