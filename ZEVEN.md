# Zeven afdelingen met Inlichtingen

Het [testplan](https://robbertvdzon.github.io/reparatiedienst-ai/methoden/testplan-inlichtingen.html) beschrijft de 17 stappen. De uitkomsten staan in de [wachtrij](https://robbertvdzon.github.io/reparatiedienst-ai/methoden/#inlichtingen).

## Lokaal uitvoeren

Gebruik een Mac met Apple Silicon en de omgeving van [de eerdere vergelijking](https://robbertvdzon.github.io/reparatiedienst-ai/methoden/voorbereiden.html). Voer de scripts uit vanuit de projectmap met de oorspronkelijke Qwen2.5-0.5B-Instruct in MLX-compatibel formaat. De proeven hergebruiken de Python-modules uit docs/qwen. De modelgewichten blijven lokaal.

```sh
.venv/bin/python zeven_data.py
.venv/bin/python test_zeven.py
caffeinate -i .venv/bin/python -u zeven_run.py --model ./basis
```

De datagenerator schrijft onder docs/qwen/data/zeven. Draai hem alleen bij het opzetten van een nieuwe reeks. Hij behoudt de 16.666 specialistische trainingsmails en vervangt de oude categorie Klantenservice door 1.667 informatievragen en 1.667 gecombineerde verzoeken. De validatie en eindtest hebben elk 935 routeerbare mails en 65 gevallen voor een medewerker. Het gaat om synthetische, deels op dezelfde formuleringen gebaseerde voorbeelden. De resultaten geven geen garantie voor echte klantmails.

Het hoofdproces vergrendelt de wachtrij in proef/zeven en start één taak tegelijk. Herhaal bij een onderbreking alleen de opdracht met zeven_run.py. Voltooide stappen blijven behouden. Een onderbroken training wordt apart gezet en opnieuw gestart. Gebruik een lege uitvoermap voor andere datasets of instellingen.

A1 tot A3 bepalen de nulmetingen. B1 tot B3 leren elk vanaf de originele gewichten. Na de trainingen verwerken V1 tot V3 de validatieset met de gekozen checkpoints. De correctie is per model de gemiddelde ruwe score per trefwoord op de eerste 250 deterministisch geschudde trainingsmails. De zekerheid is de softmax over de zeven opties. Het is geen gekalibreerde kans. Voor de eerste eindtest worden de drempels en correcties vastgelegd in vast.json. C1 tot C8 lezen die instellingen. De metingen rapporteren mediane tijd per mail in batches van acht. Deze tijden zijn niet rechtstreeks vergelijkbaar met individuele Ollama-aanvragen.

## Pagina’s bijwerken

```sh
.venv/bin/python publiceer_zeven.py
```

Dit werkt de lokale wachtrij en detailpagina’s bij. Na publicatie op de oorspronkelijke GitHub Pages-site verifieert controleer_zeven.py de revisie en de inhoud van de pagina’s.

## Vervolg met zes Nederlandse prompts

Het [vervolgplan](https://robbertvdzon.github.io/reparatiedienst-ai/methoden/testplan-prompts.html) en de [wachtrij D1–F5](https://robbertvdzon.github.io/reparatiedienst-ai/methoden/#promptproeven) staan los van de afgeronde reeks. De vaste prompts en volgorde staan in `plan_prompt_zeven.py`. Dit publicatiescript start geen metingen.

```sh
.venv/bin/python plan_prompt_zeven.py
```

Zonder lokale voortgang staan twaalf proeven in de wachtrij en zijn E3 en F5 voorwaardelijk. De publicatie leest desgewenst `proef/prompt-zeven/voortgang.json`, met per proefnummer een object met `status` en eventueel `direct`, `drempel`, `goed`, `fout`, `handmatig`, `cijfer`, `duur` en `pagina`. De oorspronkelijke uitkomsten en de adapter van B2 blijven apart in `proef/zeven`.
