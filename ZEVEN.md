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

## De promptproeven uitvoeren

D1 tot en met D6 vergelijken de eerste afdelingskeuze op 935 duidelijke validatiemails. De 65 onduidelijke mails zijn apart zichtbaar. Bij een gedeelde eerste plaats wint de laagste code. E1 en E2 gebruiken de opgeslagen adapter van B2. E3 en F5 gaan alleen door als de beste nieuwe prompt meer goede eerste keuzes oplevert dan D1. De nieuwe adapter begint bij de originele Qwen en we bewaren de eerste stap met de hoogste nauwkeurigheid. De drempel uit de eerdere reeks speelt hier geen rol.

Voer na de eerdere B2-training in dezelfde omgeving deze opdrachten uit. De nieuwe eindtest gebruikt eigen scenario’s en de eerder gebruikte opmaak voor synthetische mails. Het script weigert een afwijkende bestaande eindtest te vervangen.

```sh
.venv/bin/python prompt_zeven_data.py
.venv/bin/python -m unittest test_prompt_zeven
caffeinate -i .venv/bin/python -u prompt_zeven_run.py ./basis
```

Hervatten kan met dezelfde laatste opdracht. Het hoofdproces gebruikt hetzelfde slot als de vorige reeks en start één proef per keer. Bij onderbreking van een training bewaren we het afgebroken werk apart en begint die training opnieuw. Vóór F1 worden de gebruikte prompts, het nummer van de winnaar en de bestandscontroles van de adapters en de eindtest vastgelegd. De resultaten staan in `proef/prompt-zeven`.

Werk de lokale pagina’s na elke meting bij met `.venv/bin/python publiceer_prompt_zeven.py`. Controleer na het pushen van de HTML met `.venv/bin/python controleer_prompt_zeven.py` of de gepubliceerde inhoud overeenkomt met de lokale commit.
