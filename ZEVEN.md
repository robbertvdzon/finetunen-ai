# Zeven afdelingen met Inlichtingen

Het [testplan](https://robbertvdzon.github.io/finetunen-ai/methoden/testplan-inlichtingen.html) beschrijft de 17 stappen. De uitkomsten staan in de [wachtrij](https://robbertvdzon.github.io/finetunen-ai/methoden/#inlichtingen).

## Lokaal uitvoeren

Gebruik een Mac met Apple Silicon en de omgeving van [de eerdere vergelijking](https://robbertvdzon.github.io/finetunen-ai/methoden/voorbereiden.html). Voer de scripts uit vanuit de projectmap met de oorspronkelijke Qwen2.5-0.5B-Instruct in MLX-compatibel formaat. De proeven hergebruiken de Python-modules uit docs/qwen. De modelgewichten blijven lokaal.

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

## Qwen vóór en na finetuning

Het [vervolgplan](https://robbertvdzon.github.io/finetunen-ai/methoden/testplan-prompts.html) en de [wachtrij D1–F5](https://robbertvdzon.github.io/finetunen-ai/methoden/#promptproeven) staan los van de afgeronde reeks. De vaste prompts en volgorde staan in `plan_prompt_zeven.py`. Dit publicatiescript start geen metingen.

```sh
.venv/bin/python plan_prompt_zeven.py
```

## De metingen uitvoeren

De vergelijking in het artikel gebruikt D3 en E3 bij de validatie en F2 en F5 bij de eindtest. Bij elke mail telt alleen de eerste afdelingskeuze. E1 en E2 gebruiken de opgeslagen adapter van B2. E3 en F5 gaan door als de hoogste score van D2 tot en met D6 boven die van D1 ligt. De training start bij het basismodel. We bewaren de eerste stap met de hoogste nauwkeurigheid op de 935 eenduidige validatiemails.

Voor beide sets vervangt `prompt_duizend.py` de 65 onduidelijke mails. De overige 935 per set en alle 20.000 trainingsmails blijven intact. Na de training meet het script de bewaarde modellen opnieuw op alle 1.000 validatiemails en daarna op 1.000 aparte eindtestmails. De trainingsgrafiek blijft op 935 gebaseerd.

Voer na de eerdere B2-training in dezelfde omgeving deze opdrachten uit.

```sh
.venv/bin/python prompt_zeven_data.py
.venv/bin/python prompt_duizend.py
.venv/bin/python -m unittest test_prompt_zeven test_prompt_duizend
caffeinate -i .venv/bin/python -u prompt_zeven_run.py ./basis
```

Hervatten kan met dezelfde laatste opdracht. Het hoofdproces gebruikt hetzelfde slot als de vorige reeks en start één proef per keer. Bij onderbreking van een training bewaren we het afgebroken werk apart en begint die training opnieuw. Vóór F1 worden de instellingen en de bestandscontroles van de adapters en de twee datasets vastgelegd in `proef/prompt-zeven/vast.json`. Voor de metingen op 1.000 mails is `proef/prompt-zeven/duizend/voortgang.json` leidend.

Werk de lokale pagina’s na elke meting bij met `.venv/bin/python publiceer_prompt_zeven.py` en vanaf de eerste trainingscontrole met `.venv/bin/python blog_lora.py`. Controleer na het pushen van de HTML met `.venv/bin/python controleer_prompt_zeven.py` of de gepubliceerde inhoud overeenkomt met de lokale commit.

## Alle methoden op 1.000 validatie- en 1.000 eindtestmails

De [tien metingen](https://robbertvdzon.github.io/finetunen-ai/methoden/) omvatten de nulmeting, acht afzonderlijke trainingsmethoden en de combinatie van het hele model met een classificatielaag. De code bewaart de oorspronkelijke volgorde in het manifest voor de controlesommen. Alleen de tien sleutels in `REEKS` worden uitgevoerd en gepubliceerd. Qwen2.5 0,5B Instruct krijgt de instructie uit het artikel. De trainingssoftware verwerkt dezelfde 20.000 mails in batches van acht. Stap 0 en elke volgende controle na 100 stappen gebruiken de volledige validatieset uit `docs/qwen/data/duizend`.

Start vanuit de projectmap met de lokale MLX-omgeving en een pad naar de oorspronkelijke Qwen-gewichten. Op de Mac voorkomt `caffeinate` sluimeren door inactiviteit.

```sh
.venv/bin/python -m unittest test_reeks_duizend
caffeinate -i .venv/bin/python -u reeks_duizend.py ./basis
```

Dezelfde opdracht hervat de wachtrij. Een exclusief slot voorkomt twee gelijktijdige trainingen. Het script slaat voltooide proeven over. Een onderbroken training bewaart het apart en begint dan vanaf stap nul. Na een voltooide training laadt het script de bewaarde versie in een apart proces en controleert het of de validatie dezelfde score oplevert. Daarna volgt de eindtest. De eindtest is dezelfde als in de eerdere LoRA-proef.

In `proef/reeks-duizend` staan de instellingen en bestandscontroles in `vast.json`, de actuele fase in `actief.json` en per methode de trainingscurve, de bewaarde gewichten en de uitslag per mail. Het overzicht gebruikt alleen geverifieerde eindtests voor de ranglijst. Publiceer pas na de tien afgeronde metingen. De handleidingen worden samengesteld uit de fragmenten in `handleiding/`, de klassen voor IA³ en adapterlagen uit `docs/qwen/vergelijk.py` en `handleiding_reeks.py`. De webpagina’s bevatten alle code.

```sh
.venv/bin/python publiceer_reeks.py
```

Controleer na de push van de gegenereerde pagina’s de inhoud op GitHub Pages met `.venv/bin/python controleer_reeks.py`.
