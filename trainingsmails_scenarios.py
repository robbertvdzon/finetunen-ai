"""Geschreven toestelprofielen en klantvragen voor de uitgebreide trainingsset."""

PROFIELEN = """
de wasmachine|Het katoenprogramma stopt zonder te spoelen zodra er twee handdoeken in zitten.|het zeepbakfront
de wasmachine|Bij een koude was komt er toch stoom uit de trommel.|het netsnoer
de was-droogcombinatie|Het droogprogramma geeft een melding zodra de watertoevoer dichtstaat.|het scharnierplaatje
de was-droogcombinatie|Alleen het korte programma laat de deur vergrendeld achter.|het verstelvoetje
de warmtepompdroger|Bij elke beurt komt er water langs de zijkant van de opvangbak.|het onderhoudsdeksel
de luchtafvoerdroger|De trommel draait alleen nadat ik het programma opnieuw kies.|de slangring
de wasdroger|De tijdsaanduiding verdwijnt zodra de trommel warm is.|het kapje voor de vochtvoeler
de vaatwasser|De klep van het glansmiddelvak gaat tijdens het eco-programma los.|het klepje van de glansmiddeldoseerder
de tafelvaatwasser|Na het afpompen blijft het programma piepen met de deur open.|de waterinlaatslang
de vaatwasser|Bij halve belading kraakt de mand als ik hem inschuif.|de geleider van de bovenkorf
de gasoven|De warmte blijft laag tijdens het voorverwarmen.|het bevestigingsclipje van de knop
de heteluchtoven|Na het voorverwarmen springt de temperatuur terug naar zestig graden.|de uitschuifrail
de combimagnetron|Pas als ik de hete-luchtfunctie aanzet, klinkt er een tik vanuit de achterwand.|de afstandhouder van het rooster
de magnetron|De tijd loopt terug terwijl het toestel stil en koud blijft.|de druktoets voor de timer
de stoomoven|Het stoomprogramma stopt als het reservoir nog halfvol is.|de dop van het vulreservoir
de inductiekookplaat|Een pan op links wordt soms herkend als twee pannen.|de sierlijst aan de zijkant
de keramische kookplaat|Na het uitschakelen blijft de kookwekker tikken.|de klem voor het inbouwframe
het gasfornuis|De grote pit valt uit zodra ik de kleine aansteek.|de pannendrager voor de wok
de afzuigkap|Alleen als het licht aanstaat verandert het toerental vanzelf.|het schuiflipje van het filterframe
de plafondafzuiging|Na het inschakelen reageert de afstandsbediening een minuut lang nergens op.|de batterijklep
de amerikaanse koelkast|De ijsblokjesbak loopt vol, maar draait niet leeg.|de afdekking van het ijsvak
de koelkast|De temperatuur loopt op zodra het onderste vak helemaal volstaat.|het melkflessenrek
de tafelmodelkoelkast|Na een stroomonderbreking onthoudt de thermostaat de instelling niet.|de steun voor het bovenrek
de vrieskast|Met de snelvriesknop aan wordt het bovenste vak minder koud.|het handgreepplaatje
de vrieskist|De lamp in de klep gaat ook bij een open klep steeds aan en uit.|het mandophangpunt
de wijnkoelkast|De bovenste zone blijft op dezelfde temperatuur als de onderste staan.|de aluminium legger
de bonenmachine|De tweede espresso na het opstarten is steeds halfvol.|het lekrooster
de espressomachine|Bij heet water geeft de machine een melding, bij koffie gaat het goed.|de tuit voor heet water
de koffiemolen|De timer telt door terwijl de bonen pas na een tik beginnen te vallen.|de antistatische opvangbeker
de steelstofzuiger|Met de kleine zuigmond gaat hij meteen uit op de hoge stand.|de wandlaadbeugel
de robotstofzuiger|Na een onderbreking start hij de schoonmaak telkens in dezelfde hoek.|het voorwieltje
de waterstofzuiger|Tijdens het legen loopt er water terug onder het motorhuis.|de vlotterhouder
de ventilator|De draaistand werkt alleen op het hoogste toerental.|de voetkoppeling
de luchtreiniger|De aanduiding voor de luchtkwaliteit verdwijnt na het wisselen van stand.|het voorpaneel
de luchtontvochtiger|Het toestel meldt een volle bak zodra ik de continue stand kies.|het passtuk voor de afvoerslang
de keukenmixer|Het programma voor zwaar deeg start alleen als de kom leeg is.|de spatkap
de staafmixer|Bij de turbostand wordt het handvat warm zonder dat het mes versnelt.|de gardeaandrijving
de broodmachine|Het deeg staat stil tijdens de eerste kneedfase.|het dubbele kneedblad
de airfryer|Als ik de lade even open, springt de ingestelde tijd terug naar nul.|de klikbeugel van de mand
de tafelgrill|Bij het voorverwarmen gaat het controlelampje pas aan als de platen afkoelen.|de uitneembare vetopvang
de sapcentrifuge|Met een volle perskegel schakelt de machine ineens naar de lage stand.|de schenktuit
de koel-vriescombinatie|Na de vakantie schakelt de bovenste ruimte alleen nog naar de spaarstand.|de scharnierafdekking
de inbouwvaatwasser|De vloerprojectie staat aan terwijl het programma nog moet starten.|de plintgeleider
de afwasmachine|De waterinlaat blijft lopen na het overslaan van de voorspoeling.|het dopje van het filterscherm
de bakoven|Het display geeft de eindtijd aan vóór het programma gestart is.|de glasstrip van de handgreep
de wasautomaat|De temperatuurkeuze wordt gewist zodra ik extra spoelen selecteer.|het afdekplaatje van het pompfilter
de dweilrobot|Het reservoir blijft vol terwijl de doek wel ronddraait.|het kliksysteem van de dweilplaat
de industriële koffiemachine|De spoelcyclus begint opnieuw zodra de machine weer op temperatuur is.|het matje voor de kopjeswarmer
""".strip()

# Elke regel beschrijft een concrete klantvraag. Groepen benoemen intentfamilies
# voor kwaliteitscontrole. Die namen worden nergens in de mail opgenomen.
INTENTIES = {
    "klantenservice": {
        "orientatie": """
Voordat we beslissen wil ik weten of er een onderzoekstarief geldt als we daarna stoppen.
Is er een lijst met apparaten waarvoor jullie een richtprijs afgeven? Wij zijn nog aan het vergelijken.
Welke gegevens hebben jullie nodig om vooraf te zeggen of reparatie meestal de moeite loont?
Hoe rekenen jullie voorrijkosten als we met meerdere bewoners tegelijk advies vragen?
Kunnen jullie uitleggen welke werkzaamheden standaard bij de diagnoseprijs horen?
""",
        "voorwaarden": """
Valt een toestel uit een bedrijfskeuken onder dezelfde voorwaarden als bij particulier gebruik?
Kunnen jullie aan de hand van de productcode vertellen of jullie dit soort toestellen aannemen, ook als het aankoopbewijs weg is?
Wat zijn jullie spelregels voor een toestel dat eerder door de eigenaar zelf is opengemaakt?
Hoe werkt het bij jullie als een buur het apparaat namens de eigenaar brengt?
Kan ik ergens nalezen welke brand- of waterschade jullie uitsluiten van onderzoek?
""",
        "proces": """
Waar kan ik alvast lezen hoe een bezoek werkt en welke voorbereidingen jullie gewoonlijk vragen?
Kan ik vooraf een beeld krijgen van de gemiddelde wachttijd in {plaats}? Ik kijk nog of ik überhaupt wil boeken.
Hebben jullie een inleverpunt dat met een grote bakfiets te bereiken is?
Welke informatie heeft jullie helpdesk nodig bij een toestel dat we tweedehands hebben gekregen?
Mijn ouders hebben geen e-mailadres. Hoe loopt de communicatie bij jullie als ik alleen als contactpersoon optreed?
""",
        "onduidelijk": """
Ik heb van de receptie dit adres gekregen. Ze zeiden alleen dat er nog iets openstond. Kunnen jullie eerst vragen wie dit dossier heeft?
Ik mail namens iemand anders en weet niet of het om een toestel, een bestelling of een bezoek gaat. Wat moet ik navragen?
Onder dit bericht staat een oud verhaal. Zelf weet ik nog niet wat de bedoeling is. Wie kan me helpen uitzoeken wat ik moet aanleveren?
Mijn collega zegt dat dit voor jullie is, alleen heeft ze niet gezegd welke hulp ze nodig heeft. Kunnen jullie mij even bellen?
Ik heb geen dossier of voorwerp doorgekregen. Er zou iets met een aanvraag zijn. Kunnen jullie helpen bepalen bij wie ik begin?
""",
        "twee_gelijkwaardige_verzoeken": """
Ik heb twee losse dingen. De betaling is volgens mij dubbel afgeschreven en het bezoek dat op {dag} is geboekt moet naar {andere_dag}. Beide zaken zijn even dringend.
Ik wil tegelijk een nieuw bezoek aanvragen voor {apparaat} en een bedrag van een eerdere nota terugvragen. Kunnen jullie voor allebei een zaak openen?
Kunnen jullie de al geplande afspraak verzetten én me helpen {onderdeel} los te bestellen? Dit zijn twee aparte vragen die vandaag allebei geregeld moeten worden.
Kunnen jullie eerder herstel opnieuw bekijken en daarnaast een factuur op een ander adres zetten? Ik heb voor allebei apart hulp nodig.
Een los onderdeel ontbreekt in mijn levering en mijn eerdere onderhoud is niet goed uitgevoerd. Ik wil beide dossiers tegelijk aankaarten.
""",
    },
    "nieuwe_reparaties": {
        "eerste_bezoek": """
Voor deze storing is nog niemand geweest. Ik wil graag een eerste bezoek aanvragen.
We hebben nog geen reparatie afgesproken. Kunnen jullie iemand sturen om te onderzoeken wat er mis is?
Ik wil nu een opdracht aanmaken om {apparaat} te laten maken. Er staat nog geen bezoek in de agenda.
Kunnen jullie vast een nieuwe serviceaanvraag voor dit toestel openen? Dan hoor ik wel welke gegevens er verder nodig zijn.
We willen dat iemand hier ter plekke een eerste diagnose stelt en de reparatie opstart.
""",
        "na_orientatie": """
Bedankt voor de reactie met de voorwaarden. Ik ga akkoord met het onderzoek en wil hiervoor een eerste bezoek boeken.
Ik heb lang afgewacht, maar wil nu dat jullie het toestel komen onderzoeken. Willen jullie de reparatie in behandeling nemen?
De eigenaar geeft nu toestemming. Kunnen jullie contact opnemen om voor het eerst iemand voor dit apparaat in te plannen?
Ik heb net de kosten met mijn huisgenoot besproken. Laat de technicus maar komen voor deze aanvraag.
Uw collega gaf gisteren alleen een prijsindicatie. Hierbij bevestig ik dat ik een nieuwe reparatie wil laten starten.
""",
        "ander_toestel": """
Jullie waren eerder voor een ander apparaat bij ons. Nu wil ik voor {apparaat} een apart, eerste onderzoek laten boeken.
De vorige klus is afgerond. Dit gaat om een ander toestel waarvoor ik een nieuwe aanvraag wil indienen.
De betaling voor het oude apparaat is geregeld. Kunnen jullie een nieuw dossier maken voor het toestel dat ik hieronder beschrijf?
Er staat al een bezoek in voor het buurhuis. Voor dit adres wil ik los daarvan een eerste onderzoek inplannen.
We hebben jullie nummer via een oude reparatie. Voor de huidige storing is nog geen monteur gevraagd. Willen jullie die aanvraag aannemen?
""",
        "aanleveren": """
Ik wil het toestel graag bij jullie afgeven voor een reparatie die nog niet is aangemeld. Willen jullie die klus vast aanmaken?
Ik breng {apparaat} zelf. Kunnen jullie een werkbon openen zodat iemand het voor het eerst nakijkt?
De verhuurder wil geen huisbezoek maar gaat akkoord met onderzoek in de werkplaats. Kunnen jullie die nieuwe reparatie aanmelden?
Ik wil dit apparaat voor onderzoek naar de werkplaats sturen. Kunnen jullie deze serviceaanvraag registreren?
Ik kan het draagbare toestel laten ophalen. Willen jullie een nieuwe reparatieopdracht aanmaken en laten weten hoe ophalen werkt?
""",
        "lichte_constraints": """
Ik ben bereikbaar via dit adres. Zet voor deze storing graag een eerste bezoek in het systeem, liefst na vieren.
Een huisbezoek kan alleen als mijn partner thuis is. Kunnen jullie me benaderen om voor dit nieuwe defect een eerste afspraak te maken?
Er is nog geen bezoek geboekt. Willen jullie een reparatieverzoek registreren voor onze woning in {plaats}?
Bij het plannen heeft {dag} mijn voorkeur. Willen jullie eerst een nieuwe aanvraag voor dit defect opnemen?
Mijn aankoopbewijs is kwijt, maar ik wil het toestel betaald laten onderzoeken. Kunnen jullie een nieuwe opdracht openen?
""",
    },
    "planning": {
        "verplaatsen": """
Er staat al een bezoek voor {dag}. Kan dezelfde monteur op {andere_dag} komen?
Ik heb intussen een bevestiging maar ben op de afgesproken ochtend weg. Willen jullie het bezoek naar de middag schuiven?
Mijn afspraak staat in het systeem. Kunnen jullie het tijdvak omruilen met de eerstvolgende avondoptie?
Ik vroeg bij de boeking om een ochtend. Inmiddels is alleen de middag haalbaar. Kunnen jullie dat in de bestaande afspraak aanpassen?
Het bezoek is gisteren bevestigd. Door een dienstwissel kan ik op {dag} niet thuis zijn. Graag verplaatsen naar {andere_dag}.
""",
        "tijd_en_bevestiging": """
Willen jullie de tijd doorgeven voor het bezoek dat al op {dag} staat? De bevestiging noemt alleen de dag.
Ik klikte per ongeluk op afwijzen in de bevestigingsmail. De afspraak op {dag} gaat voor mij gewoon door.
Het bezoek is geboekt. Kunnen jullie zien of de monteur vóór twaalf uur of erna langskomt?
Mijn agenda heeft twee verschillende tijden voor dezelfde geboekte afspraak. Willen jullie de juiste tijd bevestigen?
De afspraak op {dag} staat nog goed. Kunnen jullie een seintje geven als de monteur onderweg is?
""",
        "annuleren": """
De verhuurder regelt het inmiddels zelf. Willen jullie het eigen bezoek dat voor {dag} geboekt staat uit de agenda halen?
We zijn op het moment van de bestaande afspraak uit de woning. Kunnen jullie die afspraak annuleren?
Graag het bevestigde bezoek schrappen. Ik meld me weer als ik een nieuwe datum nodig heb.
Ik zie per ongeluk twee afspraakbevestigingen voor hetzelfde toestel. Laat alleen het bezoek op {dag} staan.
De afspraak van {dag} kan vervallen. Het toestel is intussen vervangen en hoeft niet meer bekeken te worden.
""",
        "toegang": """
Voor de afspraak die al ingepland is moet de technicus via het hek naast de garage naar binnen.
We verwachten de monteur op {dag}. De huisbel is stuk. Willen jullie noteren dat de monteur bij aankomst moet bellen?
Bij het geboekte bezoek kan de monteur de sleutel bij de receptie halen. Willen jullie dat op de afspraak zetten?
Het apparaat staat nu in het bijgebouw. Vermeld voor de al ingeplande afspraak dat toegang via de binnenplaats loopt.
Kunnen jullie in de bevestigde boeking bij het bezoekadres een toevoeging van het huisnummer opnemen?
""",
        "monteur_onderweg": """
De afspraak was voor deze ochtend ingepland. Kunnen jullie zien of hij uitloopt?
Ik wacht op het bezoek dat vanmiddag al gepland staat. Kunnen jullie aangeven of de route vertraging heeft?
Volgens de bevestiging zou de monteur er al zijn. Is deze afspraak nog voor vandaag ingepland?
Ik moet over een uur weg. Krijgen jullie de monteur voor mijn bevestigde afspraak nog binnen dit tijdvak?
De monteur had ons gebeld voor de geboekte afspraak maar ik miste de oproep. Willen jullie laten weten of het tijdslot nog geldt?
""",
    },
    "nazorg": {
        "zelfde_defect_terug": """
Het probleem waarvoor jullie het toestel vorige week gemaakt hebben is terug. Kunnen jullie het herstel opnieuw controleren?
De storing was na jullie reparatie een dag weg. Nu gebeurt exact hetzelfde weer. Ik wil het eerdere werk laten nakijken.
Jullie monteur had deze klacht verholpen, maar vanaf vanmorgen is ze terug. Graag opnieuw bekijken onder die werkbon.
Na het vorige herstel leek het in orde. Bij de tweede beurt kwam het oude defect terug. Willen jullie deze klus heropenen?
De technicus dacht dat het klaar was. Nu komt dezelfde melding weer terug. Kunnen jullie de vorige reparatie opvolgen?
""",
        "gevolg_van_herstel": """
Sinds jullie de machine hebben teruggezet trilt de omkasting mee. Kunnen jullie controleren wat er bij het vorige bezoek is veranderd?
Vóór het vervangen van het onderdeel werkte de timer nog. Kunnen jullie het uitgevoerde werk opnieuw beoordelen?
De storing uit de werkbon is verholpen, maar sinds jullie ingreep doet een andere stand het niet meer. Willen jullie dat onder dezelfde klus uitzoeken?
Het deksel sluit sinds jullie montage anders dan voorheen. Ik wil dat de monteur het resultaat van die klus nakijkt.
Na de reparatie door jullie is het toestel ineens hoorbaar luid. Kunnen jullie het eerdere werk controleren?
""",
        "onvolledig_herstel": """
Jullie bezoek is als klaar gemeld, maar de gemelde klacht is nooit weggeweest. Willen jullie dezelfde opdracht heropenen?
Bij het vorige bezoek werkte het toestel tijdens de proefbeurt. Thuis gebruik ik de gewone stand en daar is het nog stuk. Kunnen jullie dit oppakken als vervolg?
De werkbon is afgesloten terwijl de monteur aangaf dat een onderdeel van het herstel later nog zou gebeuren. Willen jullie het werk afmaken?
De reparatie is afgemeld, maar één van de twee klachten die op dezelfde werkbon stonden is blijven bestaan. Kunnen jullie het eerdere werk nalopen?
Het programma stopt nog op dezelfde plek als vóór jullie ingreep. Ik wil dat de reparatie wordt afgemaakt.
""",
        "garantie_op_uitgevoerd_werk": """
Op jullie reparatiebewijs staat garantie en het net herstelde probleem is terug. Kunnen jullie die reparatie opnieuw bekijken?
Deze klacht is drie weken geleden door jullie behandeld. Willen jullie controleren of het herstel onder de gegeven garantie kan worden uitgevoerd?
Ik heb de werkbon van het recente herstel. Hetzelfde defect is terug. Graag beoordelen binnen die eerdere klus.
De werkplaats stuurde het toestel na reparatie terug. Sindsdien werkt het probleem na een paar cycli opnieuw op. Kunnen jullie het herstelde deel opnieuw behandelen?
Het vervangen deel houdt er na twee weken weer mee op. Graag dit herstel opnieuw beoordelen.
""",
        "betwist_oplevering": """
In het rapport staat dat de storing tijdens de test weg was. Bij thuiskomst blijkt dat niet zo. Ik wil dat het afgeronde werk opnieuw wordt nagekeken.
De eerdere klus staat op opgelost terwijl het toestel hetzelfde blijft doen. Willen jullie de terugmelding aan de werkbon koppelen?
De reparateur zei dat ik een video moest sturen als het terugkwam. Hierbij meld ik dezelfde storing en vraag ik om controle van het eerdere werk.
De monteur heeft het mechanisme vastgezet maar het is alweer los. Willen jullie het vorige herstel nakijken?
Ik heb geen nieuwe afspraak te wijzigen. Het gaat om de kwaliteit van het werk dat gisteren is uitgevoerd. Kunnen jullie dat opnieuw beoordelen?
""",
    },
    "onderdelen": {
        "los_bestellen": """
Ik wil {onderdeel} graag als los onderdeel bestellen zodat ik het zelf kan monteren.
Verkopen jullie {onderdeel} afzonderlijk? Ik wil het ophalen zodra het klaar ligt.
Graag een bestelling opnemen voor {onderdeel}; ik heb zelf iemand die het kan plaatsen.
Kunnen jullie {onderdeel} opsturen naar {plaats}? De rest van het toestel heb ik gewoon nog.
Ik wil voor dit model {onderdeel} los kopen. Welke bestelcode moet ik gebruiken?
""",
        "passend_kiezen": """
Op de productfoto zie ik twee uitvoeringen van {onderdeel}. Willen jullie aan de hand van het serienummer aangeven welke past?
Ik heb alleen het oude exemplaar en het typeplaatje. Kunnen jullie helpen om {onderdeel} in de juiste variant te vinden?
Voor {onderdeel} staan er twee nummers in jullie lijst. Welke moet ik bestellen voor deze serie?
Is {onderdeel} van de opvolger ook passend? Ik wil uitsluitend het losse onderdeel bij jullie bestellen.
Ik zoek dezelfde maat als op mijn foto. Kunnen jullie de juiste uitvoering van {onderdeel} selecteren?
""",
        "voorraad": """
Kunnen jullie zien of {onderdeel} leverbaar is? Ik wil één exemplaar afhalen.
Ik zoek {onderdeel}. Als het origineel uit productie is, willen jullie dan een passend alternatief als los onderdeel aanbieden?
Ik wil weten of ik {onderdeel} vandaag los kan meenemen in plaats van te wachten op de volgende zending.
Kunnen jullie voor {onderdeel} de levertijd bij de groothandel opvragen?
Als {onderdeel} weer binnenkomt, willen jullie één exemplaar reserveren voor afhalen?
""",
        "zending_onderweg": """
De losse bestelling voor {onderdeel} staat bij jullie op verzonden. Hebben jullie een verzendcode?
Het pakket zou naar {plaats} gaan, maar ik zie geen statusupdate. Willen jullie nagaan waar {onderdeel} gebleven is?
Mijn bestelling van {onderdeel} staat op ophalen maar ik had bezorging gekozen. Willen jullie de leverwijze aanpassen?
In het ontvangstbericht staat één doos. Die is leeg aangekomen. Kunnen jullie {onderdeel} opnieuw toesturen?
Er waren twee losse onderdelen besteld en er zat er maar één bij. Willen jullie uitzoeken waar {onderdeel} is?
""",
        "ruilen": """
Het ontvangen onderdeel heeft een andere aansluiting. Willen jullie het ruilen voor de juiste versie van {onderdeel}?
Ik heb per ongeluk de verkeerde maat besteld. Kan ik omruilen voor {onderdeel} met het serienummer dat ik meestuur?
Het toegestuurde exemplaar is bij het uitpakken gebarsten. Graag een vervangend los exemplaar van {onderdeel} leveren.
Binnen de set zit een verkeerd exemplaar. Ik wil alleen {onderdeel} uit die levering laten omwisselen.
De bestelling gaat over {onderdeel}, maar de doos bevat iets anders. Willen jullie het bestelde exemplaar nasturen?
""",
    },
    "facturatie": {
        "kopie_en_specificatie": """
Kunnen jullie de definitieve factuur voor het uitgevoerde werk nogmaals sturen? Ik heb alleen de werkbon ontvangen.
Mijn administratie heeft de nota zonder bijlage gekregen. Willen jullie het factuurbestand opnieuw meesturen?
De nota vermeldt één totaalbedrag. Kunnen jullie de onderdelen, werkuren en btw apart specificeren?
Van de al betaalde reparatie heb ik een bewijs nodig voor declaratie. Willen jullie de factuur opnieuw sturen?
Willen jullie van de ontvangen e-factuur ook een leesbare pdf sturen?
""",
        "corrigeren": """
De al verstuurde factuur staat op de bewoner. Willen jullie de tenaamstelling corrigeren naar de vereniging?
Op de nota staat het oude adres. Graag een gecorrigeerde versie met het huidige factuuradres.
Het ordernummer ontbreekt op jullie nota. Willen jullie het toevoegen zodat de administratie de rekening kan boeken?
Jullie factuur vermeldt twee bezoeken terwijl de werkbon één bezoek laat zien. Willen jullie het bedrag controleren?
Er is een andere btw-code gebruikt dan in de opdracht. Kunnen jullie de ontvangen nota corrigeren?
""",
        "betaling_traceren": """
De nota is betaald en toch kregen we een herinnering. Kunnen jullie controleren waar de betaling op geboekt is?
Mijn bank toont een overschrijving voor de ontvangen rekening. Willen jullie bevestigen dat het bedrag verwerkt is?
We hebben per ongeluk het dossiernummer als betalingskenmerk gebruikt. Kunnen jullie de betaling aan de juiste factuur koppelen?
Het betaalverzoek voor de ontvangen nota opent niet meer. Willen jullie een nieuw betaalverzoek sturen?
We hebben een betalingsregeling afgesproken voor de openstaande rekening. Willen jullie bevestigen welke termijn er nog ontbreekt?
""",
        "terugbetalen": """
Het bedrag voor dezelfde nota is twee keer afgeschreven. Willen jullie één afschrijving terugbetalen?
De beloofde terugbetaling na correctie van de nota zie ik nog niet. Kunnen jullie de status bij de administratie controleren?
Het onderzoekstarief is vooraf betaald én staat nu opnieuw op de eindfactuur. Willen jullie het dubbele bedrag verrekenen?
We hebben een creditnota ontvangen, maar de bijbehorende betaling niet. Willen jullie die alsnog uitvoeren?
Ik heb een te hoog bedrag overgemaakt op deze factuur. Kunnen jullie het verschil terugstorten?
""",
        "betwisten": """
De rekening bevat een post voor werk dat volgens de werkbon niet is uitgevoerd. Willen jullie die post toelichten en zo nodig crediteren?
Onze boekhouding heeft de ontvangen factuur geweigerd omdat ze dubbel binnenkwam. Kunnen jullie aangeven welke versie geldig is?
Volgens de schriftelijke afspraak was de voorrijkost al afgerekend. Graag die regel op de bestaande nota controleren.
Ik zie twee verschillende vervaldata voor dezelfde rekening. Kunnen jullie aangeven welke datum geldt?
De factuur is aan een oud dossier gekoppeld. Willen jullie die administratief bij de juiste opdracht zetten?
""",
    },
}

PLAATSEN = ("Bunnik", "Castricum", "Dordrecht", "Etten-Leur", "Franeker", "Gorinchem", "Helmond", "IJsselstein",
            "Katwijk", "Maassluis", "Nijkerk", "Oegstgeest", "Panningen", "Renkum", "Sittard", "Tilburg",
            "Uden", "Veenendaal", "Wormerveer", "Zeist")
DAGEN = ("maandag", "dinsdag", "woensdag", "donderdag", "vrijdag")

# Afzenderperspectief en gebeurtenisdetails hangen los van de afdeling.
CONTEXTEN = (
    "Ik zet dit even op papier omdat ik overdag slecht bereikbaar ben.",
    "Mijn partner kan desgewenst de foto van het typeplaatje doorsturen.",
    "De gegevens op de kassabon zijn niet allemaal meer leesbaar.",
    "Ik lees jullie antwoord samen met mijn vader omdat ik dit namens hem regel.",
    "Als het nodig is kan ik het serienummer vanavond opzoeken.",
    "Ik had dit gisteren al genoteerd maar was vergeten het bericht te versturen.",
    "Bellen lukt op mijn werk niet altijd. Een reactie per mail komt wel aan.",
    "We delen de keuken met de benedenburen en hebben het toestel samen in gebruik.",
    "Mijn buur heeft een foto gemaakt van het etiket toen ik er zelf niet bij kon.",
    "De aansprakelijke persoon kan ik zo nodig aan jullie doorgeven.",
    "Het toestel is tweedehands gekocht, dus ik heb geen gegevens van de winkel.",
    "Na de verhuis staat het toestel weer op dezelfde plek in gebruik.",
    "Ik schrijf namens het kleine kantoor dat dit apparaat deelt.",
    "Mijn zus heeft van het typeplaatje alleen de bovenste regel kunnen lezen.",
    "Ik kan de informatie ook in een ander formaat opsturen als dat helpt.",
    "Ik schrijf voor mijn opa, die zelf alleen een vaste telefoon heeft.",
    "Bij de oorspronkelijke aanvraag was een ander mailadres in gebruik.",
    "Mijn man heeft de stukken thuis in een map en kan ze vanavond nakijken.",
    "Het apparaat wordt alleen op werkdagen gebruikt.",
    "De voordeur is overdag open voor de andere huurders van het gebouw.",
)
ONDERWERPEN = ("", "Re:", "FW:", "Even over {apparaat}", "{apparaat}", "Ter aanvulling", "Wie kan mij helpen?",
               "vraag van thuis", "bericht uit {plaats}", "doorgestuurd", "dit is het vervolg", "Fwd: vorige mail",
               "ter info", "mijn bericht van vandaag", "even checken", "nog open", "Mail over het toestel",
               "vraagje voor jullie", "kan iemand meekijken", "Wat is nu de bedoeling?", "Correctie op mijn bericht")
CITATEN = (
    "We hebben uw bericht ontvangen en voegen het toe aan de bestaande correspondentie.",
    "U vroeg vorige maand naar de tarieven. De informatiebrochure staat op onze website.",
    "Het bezoek van gisteren staat administratief als afgerond.",
    "U kunt een nieuwe aanvraag in het serviceportaal starten.",
    "De werkplaats heeft het toestel retour gemeld.",
    "De onderdelenbestelling staat klaar bij het afhaalpunt.",
    "Het betaalkenmerk staat op de laatste pagina van de nota.",
    "We missen nog een foto van het typeplaatje.",
    "De toegang loopt volgens de vorige melding via het plein.",
    "U hoeft het verzendbewijs alleen te bewaren tot de levering binnen is.",
)

# Aanvullingen preciseren de lopende vraag zonder een tweede opdracht te geven.
# Ook de variant zonder aanvulling blijft in de dataset.
DETAILS = {
    "orientatie": (
        "Ik wil de indicatie gebruiken om te besluiten of ik het toestel houd.",
        "Het gaat om een indicatie vooraf; we vergelijken nog met vervanging.",
        "Ik moet dit eerst overleggen met degene die de kosten draagt.",
        "Een bandbreedte is voldoende, zolang duidelijk is wat daarin wel en niet meetelt.",
    ),
    "voorwaarden": (
        "Ik wil dit graag weten voordat ik het toestel aanmeld.",
        "De vorige eigenaar heeft de papieren niet allemaal bewaard.",
        "Als er uitzonderingen gelden, hoor ik graag waar ik die kan nalezen.",
        "Het gaat me vooral om wat ik als aanvrager vooraf moet kunnen aantonen.",
    ),
    "proces": (
        "Ik wil eerst weten welke stappen er voor de eigenaar aan vastzitten.",
        "De persoon die het toestel gebruikt wil graag vooraf weten wat er van diegene verwacht wordt.",
        "Een link naar de uitleg is ook genoeg als dat sneller is.",
        "Ik probeer dit voor het eerst namens iemand anders te regelen.",
    ),
    "onduidelijk": (
        "Ik wil voorkomen dat ik straks over het verkeerde dossier reageer.",
        "De afzender van het oorspronkelijke verzoek kan ik nu niet bereiken.",
        "Het enige dat ik heb is de naam van deze afdeling in een doorgestuurd bericht.",
        "In mijn inbox kan ik geen eerdere bevestiging vinden.",
    ),
    "twee_gelijkwaardige_verzoeken": (
        "Als twee teams hiervoor nodig zijn, hoor ik graag wie welke vraag oppakt.",
        "Ik heb ze in één mail gezet omdat ik niet weet of er twee adressen zijn.",
        "De ene kwestie hoeft niet op de andere te wachten.",
        "Beide verzoeken staan los van elkaar, ook al gaan ze over hetzelfde huishouden.",
    ),
    "eerste_bezoek": (
        "Als onderzoek en herstel op dezelfde dag kunnen, heeft dat mijn voorkeur.",
        "Ik kan kort uitleggen wat we zelf al veilig gecontroleerd hebben.",
        "De ruimte rondom het toestel kan ik vrijmaken voordat iemand langskomt.",
        "Het maakt voor dit eerste onderzoek niet uit welke monteur komt.",
    ),
    "na_orientatie": (
        "De eerdere prijsopgave zit nog in deze draad.",
        "Ik ga akkoord met het afgesproken maximale bedrag voor de diagnose.",
        "We willen het toestel houden als herstel mogelijk is.",
        "U kunt de contactgegevens uit de eerdere offerte voor deze klus gebruiken.",
    ),
    "ander_toestel": (
        "De twee toestellen hebben op het typeplaatje een verschillend nummer.",
        "De oude werkbon is alleen de reden dat ik jullie adres nog heb.",
        "Gebruik voor deze aanvraag het andere toestelnummer dat ik straks bij de registratie opgeef.",
        "Het vorige dossier kan gesloten blijven.",
    ),
    "aanleveren": (
        "Ik hoor graag hoe ik het toestel kan aanleveren voor deze opdracht.",
        "Ik kan het serienummer bij het afgeven laten zien.",
        "Ik wil dat de opdracht op mijn eigen naam wordt geregistreerd.",
        "Ik zorg dat losse accessoires bij het aanleveren apart verpakt zijn.",
    ),
    "lichte_constraints": (
        "Een reactie met een beschikbaar tijdvak is voor mij voldoende.",
        "Stuur de bevestiging graag naar het adres waarmee ik nu mail.",
        "Als mijn voorkeursmoment niet kan, hoor ik graag wat de eerstvolgende optie is.",
        "Omdat het toestel wordt gedeeld, geef ik het tijdstip daarna ook aan de andere gebruiker door.",
    ),
    "verplaatsen": (
        "Een nieuwe bevestiging voor het aangepaste bezoek is voldoende.",
        "Houd graag dezelfde werkbon aan voor de gewijzigde datum.",
        "De contactgegevens van het bestaande dossier kloppen nog.",
        "Als er meer tijdvakken beschikbaar zijn, kan ik er vandaag een bevestigen.",
    ),
    "tijd_en_bevestiging": (
        "Mijn huisgenoot moet weten wanneer die de deur open kan doen.",
        "Ik heb het oorspronkelijke dossiernummer nog bij de hand.",
        "Het adres in de bevestiging is juist.",
        "Een tijdvak is voldoende; ik hoef het exacte aankomsttijdstip niet te weten.",
    ),
    "annuleren": (
        "Een bevestiging dat het tijdvak is vrijgegeven zou fijn zijn.",
        "De monteur hoeft voor deze boeking niet meer in de route te worden opgenomen.",
        "Ik laat het de andere bewoner weten zodra het uit de agenda is.",
        "De boeking stond op naam van dezelfde persoon die deze mail verstuurt.",
    ),
    "toegang": (
        "De bewoner die opendoet is zelf niet degene die deze mail stuurt.",
        "Het bezoekadres blijft verder gelijk.",
        "Willen jullie zorgen dat de monteur deze wijziging onderweg kan zien?",
        "De vorige toegangsgegevens kunnen uit de notitie worden gehaald.",
    ),
    "monteur_onderweg": (
        "Als het later wordt, kan ik mijn buur vragen om de deur open te doen.",
        "De afgelopen oproepen op mijn telefoon zijn niet van jullie nummer.",
        "Ik ben nog op het bezoekadres aan het wachten.",
        "De oorspronkelijke bevestiging staat nog in mijn inbox.",
    ),
    "zelfde_defect_terug": (
        "Ik kan een filmpje sturen waarop de teruggekeerde melding zichtbaar is.",
        "De oude werkbon is nog aanwezig en kan ik bij een controle laten zien.",
        "Het tijdstip waarop het terugkwam heb ik voor jullie genoteerd.",
        "Ik heb sinds het bezoek zelf geen onderdelen losgemaakt.",
    ),
    "gevolg_van_herstel": (
        "Ik kan foto’s van vlak vóór en vlak na de montage aanleveren.",
        "Het afwijkende gedrag staat niet op de oorspronkelijke werkbon.",
        "Ik heb het toestel uit voorzorg zo gelaten sinds de monteur vertrok.",
        "Het verschil is zichtbaar uit dezelfde hoek als op de foto bij de werkbon.",
    ),
    "onvolledig_herstel": (
        "Ik heb in huis precies dezelfde stand gebruikt als vóór het onderzoek.",
        "Ik heb nog de aantekeningen van wat bij het vorige bezoek is geprobeerd.",
        "De melding kwam voor het eerst al vóór de oplevering weer terug.",
        "Ik kan laten zien op welk moment het probleem bij normaal gebruik zichtbaar wordt.",
    ),
    "garantie_op_uitgevoerd_werk": (
        "Ik kan de werkbon met de datum van oplevering opnieuw meesturen.",
        "De reparatie is destijds als geheel door jullie werkplaats uitgevoerd.",
        "Ik heb sindsdien alleen het gewone onderhoud uit de handleiding gedaan.",
        "Het typeplaatje komt overeen met het nummer op de eerdere reparatiebon.",
    ),
    "betwist_oplevering": (
        "Ik wil dat mijn terugmelding aan het oorspronkelijke rapport wordt toegevoegd.",
        "De beschrijving in de oplevernotitie klopt op dit punt niet met wat ik zie.",
        "Op verzoek stuur ik de opname van de eerstvolgende beurt na oplevering.",
        "De fout verschijnt bij mij in dezelfde stand die tijdens de proef is gebruikt.",
    ),
    "los_bestellen": (
        "Een origineel exemplaar heeft mijn voorkeur als dat leverbaar is.",
        "Ik heb aan één exemplaar genoeg.",
        "Het losse deel mag zonder montage worden geleverd.",
        "Als er een minimale afname is, hoor ik graag hoeveel stuks dat zijn.",
    ),
    "passend_kiezen": (
        "Het oude onderdeel heb ik nog zodat ik de aansluiting kan vergelijken.",
        "Ik kan de maten opmeten vanaf het vaste bevestigingspunt.",
        "De kleur is voor mij minder belangrijk dan dat de bevestiging past.",
        "Bij twijfel kan ik ook een foto van de onderzijde sturen.",
    ),
    "voorraad": (
        "Een gebruikt exemplaar in goede staat mag voor mij ook.",
        "Ik kan wachten op de volgende levering indien nodig.",
        "Als er meerdere vestigingen zijn, kan ik ook elders afhalen.",
        "Een bericht bij binnenkomst is prima als er nog geen precieze datum is.",
    ),
    "zending_onderweg": (
        "Ik heb de verzendbevestiging nog, maar daarin staat geen scan van de vervoerder.",
        "Het adres dat ik bij de bestelling opgaf is nog actueel.",
        "De levering stond niet in het bericht van de pakketdienst van vanochtend.",
        "Ik heb bij het afhaalpunt al nagevraagd of er een doos op mijn naam stond.",
    ),
    "ruilen": (
        "De verpakking met het oorspronkelijke verzendlabel heb ik bewaard.",
        "Het verkeerde deel is nog niet gemonteerd.",
        "Ik kan desgewenst een foto van het ontvangen exemplaar opsturen.",
        "Een retourlabel bij de omruiling is voor mij het eenvoudigst.",
    ),
    "kopie_en_specificatie": (
        "Ik kan zo nodig het kenmerk uit het bankafschrift meesturen.",
        "Het document is nodig voor de afsluiting van de administratie.",
        "Mijn boekhouder vroeg om dezelfde nota met de gegevens volledig zichtbaar.",
        "De datum van het oorspronkelijke document mag gelijk blijven.",
    ),
    "corrigeren": (
        "Bevestig graag welk document ik uiteindelijk aan de boekhouding moet geven.",
        "De vermelde fout gaat alleen over de nota.",
        "Ik kan de correcte gegevens van het dossier desgewenst opnieuw doorgeven.",
        "De administratie heeft het oude document voorlopig apart gezet.",
    ),
    "betaling_traceren": (
        "Ik kan een betaalbewijs zonder overige bankgegevens meegeven.",
        "De rekening is voldaan vanaf een andere naam dan degene die het toestel aanmeldde.",
        "Ik wacht met een nieuwe betaling totdat duidelijk is hoe de eerste is verwerkt.",
        "De betaalomschrijving staat nog in het bankafschrift.",
    ),
    "terugbetalen": (
        "Het oorspronkelijke betalingskenmerk kan ik opnieuw doorgeven.",
        "Ik wil weten of de terugbetaling al onderweg is of nog moet worden verwerkt.",
        "De betaling waarmee dit verrekend moet worden staat op hetzelfde dossier.",
        "Graag een bevestiging van het bedrag dat in de administratie terugkomt.",
    ),
    "betwisten": (
        "Ik kan de versie die ik ontvangen heb samen met de werkbon meesturen.",
        "De rest van de afrekening kan ik wel plaatsen.",
        "De boekhouding houdt deze rekening open tot dit duidelijk is.",
        "Ik hoor graag hoe jullie de betreffende post hebben berekend.",
    ),
}
