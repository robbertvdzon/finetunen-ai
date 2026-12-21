"""Haal gelabelde voorbeelden op uit de trainingsmails, zonder evaldata te indexeren."""

from collections import Counter, defaultdict
from math import log, sqrt
import re

from grensmails import contrastmails
from proef import AFDELINGEN, lees

RAG_VARIANTEN = ("nabij", "per-afdeling")
AANTAL_VOORBEELDEN = 6


def kenmerken(mail):
    woorden = re.findall(r"[^\W\d_]{2,}", (mail["onderwerp"] + " " + mail["mail"]).casefold())
    gewichten = Counter({("woord", woord): 2.0 for woord in woorden})
    gewichten.update(("paar", a, b) for a, b in zip(woorden, woorden[1:]))
    for woord in set(woorden):
        begrensd = f"^{woord}$"
        for i in range(len(begrensd) - 2):
            gewichten[("trigram", begrensd[i:i + 3])] += 0.25
    return gewichten


def familie(mail):
    if "scenario" in mail:
        return mail["scenario"]
    _, _, vraag, afdeling = mail["id"].split("-", 3)
    return (vraag, afdeling)


class Voorbeeldzoeker:
    def __init__(self):
        # Alleen trainingsbronnen. De index gebruikt onderwerp en mailtekst.
        self.mails = lees("train") + contrastmails()
        kenmerken_per_mail = [kenmerken(mail) for mail in self.mails]
        frequenties = Counter(k for vector in kenmerken_per_mail for k in vector)
        self.idf = {
            k: 1 + log((1 + len(self.mails)) / (1 + aantal))
            for k, aantal in frequenties.items()
        }
        self.postings = defaultdict(list)
        for index, vector in enumerate(kenmerken_per_mail):
            gewichten = self.gewogen(vector)
            norm = sqrt(sum(w * w for w in gewichten.values())) or 1
            for k, gewicht in gewichten.items():
                self.postings[k].append((index, gewicht / norm))

    def gewogen(self, vector):
        return {k: aantal * self.idf[k] for k, aantal in vector.items() if k in self.idf}

    def zoek(self, mail, variant):
        score = defaultdict(float)
        for k, gewicht in self.gewogen(kenmerken(mail)).items():
            for index, gewicht_in_mail in self.postings[k]:
                score[index] += gewicht * gewicht_in_mail
        volgorde = sorted(range(len(self.mails)), key=lambda index: (-score[index], index))
        gekozen = []
        gebruikt = set()
        for index in volgorde:
            kandidaat = self.mails[index]
            groep = familie(kandidaat) if variant == "nabij" else kandidaat["afdeling"]
            if groep in gebruikt:
                continue
            gebruikt.add(groep)
            gekozen.append(kandidaat)
            if len(gekozen) == AANTAL_VOORBEELDEN:
                break
        if variant == "per-afdeling" and gebruikt != set(AFDELINGEN):
            raise ValueError("Er ontbreekt een afdeling in de voorbeeldindex")
        # Zet het best passende voorbeeld vlak voor de nieuwe mail.
        return list(reversed(gekozen))
