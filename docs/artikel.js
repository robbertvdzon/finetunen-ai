const voorbeelden = {
  planning: {
    onderwerp: "Re: oven",
    mail: "De oven doet het sinds de reparatie weer niet. De monteur komt vrijdag terug. Kan dat maandag?",
    afdeling: "Planning",
    reden: "De klant wil een afspraak wijzigen die al bestaat."
  },
  nazorg: {
    onderwerp: "Re: oven",
    mail: "De oven doet het sinds de reparatie weer niet. Willen jullie de reparatie opnieuw bekijken?",
    afdeling: "Nazorg",
    reden: "De klant vraagt om opvolging van eerder uitgevoerd werk."
  },
  klantenservice: {
    onderwerp: "fw: vraagje",
    mail: "hoi hij doet t alweer niet. kan iemand ff mee kijken? weet niet meer wat er was afgesproken",
    afdeling: "Klantenservice",
    reden: "Een medewerker vraagt welk apparaat en welke klus de klant bedoelt."
  }
};

const knoppen = document.querySelectorAll("[data-voorbeeld]");
for (const knop of knoppen) {
  knop.addEventListener("click", () => {
    const voorbeeld = voorbeelden[knop.dataset.voorbeeld];
    for (const andere of knoppen) {
      andere.setAttribute("aria-pressed", String(andere === knop));
    }
    for (const veld of ["onderwerp", "mail", "afdeling", "reden"]) {
      document.getElementById(veld).textContent = voorbeeld[veld];
    }
    document.getElementById("route").classList.toggle("twijfel", knop.dataset.voorbeeld === "klantenservice");
  });
}

for (const knop of document.querySelectorAll(".copy")) {
  if (navigator.clipboard) {
    knop.hidden = false;
    knop.addEventListener("click", async () => {
      const code = knop.parentElement.querySelector("code");
      try {
        await navigator.clipboard.writeText(code.textContent);
        knop.textContent = "Gekopieerd";
      } catch {
        knop.textContent = "Selecteer de commando’s hieronder";
      }
    });
  }
}
