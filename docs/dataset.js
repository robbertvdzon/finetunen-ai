const regelLimiet = 20;
const sets = new Map();
const afdelingNamen = {
  klantenservice: "Klantenservice",
  nieuwe_reparaties: "Nieuwe reparaties",
  planning: "Planning",
  nazorg: "Nazorg",
  onderdelen: "Onderdelen",
  facturatie: "Facturatie"
};
const veld = Object.fromEntries(
  ["set", "zoeken", "filter", "aantal", "download", "antwoordknop", "rijen", "paginanummer", "vorige", "volgende"]
    .map(naam => [naam, document.getElementById(naam)])
);
let records = [];
let antwoorden = null;
let toonAntwoorden = false;
let pagina = 0;
let generatie = 0;

async function laad(naam) {
  if (!sets.has(naam)) {
    const response = await fetch(`data/${naam}.tsv`);
    if (!response.ok) throw new Error(response.statusText);
    const [kop, ...regels] = (await response.text()).trimEnd().split("\n");
    const kolommen = kop.split("\t");
    const volgorde = Object.fromEntries(kolommen.map((kolom, index) => [kolom, index]));
    const vervang = { n: "\n", t: "\t", r: "\r", "\\": "\\" };
    sets.set(naam, regels.map(regel => {
      const cellen = regel.split("\t");
      return Object.fromEntries(kolommen.map(kolom => [
        kolom, cellen[volgorde[kolom]].replace(/\\([ntr\\])/g, (_, teken) => vervang[teken])
      ]));
    }));
  }
  return sets.get(naam);
}

function afdeling(record) {
  return record.afdeling ?? (toonAntwoorden ? antwoorden.get(record.id) : "");
}

function maakRij(record) {
  const rij = document.createElement("tr");
  const mailcel = rij.insertCell();
  const id = mailcel.appendChild(document.createElement("small"));
  id.textContent = record.id;
  const details = mailcel.appendChild(document.createElement("details"));
  details.appendChild(document.createElement("summary")).textContent = record.onderwerp || "(Zonder onderwerp)";
  const tekst = details.appendChild(document.createElement("p"));
  tekst.textContent = record.mail;
  const preview = mailcel.appendChild(document.createElement("span"));
  preview.className = "preview";
  preview.textContent = record.mail.replace(/\s+/g, " ");
  details.addEventListener("toggle", () => { preview.hidden = details.open; });
  rij.insertCell().textContent = afdelingNamen[afdeling(record)] ?? "—";
  return rij;
}

function render() {
  const query = veld.zoeken.value.trim().toLocaleLowerCase("nl");
  const selectie = veld.filter.disabled ? "" : veld.filter.value;
  const gevonden = records.filter(record =>
    (!selectie || selectie === afdeling(record))
    && (!query || `${record.id} ${record.onderwerp} ${record.mail}`.toLocaleLowerCase("nl").includes(query))
  );
  const paginaAantal = Math.ceil(gevonden.length / regelLimiet);
  const begin = pagina * regelLimiet;
  veld.rijen.replaceChildren(...gevonden.slice(begin, begin + regelLimiet).map(maakRij));
  veld.aantal.textContent = `${gevonden.length.toLocaleString("nl-NL")} mails`;
  veld.paginanummer.textContent = paginaAantal ? `Pagina ${pagina + 1} van ${paginaAantal}` : "Geen mails gevonden";
  veld.vorige.disabled = pagina === 0;
  veld.volgende.disabled = pagina + 1 >= paginaAantal;
}

async function nieuweSet() {
  const huidigeGeneratie = ++generatie;
  const naam = veld.set.value;
  records = [];
  toonAntwoorden = false;
  pagina = 0;
  veld.filter.value = "";
  veld.filter.disabled = naam === "eindtest";
  veld.antwoordknop.hidden = naam !== "eindtest";
  veld.antwoordknop.disabled = true;
  veld.antwoordknop.textContent = "Toon antwoorden";
  veld.download.href = `data/${naam}.tsv`;
  render();
  veld.aantal.textContent = "Mails laden…";
  try {
    const data = await laad(naam);
    if (huidigeGeneratie !== generatie) return;
    records = data;
    veld.antwoordknop.disabled = false;
    render();
  } catch {
    if (huidigeGeneratie === generatie) veld.aantal.textContent = "Laden mislukt. Open de tabel via de downloadlink.";
  }
}

veld.antwoordknop.addEventListener("click", async () => {
  const huidigeGeneratie = generatie;
  veld.antwoordknop.disabled = true;
  try {
    antwoorden ??= new Map((await laad("eindtest-antwoorden")).map(row => [row.id, row.afdeling]));
    if (huidigeGeneratie !== generatie) return;
    toonAntwoorden = !toonAntwoorden;
    veld.filter.disabled = !toonAntwoorden;
    veld.antwoordknop.textContent = toonAntwoorden ? "Verberg antwoorden" : "Toon antwoorden";
    pagina = 0;
    render();
  } catch {
    if (huidigeGeneratie === generatie) veld.aantal.textContent = "De antwoordsleutel kon niet worden geladen.";
  } finally {
    if (huidigeGeneratie === generatie) veld.antwoordknop.disabled = false;
  }
});

document.querySelector("form").addEventListener("submit", event => event.preventDefault());
veld.set.addEventListener("change", nieuweSet);
veld.zoeken.addEventListener("input", () => { pagina = 0; render(); });
veld.filter.addEventListener("change", () => { pagina = 0; render(); });
veld.vorige.addEventListener("click", () => { pagina--; render(); });
veld.volgende.addEventListener("click", () => { pagina++; render(); });
const parameters = new URLSearchParams(location.search);
const gevraagdeSet = parameters.get("set");
if (["train", "validatie", "eindtest"].includes(gevraagdeSet)) veld.set.value = gevraagdeSet;
veld.zoeken.value = parameters.get("q") || "";
nieuweSet();
