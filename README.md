# estatik-3d

3D-Elektrostatik-Simulator in Python (NumPy, PyVista, pytest). Lernprojekt rund um die
Pipeline **Q → D → E → U → C**, numerisch in Gegenrichtung gerechnet:
U vorgeben → φ → E = −∇φ → D = εE → Q als Fluss durch eine Hüllfläche → C = Q/U.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/pytest
```

Die Beispielskripte in `examples/` finden das Paket auch ohne Installation.

## Schritt 1: Gitter und Löser

- `estatik/grid.py`: `Grid3D(n=50, length=1.0)`, würfelförmiges Knotengitter, Abstand h = L/(n−1) in m.
- `estatik/solver.py`: `solve_potential(eps, fixed, fixed_values, h, rho=None, tol=1e-7)`
  löst ∇·(ε∇φ) = −ρ.
  - **Finite Volumen:** Für jede Kontrollzelle wird der Fluss von D durch ihre sechs Seitenflächen
    bilanziert. Das ist der Satz von Gauß im Kleinen.
  - **Variables ε:** Auf der Fläche zwischen zwei Knoten wird das harmonische Mittel
    2ε₁ε₂/(ε₁+ε₂) verwendet, also zwei halbe Zellen in Reihe. Dadurch ist die
    Normalkomponente von D an Materialgrenzen stetig.
  - **Iteration:** Rot-Schwarz-SOR, vektorisiert, mit optimalem ω = 2/(1+sin(π/(n−1))).
  - **Konvergenz:** Abbruch, wenn die größte Potentialänderung einer Iteration kleiner als
    `tol` × (größter Randwert) ist. Achtung: Die Änderung pro Iteration ist kleiner als der
    verbleibende Fehler, deshalb ist `tol` streng gewählt.
  - Die Außenflächen des Würfels liegen immer auf festem Potential (Dirichlet).
- Tests (`tests/test_solver.py`): linearer Plattenkondensator exakt, zwei Dielektrika in Reihe
  exakt, Konvergenzordnung 2 über eine konstruierte Lösung, innere Elektrode, Konvergenz-Flag.
- Demo: `.venv/bin/python examples/step1_solver_demo.py` zeigt eine Kugelelektrode in einem
  geerdeten Würfel mit halbseitigem Dielektrikum, Äquipotentialflächen und Konvergenzverlauf.
  Auf 50³ braucht der Löser etwa 120 Iterationen bzw. 0,4 s.

## Schritt 2: Kugelkondensator

Innere Kugel (r_i, Potential U) in geerdeter Kugelschale (r_a), dazwischen eps_r.

**Analytisch** (`estatik/spherical.py`, `SphericalCapacitor`):

| Stufe | Ergebnis |
|---|---|
| Q → D | D = Q / (4πr²), unabhängig vom Material |
| D → E | E = Q / (4π ε₀ε_r r²) |
| E → U | U = Q/(4π ε₀ε_r) · (r_a − r_i)/(r_a r_i) |
| U → C | C = 4π ε₀ε_r · r_a r_i / (r_a − r_i), für r_a → ∞: C = 4π ε₀ε_r r_i |

**Numerisch** (`SphericalCapacitor.simulate(n)`): U vorgeben → φ (Löser) → E = −∇φ → D = εE →
Q als Fluss von D durch eine Hüllkugel (`estatik/fields.py`, `region_flux`) → C = Q/U.
Der Fluss wird auf denselben Zellflächen berechnet, auf denen der Löser bilanziert. Deshalb ist
Q unabhängig vom Radius der Hüllkugel, das ist der Satz von Gauß auch im Diskreten.
Mit ε₀ statt ε ergibt derselbe Fluss die Gesamtladung, die E „sieht“: Q/ε_r.
Die Differenz ist die gebundene Polarisationsladung.

**Abweichung:** Auf 50³ liegt C numerisch etwa 5,6 % unter dem analytischen Wert. Die Kugeln
bestehen aus Würfel-Treppenstufen. Die innere wirkt etwas kleiner, die äußere etwas größer, und
der größere effektive Abstand senkt C. Mit feinerem Gitter sinkt die Abweichung
(30³: −11 %, 50³: −5,6 %, 100³: −3,8 %). Das Abbruchkriterium des Lösers spielt keine Rolle.

**Visualisierung:**
- `examples/step2_sphere_3d.py` zeigt eine Ansicht pro Stufe: φ, E, D gegen ε₀E (die Differenz
  ist P), freie Ladung div D, gebundene Ladung −div P und die Hüllkugel mit D·n.
- `examples/step2_capacitance.py`: Was ist Kapazität? Q(U)-Geraden (C als Steigung),
  C über r_a/r_i mit Grenzfall, D und E radial für ε_r = 1 und 3, Konvergenz, Merksätze.

## Feldlabor (interaktive 3D-Simulation)

Online: https://felixvutrinh-creator.github.io/estatik-3d/ (GitHub Pages, wird bei jedem Push auf `web/` neu veröffentlicht).

`web/feldlabor.html`: Punktladungen frei im Raum, mit der Maus verschiebbar. Feldlinien (RK4 entlang E),
Potential-Ebene mit Äquipotentiallinien, Kraftpfeile F = qE, Feldvektoren im Raum, Ladungen, die sich
anziehen bzw. abstoßen, und Probeladungen, die durchs Feld fliegen.
Werte in SI: |E| in V/m, φ in V, F in N; Abstände in cm, Ladungen in nC.

**Kapitel-Tab:** die Vorlesung 1.1 bis 1.17 als Liste. Ein Klick lädt die passende Szene und zeigt
in zwei, drei Sätzen, worauf man achten soll, dazu die Kernformeln und einen Vorschlag zum Ausprobieren.

**Kondensator-Modus** (Labor → Szene → Kondensator), ideal ohne Randfeld:
- Bauform Platte, Zylinder oder Kugel; U, Abstände und Radien per Regler.
- Füllung: ein Dielektrikum, zwei Schichten in Reihe, zwei Hälften parallel oder Metall im Spalt (Influenz).
- E- oder D-Linien; Flächen der Dielektrika zeigen die gebundene Ladung (blau zur +Elektrode, rot gegenüber).
- „Quelle abklemmen“ hält Q fest, dann ändern sich U und W mit der Geometrie.
- Karte mit C, Q, Teilspannungen, Feldstärken, Energie, Plattenkraft und Zug an der Grenzfläche.
- Formeln-Tab: der ganze Rechenweg Q → D → E → U → C mit eingesetzten Zahlen, plus Energie und Kraft.
- Gauß-Hülle als Quader, Zylinder oder Kugel: Fluss = eingeschlossene freie Ladung.
- Ebene zusätzlich als Energiedichte w = ½ E·D.

**Spiegelladung** (Labor → Szene → Spiegelladung): Punktladung q im Abstand a vor einer ebenen Grenze bei x = 0.
- Metallwand (geerdet): Feld links = q plus Spiegelladung q′ = −q, im Metall φ = 0. Die Wand zeigt die
  influenzierte Flächenladung σ(ρ) = −q·a / (2π (a² + ρ²)^{3/2}), die Karte die Bildkraft F = −q² / (16π ε₁ a²).
- Dielektrikum: Raum 1 wie q und q′ = (ε₁ − ε₂)/(ε₁ + ε₂)·q in ε₁, Raum 2 wie q″ = 2ε₂/(ε₁ + ε₂)·q am Ort von q in ε₂.
  Die Feldlinien liegen in der Ebene durch die Ladung und knicken an der Grenze: tan α₁ / tan α₂ = ε₁ / ε₂.
  D-Linien laufen alle durch, bei E-Linien ändert sich die Dichte um ε₁/ε₂ (sie enden oder beginnen auf der
  gebundenen Ladung der Grenze).
- Bild „Wirklich“, „Ersatz Raum 1“ oder „Ersatz Raum 2“: Im Ersatzbild ist die Hälfte abgedunkelt, in der es nicht gilt.
- Formeln-Tab: Rechenweg mit Zahlen, dazu α₁ und α₂ an der Grenze unter dem Mauszeiger.

**Bewegung** (Leiste unten rechts, in allen Szenen):
- ▶ Start / Pause (Leertaste), ↺ Zurück zum Startzustand (Taste R), ⟳ Schleife: Am Ende (Ladungen stoßen
  zusammen, erreichen Wand oder Rand, Probeladungen sind am Ziel) startet der Ablauf nach 1,2 s von vorn.
- „Probeladung“: Klick auf die Ebene setzt eine Probeladung und startet den Ablauf. Auch im Kondensator, dort fliegt
  sie von der + zur −Elektrode.
- „Ladungen bewegen“ aus: Die Ladungen bleiben stehen, nur die Probeladungen fliegen.
- Eine Ladung, die man verschiebt, startet nach „Zurück“ und in der Schleife an ihrem neuen Ort.

**Bewegte Szenen zu allen Kapiteln 1.1–1.17:** Beim Öffnen des Kapitels startet ein kurzer Film in Schleife.
Die Leiste zeigt dazu, was gerade passiert, mit Live-Werten. Gelbe Punkte laufen mit E die Feldlinien entlang.
Wer bei 1.1–1.3 eine Ladung zieht, Q oder R ändert oder eine Vorlage lädt, beendet den Film und hat wieder das freie Labor.
- 1.1 Ladungen: Elektronen wandern von einem neutralen Körper zum anderen. Q₁ = −Q₂ wächst in Paketen, die Summe bleibt 0.
- 1.2 Ladungsdichten: Die Wolke wird kleiner und größer, Q bleibt. ρ = Q/V ändert sich mit 1/R³ (feste Farbskala).
- 1.3 Coulomb: Der Abstand wächst auf 2r₀ und zurück. F₀/F und (r/r₀)² stehen nebeneinander und stimmen überein.
- 1.4 Feldstärke: Eine Probeladung fährt um den Dipol, der Pfeil zeigt F = qE an jedem Ort.
- 1.5 Überlagerung: Ein Punkt wandert durchs Feld, E₁ (orange) und E₂ (violett) hängen aneinander, die Summe E ist grün.
  In der Mitte heben sie sich auf.
- 1.6 Darstellung: Die Ebene fährt durch den Raum, Punkte laufen auf den Feldlinien von + nach −.
- 1.7 Potential: Auf der Höhenlandschaft läuft ein Punkt auf zwei Wegen von A nach B. ∫E·ds ist auf beiden gleich φ(A) − φ(B).
- 1.9 Flussdichte: Die Gauß-Hülle wächst. In der Wolke steigen Q_ein und ∮D·dA, danach bleibt der Fluss gleich.
- 1.10 Flächenladungen: Die Quader-Hülle wandert über die +Platte (Fluss Q) und dann über beide Platten (Fluss 0).
- 1.11 Leiteroberfläche: Überschussladung wandert in der Innenkugel nach außen, −Q sammelt sich auf der Außenkugel.
- 1.12 Influenz: Freie Elektronen im Metall wandern zur +Platte. Rechts bleiben positive Atomrümpfe, das
  gelbe Restfeld im Metall verschwindet.
- 1.13 Polarisation: Dipole im Dielektrikum drehen sich aus zufälligen Richtungen in Feldrichtung. Am Rand
  bleibt gebundene Ladung.
- 1.14 Sprungstellen: Punkte laufen über die Grenze und zeigen den Knick der Feldlinien.
- 1.15 Kapazitäten: Aufladen. Q und U wachsen gemeinsam, Q/U = C bleibt.
- 1.16 Energie: Quelle abgeklemmt, die Platten gehen auseinander und wieder zusammen. U und W steigen bei festem Q.
- 1.17 Kräfte: Die Grenzfläche wird zum kleineren ε gezogen, die Platten ziehen sich an (grüne Pfeile).

Messwerkzeuge:
- **Spannung U:** zwei Punkte A und B setzen; φ(A) − φ(B) und ∫E·ds entlang der Geraden stimmen überein (wegunabhängig).
- **Gauß-Hülle:** verschiebbare Kugel, ∮D·dA gegen die eingeschlossene Ladung (bei Ladungswolken über das exakte Linsenvolumen).
- **Kapazität:** für +Q/−Q als zwei Leiterkugeln (a = 1 cm) C = Q/U; für eine einzelne Ladung C gegen unendlich = 4πε a.
- **Medium:** ε_r-Regler; E, φ und Kräfte sinken, D bleibt gleich.
- **Ebene:** zeigt wahlweise φ, |E|, |D| oder die Raumladungsdichte ρ von Ladungswolken.
- **Höhenlandschaft:** die φ-Ebene als Gebirge, Höhe = Potential (nicht Ort). Positive Ladungen sind Berge,
  negative Trichter, Äquipotentiallinien sind Höhenlinien. Probeladungen (+) rollen bergab, Ladungen bleiben ziehbar.
- **Formeln-Tab:** alle Grundformeln (φ, E, D, ρ, U, F, W, C, Gauß) kompakt, darunter die Rechnung mit eingesetzten
  Zahlen für den Punkt P unter dem Mauszeiger. Klick auf die Ebene hält P fest, nochmal klicken löst ihn.
- **Karte-Tab:** alle Größen (ρ, σ, Q, D, P, ε, E, F, φ, U, C, w, W) als Karte mit Pfeilen und den Formeln, die sie
  verbinden. Die dicke Linie ist der Hauptweg Q → D → E → U → C. Antippen einer Größe zeigt Einheit, Bedeutung und
  in beiden Richtungen: „So bekommst du D“ und „Aus D folgt“, Rückwege gelb markiert (z. B. D → Q mit Q = ∮D·dA).
  Antippen eines Pfeils zeigt Hin- und Rückweg mit Erklärung und Standardfällen. Der Umschalter „Hinweg Q → C /
  Rückweg C → Q“ dreht alle Pfeile um und beschriftet sie mit der umgestellten Formel.
- **Menü einklappen:** Pfeil oben im Menü oder Taste H. Es gleitet zur Seite (am Handy nach unten), übrig bleibt
  eine schmale Leiste mit Kapitel, Labor und Formeln; ein Klick darauf öffnet das Menü direkt im passenden Tab.
  Die Szene rückt jeweils in die Mitte des freien Bereichs.
- **Ansichten** (oben rechts, Tasten 1 bis 3): **3D** schräg von oben (Startansicht der Szene), **Oben** als
  Vogelperspektive senkrecht auf die Ebene, **Seite** waagrecht, sodass die Ebene als Linie erscheint. Die Kamera fliegt
  sanft hin. Zoomen und Verschieben behalten die Ansicht, wer selbst dreht, verlässt sie.

Darstellung: Feld- und Spurlinien als echte Linien mit fester Pixelbreite und Kantenglättung (three.js `Line2`),
Probeladungen ziehen eine ausblendende Leuchtspur. Die Ebene rechnet mit 512 × 512 Punkten, die
Äquipotentiallinien sind geglättet. Beim Ziehen und während der Bewegung rechnet die Ebene in halber
Auflösung, danach wieder scharf.

Lokal starten (three.js kommt vom CDN, daher über einen Server statt als Datei öffnen):

```bash
python3 -m http.server 8765 --directory web
```

Dann http://localhost:8765/feldlabor.html öffnen.
