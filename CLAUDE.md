# estatik-3d

3D-Elektrostatik-Simulator in Python (NumPy, PyVista, pytest) auf einem MacBook. Lernprojekt.

## Über mich
E-Technik, 1. Semester. Elektrostatik-Klausur am 10.12.2026.
Ich will von Grundprinzipien aus verstehen und erst selbst rechnen, bevor ich Lösungen sehe.

## Fokus
Die Pipeline Q -> D -> E -> U -> C.

## Arbeitsweise
- Du darfst den gesamten Code schreiben.
- Immer nur ein Schritt, warte auf mein OK.
- Bei jeder Geometrie rechne ICH zuerst die Pipeline analytisch. Frag jede Stufe einzeln ab, gib erst Hinweise, dann die Lösung.
- Danach implementierst du die numerische Gegenrichtung:
  U vorgeben -> phi -> E = -grad phi -> D = eps*E -> Q als Fluss durch eine Hüllfläche -> C = Q/U.
- Vergleiche analytisches und numerisches C und erkläre die Abweichung.
- Visualisiere pro Stufe, was passiert (Isoflächen, Feldvektoren, Hüllfläche).
- Wenn ich falsch liege, sag es direkt.

## Schritte
1. Setup, 3D-Gitter, Solver für variables eps mit Konvergenzkriterium
2. Kugelkondensator
3. Plattenkondensator inklusive Einfluss der Randfelder auf C
4. Plattenkondensator mit zwei Dielektrika: Reihe und parallel
5. Bonus: W = 1/2 C U^2 gegen das Integral von 1/2 eps E^2 prüfen
6. Später: Desktop-Software mit schöner GUI (Geometrie wählen, U/eps einstellen, Pipeline-Stufen interaktiv in 3D ansehen). Die Physik-Module bleiben GUI-unabhängig, damit die GUI nur noch darauf aufsetzt.

## Code
- SI-Einheiten, Einheiten in Docstrings.
- Solver vektorisiert, keine Python-Schleifen über Gitterpunkte.
- Gittergröße konfigurierbar, Standard 50^3.
- Virtuelle Umgebung in .venv.
- Tests mit pytest gegen analytische Lösungen.
- Nach jedem abgeschlossenen Schritt: Tests ausführen, README ergänzen, Commit.

## Stand
Diesen Abschnitt nach jedem Schritt aktualisieren.
- Schritt 1 erledigt: Grid3D, solve_potential (FV, harmonisches eps-Mittel, Rot-Schwarz-SOR), 6 Tests grün, Demo in examples/.
- Schritt 2 erledigt: Kugelkondensator analytisch (User hat Pipeline gerechnet, Schwächen: Linien- vs. Hüllintegral, Vorzeichen beim Einsetzen der Grenzen, C hängt nicht von Q/U ab, Grenzwert r_a -> unendlich) und numerisch (Gauß-Kugel, C -5,6 % auf 50^3 wegen Treppenstufen). Visualisierungen in examples/step2_*.py.
- Feldlabor (web/feldlabor.html, online auf GitHub Pages): Nachschlagewerk zur Vorlesung, kein Übungsgerät. Kapitel-Tab 1.1–1.17, Kondensator-Modus (ideal, Platte/Zylinder/Kugel, Reihe/parallel/Metall), Spiegelladung (Metallwand, Dielektrikum mit Brechung, Ersatzbilder), Bewegungsleiste mit Start/Pause, Zurück, Schleife, Formeln-Tab mit Rechenweg, Karte-Tab (Größen als Mindmap mit Formel-Pfeilen). Menü zur Seite einklappbar (Leiste mit Kapitel/Labor/Formeln, Taste H), Ansichten 3D/Oben/Seite (Tasten 1–3), Linien als Line2 mit Pixelbreite, Ebene 512². Bewegte Szenen (Filme) zu allen Kapiteln 1.1–1.17, z. B. Ladungstrennung, Wolke atmet, Abstand 2r₀, Vektoraddition, zwei Wege über die Potentiallandschaft, Influenz-Elektronen, Dipole drehen; Punkte laufen entlang der Feldlinien. Eingriff in 1.1–1.3 beendet den Film.
- Nächster Schritt: 3, Plattenkondensator mit Randfeldern. Zuerst rechnet der User analytisch.
