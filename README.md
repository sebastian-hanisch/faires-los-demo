# Gleiche Chancen, ungleiche Teams – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-faires-los-demo.streamlit.app/)**

Stück der Reihe „Probabilistische Methode“ (Themenfeld „Zufall als Verfahren“) in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine
Learning“. Leitfragen der Reihe: **Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?**

Ein Schichtlos: n Personen, vier Schichtarten (Früh, Tag, Spät, Nacht) mit je n/4 Plätzen, jede Person genau eine Schicht. Gegeben ist die zugesagte Chance jeder
Person auf jede Schichtart. Ein exaktes Los trifft jede Chance genau und hält in jeder Ziehung alle Plätze. Vier Regeln tun das; gezeigt wird, wie verschieden
sie die Zahl unbeliebter Schichten eines **Teams** streuen. Alle Chancen, Personen und Teams sind ausgedacht. Ein Los heißt hier **fair**, wenn jede Person genau
ihre zugesagte Chance hat; über Gruppen sagt das nichts.

## Warum dieses Problem

Auf der Seite „Ein Weg je Auftrag“ der Reihe hält eine Gassenlast beim Würfeln der Wege ihre LP-Grenze nur im Mittel. Hier sind die Grenzen hart. Unabhängiges
Würfeln trifft bei 48 Personen alle vier Platzzahlen zugleich nur in 0,30 bis 0,93 % der Ziehungen (vier Beispiel-Lose, Zufalls-Seed 1). Ein exaktes Los schafft
das immer, legt aber nicht fest, was ein Team bekommt.

## Kernbefund

Gemittelt über alle Teams der Größe k (Quotient der Mittel) ist bei **jedem** exakten Los die Varianz der Teamzahl (n−k)/(n−1)-mal so groß wie beim unabhängigen
Würfeln. Welches Team wie weit abliegt, legt die Zusage nicht fest. Bei 48 Personen mit gleichen Chancen und den zwei unbeliebten Schichtarten Spät und Nacht,
den beiden letzten in der Reihenfolge der Regel, gibt die feste Regel dem Team der Nummern 1 bis 24, die sie zuerst abarbeitet, in jeder Ziehung entweder 24
unbeliebte Schichten oder keine (Streuungszahl R = 24) und dem Team jeder zweiten Nummer in jeder Ziehung genau 12. Zum Nachrechnen: Beim unabhängigen
Würfeln ist die Varianz dieser Teamzahl 24 · 0,25 = 6; unter der festen Regel hat das Team 0 oder 24, je mit Wahrscheinlichkeit 1/2, die Varianz ist 144, und
R = 144/6 = 24. Wären Früh und Nacht unbeliebt, bekäme
das Team 1 bis 24 immer genau 12. Unter 200 anderen ausgelosten, dann festen Bearbeitungsfolgen liegt dasselbe Team im Median bei 0,17. Bei abhängigem Runden mit
ausgelostem Kreis hat bei gleichen Chancen jedes 24er-Team genau 24/47 ≈ 0,51. Nummern und Schichtfolge vorab auszulosen stellt gleiche Personen gleich, aber
nicht jedes Team: Bei zwei Personenarten (Chancen 35/35/15/15 % und umgekehrt) und einem Team, das genau eine Art ist, wächst R in der gespeicherten Reihe mit
n (n = 4 / 8 / 12 exakt: 1,05 / 1,13 / 1,32; n = 24 / 48 / 96 als Stichproben: 2,07 / 3,65 / 6,89).

## Modell

Zugesagt ist y_ij (Chance von Person i auf Schichtart j; Zeilensumme 1, Spaltensumme n/4), im Kern ganzzahlig Y_ij mit gemeinsamem Nenner D. Für eine Menge U
unbeliebter Schichtarten (Nacht oder Spät und Nacht) und ein Team G ist Z die Zahl der Teammitglieder mit einer Schicht aus U, und die **Streuungszahl**
R(G) = Var(Z) / Σ_{i∈G} p_i (1 − p_i), p_i = Σ_{j∈U} y_ij. Der Nenner ist die Varianz beim unabhängigen Würfeln (das die Platzzahlen nicht einhält). Die
Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

Familien (alle ausgedacht): **gleiche Chancen** (jede 25 %), **zwei Arten** (halbe Belegschaft 35/35/15/15 %, die andere 15/15/35/35 %; Nummerierung nach Art,
abwechselnd oder zufällig durchmischt), **gemischte Wünsche** (ganze Prozent, 3 bis 85, aus zufälligen 2×2-Umbuchungen), **Mittel aus zwei Plänen** (0, 50 oder
100 %). Belegschaft 12, 24 oder 48. Zufall nur über einen eigenen SplitMix64-Generator (`flo_rng.py`, Kopie der Vorlage), jeder Zweck mit eigenem Strom.

## Methodik

| Regel | Verfahren |
|---|---|
| Feste Regel | wiederholt den lexikografisch kleinsten vollständigen Plan auf dem Träger des Rests (Hall-Bedingung), Gewicht = kleinster Rest |
| Größtes Gewicht zuerst | wie oben, Plan mit größter Summe der Restanteile, Gleichstand lexikografisch (eigener ganzzahliger Transportlöser) |
| Los vorab | Reihenfolge der Personen **und** eine Reihenfolge der Schichtarten auslosen, dann die feste Regel (200 Auslosungen) |
| Abhängiges Runden | nach Gandhi, Khuller, Parthasarathy, Srinivasan, Abschnitt 2.1; Abweichung: dort Kreissuche per Tiefensuche, hier Kreis aus einem ausgelosten Weg (2 000 Ziehungen) |

R wird in ganzen Zahlen gezählt (Var(Z) = 0 und R = 1 sind darum Beweise für die Zerlegungen). Bei Stichproben steht der Standardfehler dabei (Streuung der
Werte je Auslosung bzw. Ziehung). „Nicht trennbar“ heißt: der Abstand ist höchstens 2 Standardfehler. Sind alle Personen gleich und benutzt die Regel keine
Nummern, zeigt die App den exakten Wert (n−k)/(n−1) statt der Stichprobe. **„Schlechteste gefundene“** ist eine Vertauschsuche mit 16 Starts (die zwei
Nummern-Teams, 14 zufällige), bei Stichproben auf der ersten Hälfte gesucht, auf der zweiten gemessen. Sie kann ein schlimmeres Team verfehlen; bei
Stichproben ist der Wert eine Schätzung und kann unter dem anderer angezeigter Teams liegen. Sie trifft in 96 von 96 Fällen (n = 12 und 16, acht Instanzen,
eine und zwei Schichtarten; feste Regel, Größtes Gewicht, abhängig runden mit 500 Ziehungen; gesucht und verglichen auf denselben Ziehungen) das Maximum der
vollständigen Aufzählung. „Los vorab“ und die Messung auf der zweiten Hälfte sind damit nicht geprüft.

**Auffällige Nummern-Teams:** Streut „Nummern 1 bis n/2“ oder „jede zweite Nummer“ unter einer Zerlegungsregel stärker als alle Zufallsteams, rechnet die App
dieselben Personen in 20 ausgelosten anderen Nummerierungen nach und nennt, ob und wie weit sich R ändert. Beispiele (n = 48, Spät und Nacht, Zufalls-Seed 1,
Team 1 bis 24): Bei 48 Gleichen und fester Regel liegt R in den 20 Nachrechnungen bei 0,00 bis 1,50. Bei zwei Arten nach Art und Größtem Gewicht ist das Team
genau eine Personenart, und R bleibt in allen 20 bei 24,00.

**Rechenaufwand** (n = 48, Entwicklerrechner, Richtwert; auf Streamlit Cloud nicht gemessen): je neuer Einstellung wird eine Zerlegung (fest/größtes Gewicht)
bzw. 200 Zerlegungen (Los vorab, bei gemischten Wünschen bis etwa 3 s) bzw. 2 000 Rundungen (bis etwa 5 s) gerechnet, dazu immer die 2 000 Rundungen für den
Vergleich, 2 000 Zufallsteams und die Suche (zusammen unter 1 s). Ergebnisse liegen im Cache.

## Befunde (gemessen, keine Behauptungen)

### n = 48, unbeliebt Spät und Nacht

Streuungszahl R: Team Nummern 1 bis 24, jede zweite Nummer, dann 2 000 Zufallsteams (Median, 95-%-Wert, größter) und die schlechteste gefundene Gruppe.
Familien mit Zufall: je **eine** Instanz (Zufalls-Seed 1). Bei gleichen Chancen steht für Los vorab und abhängiges Runden der exakte Wert aus der
Gleichbehandlung (0,511). Die Standardfehler der Stichprobenwerte (Team 1 bis 24, jede zweite, schlechteste) sind höchstens 0,10.

Die 24,00 der festen Regel gilt für die Bearbeitung nach Nummern (Person 1 zuerst, Schichtfolge Früh, Tag, Spät, Nacht), also für ein Team, das zu dieser Folge
passt, **und** für unbeliebt = Spät und Nacht (siehe unten; dasselbe gilt für die 24,00 im Preset „48 Gleiche, feste Regel“).

| Familie | Regel | 1 bis 24 | jede zweite | Median | 95 % | größter | schlechteste gefundene |
|---|---|---|---|---|---|---|---|
| Gleiche Chancen | fest | 24,00 | 0,00 | 0,17 | 1,50 | 8,17 | 24,00 |
| Gleiche Chancen | größtes Gewicht | 24,00 | 0,00 | 0,17 | 1,50 | 8,17 | 24,00 |
| Gleiche Chancen | Los vorab | 0,51 | 0,51 | 0,51 | 0,51 | 0,51 | 0,51 |
| Gleiche Chancen | abhängig runden | 0,51 | 0,51 | 0,51 | 0,51 | 0,51 | 0,51 |
| Zwei Arten (nach Art) | fest | 24,00 | 0,00 | 0,17 | 1,50 | 8,17 | 24,00 |
| Zwei Arten (nach Art) | größtes Gewicht | 24,00 | 0,00 | 0,17 | 1,50 | 8,17 | 24,00 |
| Zwei Arten (nach Art) | Los vorab | 3,69 | 0,44 | 0,48 | 0,70 | 1,51 | 3,82 |
| Zwei Arten (nach Art) | abhängig runden | 0,54 | 0,48 | 0,51 | 0,53 | 0,57 | 0,49 |
| Gemischte Wünsche (Seed 1) | fest | 10,26 | 0,24 | 0,39 | 1,22 | 3,49 | 11,08 |
| Gemischte Wünsche (Seed 1) | größtes Gewicht | 0,86 | 0,21 | 0,46 | 1,02 | 2,24 | 5,69 |
| Gemischte Wünsche (Seed 1) | Los vorab | 0,53 | 0,50 | 0,50 | 0,60 | 0,75 | 1,45 |
| Gemischte Wünsche (Seed 1) | abhängig runden | 0,53 | 0,52 | 0,51 | 0,55 | 0,59 | 0,59 |
| Zwei Pläne (Seed 1) | fest | 7,36 | 0,29 | 0,29 | 2,00 | 8,00 | 10,00 |
| Zwei Pläne (Seed 1) | größtes Gewicht | 7,36 | 0,29 | 0,29 | 2,00 | 8,00 | 10,00 |
| Zwei Pläne (Seed 1) | Los vorab | 0,47 | 0,29 | 0,52 | 0,71 | 0,92 | 0,78 |
| Zwei Pläne (Seed 1) | abhängig runden | 0,51 | 0,31 | 0,52 | 0,69 | 0,84 | 0,88 |

Bei zwei Arten und abhängigem Runden liegt die „schlechteste gefundene“ (0,49 ± 0,02, auf der zweiten Hälfte gemessen) unter dem Wert des Teams 1 bis 24 aus
allen Ziehungen (0,54 ± 0,02) und unter dem Median der Zufallsteams (0,51): Gesucht wird auf der ersten Hälfte der Ziehungen, gemessen auf der zweiten; ein auf der ersten Hälfte gefundenes Team muss auf der
zweiten nicht vorn liegen. Bei zwei Arten, Los vorab: Standardfehler 0,07 /
0,03 / 0,09 (Team 1 bis 24, jede zweite, schlechteste).

* **Wann dem Team 1 bis 24 R = 24 passiert** (feste Regel, 48 Gleiche, ebenso zwei Arten nach Art): nur bei den Paaren Früh+Tag und Spät+Nacht; bei den vier anderen
  Paaren bekommt es in jeder Ziehung genau 12. Die feste Regel baut bei 48 Gleichen nur **vier Pläne**, in jedem haben die Nummern 1–12, 13–24, 25–36 und 37–48
  geschlossen dieselbe Schichtart (FTSN, TFNS, SNFT, NSTF). Jede zweite Nummer bekommt bei jedem Paar genau 12. Bei einer unbeliebten Schichtart hat Team 1 bis 24
  bei gleichen Chancen bei jeder der vier R = 8, bei zwei Arten R = 5,54 (Früh, Tag) bzw. 9,88 (Spät, Nacht). Bei der festen Regel gilt die 24 also für ein
  Team, das zur Bearbeitungsfolge passt (Person 1 zuerst), und für Spät und Nacht oder Früh und Tag. Für Größtes Gewicht siehe „Gleichstände“.
* **Bearbeitungsfolge** (200 ausgelosten, dann festen Folgen der Personen): 48 Gleiche, Team 1 bis 24, feste Regel: Median 0,17 (0,00 bis 2,67; 45 Folgen genau 0,
  24 über 1). Zwei Arten nach Art: dort liegt das Team 1 bis 24 bei **jeder** der 200 Folgen über 1 (2,43 bis 6,86, Median 3,81).
* **Gleichstände bei Größtes Gewicht** (200 ausgeloste Gleichstandsfolgen): 48 Gleiche: Median 0,17, größtes 4,17, keine mit 24. Zwei Arten nach Art: bei
  jeder der 200 Folgen R = 24 (gemessen, nicht allgemein bewiesen; bei n = 4 über alle 24 Folgen nachgezählt).
* **Schichtfolge** (alle 24 Reihenfolgen der Schichtarten in der festen Regel): bei gleichen Chancen und zwei Arten hat Team 1 bis 24 in 8 von 24 den Wert 24.
  Auf „Gemischte Wünsche“ streut es in 8 der 24 Folgen mindestens 9,6-fach, in den 16 übrigen höchstens 2,2-fach (0,23 bis 11,74). Auch der Wert 10,26 dieses
  Presets gehört also zur Reihenfolge Früh, Tag, Spät, Nacht.
* **Dieselben Pläne:** „Feste Regel“ und „Größtes Gewicht“ bauen bei gleichen Chancen und zwei Arten nach Art (n = 48) dieselben Pläne; die App sagt das
  live. Verschieden: zwei Arten abwechselnd (Team 1 bis 24: 11,71 gegen 0,00), zufällig
  durchmischt (13,74 gegen 0,17), gemischte Wünsche (10,26 gegen 0,86).
* **Der ehrliche Gegenbefund:** Für ein **zufällig** bestimmtes Team ändert die Regel am Quotienten der Mittel nichts, und beim **mittleren** Zufallsteam (Median) ist die
  schlichte feste Regel in den vier Instanzen der Tabelle **ruhiger** als abhängiges Runden, ebenso (Median unter 0,50) in 40 von 40 neuen Instanzen
  (je 20 gemischte Wünsche und zwei Pläne, Zufalls-Seeds 101 bis 120): Median je Instanz 0,36 bis 0,41 bzw. 0,14 bis 0,33. Breiter ist sie am oberen Rand
  (95-%-Wert je Instanz 1,20 bis 1,43 bzw. 1,92 bis 2,27), und Team 1 bis 24 liegt dort bei 8,36 bis 12,65 (Median 10,47) bzw. 1,00 bis 12,25 (Median 8,00;
  in 19 von 20 über 1).
* **Anteil weit ab** (|Z − μ| ≥ 4, 48 Gleiche): feste Regel Team 1 bis 24 100 %, jede zweite 0 %; abhängiges Runden 4,35 % und 4,05 % (Stichprobe). Zwei Arten,
  Team 1 bis 24: Los vorab 48,9 %, abhängiges Runden 1,8 %.

### Eine unbeliebte Schichtart (Nacht), n = 48

Team 1 bis 24 / schlechteste gefundene (bei Stichproben je 2 000 Ziehungen bzw. 200 Auslosungen):

| Familie | fest | größtes Gewicht | Los vorab | abhängig runden |
|---|---|---|---|---|
| Gleiche Chancen | 8,00 / 8,00 | 8,00 / 8,00 | 0,51 / 0,51 | 0,51 / 0,51 |
| Zwei Arten (nach Art) | 9,88 / 9,88 | 9,88 / 9,88 | 2,18 / 2,29 | 0,61 / 0,57 |
| Gemischte Wünsche | 6,09 / 7,03 | 1,11 / 4,67 | 0,60 / 1,42 | 0,60 / 0,70 |
| Zwei Pläne | 4,50 / 9,00 | 4,50 / 9,00 | 0,64 / 0,89 | 0,61 / 0,94 |

Abhängiges Runden hält die bewiesene Grenze R ≤ 1 (Fehlerprüfung mit 4 Standardfehlern). Feste Regel und Größtes Gewicht verletzen sie auf jeder der vier
Instanzen, Los vorab auf zwei Arten und gemischten Wünschen (klar, mehr als 2 Standardfehler); auf zwei Plänen ist Los vorab (0,89 ± 0,11) nicht von 1 zu
trennen.

### Presets (n = 48, Zufalls-Seed 1, nach Ansicht gewählt, um je einen Fall zu zeigen)

| Preset | R |
|---|---|
| 48 Gleiche, feste Regel | 24,00 |
| Dieselben, abhängig gerundet | 0,51 |
| Jede zweite Nummer | 0,00 |
| Zwei Arten: Los vorab | 3,69 ± 0,07 |
| Eine Schichtart: die Zusage | 0,57 ± 0,02 |
| Gemischte Wünsche | 10,26 |

### Los vorab über die Belegschaft (Experiment 4, zwei Arten nach Art, Team = eine Art, Spät und Nacht)

Gespeichert in `flo_curve.json` (erzeugt und geprüft mit `tools/flo_make_curve.py [--check]`, einige Minuten). n = 4, 8, 12 exakt (alle Folgen der Arten mal 24
Schichtfolgen: 144 / 1 680 / 22 176 Fälle; Brüche 22/21, 331/294, 115463/87318), sonst 4 000 (n = 24, 48) bzw. 2 000 (n = 96) Auslosungen.

| n | Los vorab, Team = eine Art |
|---|---|
| 4 | 1,05 (exakt) |
| 8 | 1,13 (exakt) |
| 12 | 1,32 (exakt) |
| 24 | 2,07 (Standardfehler 0,01) |
| 48 | 3,65 (Standardfehler 0,01) |
| 96 | 6,89 (Standardfehler 0,03) |

Beim Team halb und halb (jede zweite Nummer) liegt Los vorab bei allen sechs n unter 0,50; bei n = 4 genau 10/21. Abhängiges Runden bleibt auf dieser Familie
bei allen sechs n unter 1.

### Abhängiges Runden: die Gleichheit hängt an der ausgelosten Kreiswahl

Wählt man statt eines ausgelosten Wegs immer den kleinsten offenen Knoten und Nachbarn, bleiben die Zusagen P1 bis P3 bestehen, aber die Gleichbehandlung
gilt nicht mehr: bei 48 Gleichen, Spät und Nacht, 2 000 Ziehungen hat das Team 1 bis 24 R = 0,00 statt 0,51 (zwei Arten 0,07, gemischte Wünsche 0,05).
Die Regel der Seite ist darum die mit ausgelostem Weg, und sie steht in der App.

### Wo es eine Zusage gibt

Bei **einer** unbeliebten Schichtart ist bei abhängigem Runden R ≤ 1 für jedes Team bewiesen (negative Korrelation an einem Knoten, P3). Bei zwei Schichtarten
gilt R ≤ 1 im Allgemeinen nicht: Auf dem **Achterkreis** gibt es nur zwei Pläne, das Team {2, 4} hat bei jeder Regel R = 2 (zugesagt im Mittel 1 unbeliebte
Schicht, in keinem Plan genau 1). Für abhängiges Runden folgt aus (P3) aber eine gröbere Grenze, **R ≤ 6** für jedes Team (kurze eigene Rechnung im
📐-Expander: Team nach p_i ≥ 1/2 und p_i < 1/2 teilen und je Hälfte die zwei Schichtarten nehmen, in denen die Chance höchstens 1/2 ist). Als scharf ist sie
nicht behauptet. Für die anderen Regeln folgt daraus nichts: Die feste Regel kommt bei 48 Gleichen, Spät und Nacht und dem Team 1 bis 24, das sie zuerst
abarbeitet, auf R = 24, „Los vorab“ in der gespeicherten Reihe bei n = 96 auf 6,89 (Stichprobe). Bei **zwei getrennten Viererkreisen** (je abgeschlossen) hat das Team {1, 3} unter der festen Regel R = 2 (ein gemeinsamer
Münzwurf) und unter abhängigem Runden R = 1. Zwei gegenüberliegende Zuweisungen eines **abgeschlossenen** Viererkreises kommen bei jedem exakten Los gemeinsam;
in einem größeren Träger gilt das nicht (Gegenbeispiel im Test). Sind alle Personen gleich und benutzt die Regel keine Nummern, hat jedes Team genau
(n−k)/(n−1) (drei Zeilen Herleitung im 📐-Expander).

**Kennt man das Team vorher:** Bei **einer** unbeliebten Schichtart gibt es für jedes Team ein exaktes Los, bei dem die Teamzahl in jeder Ziehung auf- oder
abgerundet ist (ganzzahliger Fluss: Die Teammitglieder erreichen diese Schichtart über einen Zwischenknoten, durch den mindestens die abgerundete und höchstens
die aufgerundete Erwartung fließt; die zugesagten Chancen sind ein zulässiger Fluss, also eine Mischung ganzzahliger). Bei **zwei** Schichtarten gelang das in
allen 23 nachgerechneten Fällen (n = 8, Team Nummern 1 bis 4; LP über alle zulässigen Pläne, scipy HiGHS, nur im Test), im Allgemeinen nicht (Achterkreis).
Die Regeln der Seite kennen das Team nicht.

### Reiter „Und wenn nicht Sie ziehen?“ (ein Platz)

Anfrage i kommt unabhängig mit bekannter Wahrscheinlichkeit x_i (Σ x ≤ 1), vergeben wird nur unter den Anfragenden. Kleinster Anteil „bedient, wenn
angefragt“, exakt über alle Anfragemengen; fester Vorrang: kleinster / Median / größter über alle Vorrangfolgen (er hängt nur davon ab, wer zuletzt kommt).

| x | Feige–Vondrák c* | Gleichlos | Los 1 − x | Los 1/x | fester Vorrang |
|---|---|---|---|---|---|
| drei (0,90 / 0,05 / 0,05) | 0,910 | 0,540 | 0,892 | 0,908 | 0,095 / 0,095 / 0,902 |
| acht, schief | 0,689 | 0,611 | 0,662 | 0,636 | 0,315 / 0,333 / 0,519 |
| acht gleiche | 0,656 | 0,656 | 0,656 | 0,656 | 0,393 / 0,393 / 0,393 |

Die Regel von Feige und Vondrák gibt allen genau c* = (1 − ∏(1 − x_i)) / Σ x_i; mehr kann keine Regel allen zugleich geben. Das Gleichlos ist zugleich „wer
zuerst kommt“ bei zufälliger Reihenfolge. Wer selbst ziehen darf, gibt jeder Person genau x_i; dass volle Abstimmung dabei nicht schlechter ist, steht
sinngemäß schon bei Feige und Vondrák (Abschnitt 1.2) und ist keine eigene Beobachtung.

### Und bei Bäumen?

Der Absatz der Seite stützt sich auf gelesene Stellen (unten), ohne eigene Messzahlen; „nicht jede Spannbaumverteilung mit denselben Einzelwahrscheinlichkeiten
hat negative Korrelation“ ist an zwei Dreiecken nachgerechnet (`test_negative_correlation_is_not_forced_by_the_marginals_of_spanning_trees`).

## Zahl → Test

| Zahlen | Test |
|---|---|
| Tabelle n = 48 (R je Familie und Regel, Zufallsteams, schlechteste) | `test_claims.py::test_main_table_row`, `test_main_table_stands_in_the_readme` |
| Standardfehler | `test_claims.py::test_standard_errors_of_the_sampled_cells`, `test_largest_standard_error_in_the_sampled_cells_is_at_most_0_10` |
| 24 nur bei Früh+Tag und Spät+Nacht; 8 / 5,54 / 9,88 je Schichtart; vier Pläne FTSN … | `test_claims.py::test_all_six_pairs_for_team_1_to_24`, `test_the_fixed_rule_builds_four_plans_in_blocks_of_twelve` |
| Bearbeitungs- und Gleichstandsfolgen | `test_claims.py::test_other_processing_orders_for_the_fixed_rule`, `test_other_tie_orders_for_the_heaviest_plan_rule`; n = 4: `test_oracle…::test_h6b_heaviest_plan_separates_the_types_under_every_tie_order` |
| Schichtfolge (8 von 24) | `test_claims.py::test_shift_order_decides_the_mixed_wishes_preset` |
| Dieselben Pläne, 11,71 / 13,74 / 10,26 | `test_claims.py::test_same_plans_for_both_decomposition_rules` |
| Median ruhiger; 40 neue Instanzen | `test_claims.py::test_random_teams_median_is_quieter_than_dr_in_the_four_instances`, `test_forty_new_instances_median_and_team_1_to_24` |
| Anteil weit ab | `test_claims.py::test_share_far_from_the_mean` |
| eine Schichtart | `test_claims.py::test_one_shift_row`, `test_the_other_rules_break_the_one_shift_bound_somewhere` |
| Presets | `test_claims.py::test_preset_values_in_app_and_readme`, `test_presets.py` |
| 0,30 bis 0,93 % | `test_claims.py::test_independent_rolling_hits_all_quotas_rarely` |
| Experiment 4 | `test_claims.py::test_curve_*`; Brüche zusätzlich `test_oracle…::test_vorab_exact_curve_matches_explicit_relabelling_for_n4`; alle Punkte `tools/flo_make_curve.py --check` (nicht in der CI) |
| feste Kreiswahl 0,00 / 0,07 / 0,05 | `test_claims.py::test_deterministic_cycle_choice_breaks_the_equal_treatment` |
| Achterkreis, Viererkreise | `test_oracle…::test_handshake_d_and_h9a…`, `test_handshake_c_two_four_cycles`, `test_h9b…` |
| 96 von 96 | `test_oracle…::test_search_matches_exhaustive_enumeration_in_96_of_96_cases` |
| R ≤ 6 bei zwei Schichtarten (abhängig runden) | `test_oracle…::test_two_shift_bound_inequality_per_person`, `…_on_exact_trees`; Gegenprobe andere Regeln: `test_claims.py::test_two_shift_bound_does_not_hold_for_other_rules` |
| bekanntes Team: eine Schichtart (Flussargument); 23 Fälle mit zwei | `test_oracle…::test_known_team_one_shift_rounded_lottery_for_many_teams`, `…_all_46_computed_cases` (23 je eine und zwei Schichtarten) |
| Nachrechnung in 20 anderen Nummerierungen | `test_claims.py::test_renumbering_check_of_the_conspicuous_number_teams` |
| Teammittel (n−k)/(n−1) für jedes exakte Los | `test_oracle…::test_mean_over_all_teams_is_n_minus_k_over_n_minus_1_for_every_exact_lottery` |
| Reiter | `test_claims.py::test_reiter_values`, `test_reiter_table_in_the_readme`; `test_oracle…::test_service_shares_and_upper_bound_against_brute_force` |

Nicht in einem Test: die Rechenzeiten.

## Ehrliche Grenzen

* Eine Schicht je Person, ein Tag, ganzzahlige Platzzahlen; keine Ruhezeiten, Wochenpläne, Wünsche als Nutzen.
* Je Familie mit Zufall zeigt die Tabelle **eine** Instanz (über Instanzen nur der Befund zu Median und Team 1 bis 24 unter der festen Regel).
* 2 000 Zufallsteams sind eine Stichprobe aller Teams; die „schlechteste gefundene“ kann ein schlimmeres Team verfehlen und ist für n = 24 und 48 nicht gegen
  Aufzählung belegt.
* Stichprobenwerte enthalten Rauschen; bei Zufallsteams unter Stichprobenregeln streut auch der größte und der 95-%-Wert durch Rauschen.
* Das Los mit gerundeter Teamzahl für ein bekanntes Team ist bei zwei Schichtarten nur für n = 8 (Team 1 bis 4) nachgerechnet; ein Beweis ist das nicht.
* R ≤ 6 ist eine grobe Schranke aus einer eigenen kurzen Rechnung, nur für abhängiges Runden; wie weit R dort wirklich gehen kann, ist nicht bestimmt.
* Der Reiter setzt unabhängige Anfragen und bekannte x voraus; falsch geschätzte oder gekoppelte x sind nicht gemessen.
* Beweise der zitierten Sätze sind nicht nachgeprüft. Keine echten Daten. Laufzeit auf Streamlit Cloud nicht gemessen.

## Befunde und Korrekturen

Vor dem Bau gab es einen Plan mit Messungen aus anderen Zufallsgeneratoren. Alle Zahlen wurden mit dem Generator der Demo neu gemessen. **Verschoben** (alt → neu):

| Größe | Plan | Demo |
|---|---|---|
| Unabhängiges Würfeln trifft alle Plätze (vier Instanzen) | 0,3 bis 0,85 % | **0,30 bis 0,93 %** |
| Gemischte Wünsche, Team 1 bis 24, fest (Preset) | 8,80 | 10,26 |
| Gemischte Wünsche, größtes Gewicht, Team 1 bis 24 / schlechteste | 1,26 / 5,99 | 0,86 / 5,69 |
| Zwei Pläne, fest, Team 1 bis 24 / schlechteste | 10,00 / 12,00 | 7,36 / 10,00 |
| Zwei Arten, Los vorab, Team 1 bis 24 (Preset) | 3,73 ± 0,06 | 3,69 ± 0,07 |
| Eine Schichtart, abhängig gerundet, schlechteste (Preset) | rund 0,56 | 0,57 ± 0,02 |
| Los vorab, eine Schichtart, schlechteste (zwei Arten / gemischte Wünsche) | 2,25 / 1,58 | 2,29 / 1,42 |
| Los vorab, Ein-Art-Team, n = 24 / 48 / 96 | 2,1 / 3,6 bis 3,7 / 6,9 bis 7,0 | 2,07 / 3,65 / 6,89 |
| Bearbeitungsfolgen, zwei Arten: Spanne und Median | 1,22 bis 6,62; 3,70 | 2,43 bis 6,86; 3,81 |
| Gleichstandsfolgen bei 48 Gleichen, größtes | 6,00 | 4,17 |
| 40 neue Instanzen, Team 1 bis 24 (Median): Wünsche / zwei Pläne | 8,7 bis 12,7 (10,75) / 3,6 bis 13,0 (8,67) | 8,36 bis 12,65 (10,47) / 1,00 bis 12,25 (8,00) |
| Anteil weit ab: abhängig runden (gleich) / Los vorab und abhängig runden (zwei Arten) | 4,1 und 3,9 % / 48,0 und 1,3 % | 4,35 und 4,05 % / 48,9 und 1,8 % |
| Suche gleich Aufzählung | 156 von 156 (anderer Fallsatz, zwei Starts mehr) | 96 von 96 |

Die exakten Werte (24 und 0, die sechs Schichtpaare, 22/21, 331/294, 115463/87318, 10/21, die Reiterwerte, 24/47) sind unverändert.

**Aussagen, die sich nicht oder nur eingeschränkt gehalten haben:**
* Die Gleichheit „jedes Team genau (n−k)/(n−1)“ beim abhängigen Runden hängt an der **ausgelosten** Kreiswahl (feste Kreiswahl: Team 1 bis 24 hat R = 0,00).
  Das steht jetzt in der App (📐) und oben.
* Der Wert des Presets „Gemischte Wünsche“ hängt auch an der **Schichtfolge** der festen Regel (8 von 24). Die App nennt sie neben dem Wert.
* „Fest und größtes Gewicht trennen nach dem Gleichstand“ gilt für zwei Arten nicht: dort bei jeder der 200 Gleichstandsfolgen 24.
* Bei „Los vorab“ muss die Chance je Person nicht aus der Stichprobe geschätzt werden: Jede Auslosung ergibt eine exakte Zerlegung, also stimmt die Chance
  genau (der Plan sah ein Rauschband vor).
* Verdikt-Zusätze gegenüber dem Plan: eigener Zweig „genau im Teammittel“ (exakte Regeln); Experiment 3 nennt „keines klar über 1“ nur, wenn auch kein
  geprüftes Nummern- oder gewähltes Team klar über 1 liegt.
* Der Absatz „Und bei Bäumen?“ nennt die Voraussetzung von Karlin, Klein und Oveis Gharan: **metrische** Rundreisen.
* Der vorgesehene Satz „naives Reparieren nach unabhängigem Würfeln hält die Chancen nicht allgemein“ ist hier nicht gemessen und steht darum nicht auf der
  Seite; stattdessen verweist 🚧 auf das nachgerechnete Beispiel der Zufallsgremium-Demo (einfaches Nacheinander-Ziehen unter Quoten).
* Die Erklärung, warum beide Zerlegungsregeln bei zwei Arten nach Art dieselben Pläne bauen, ist nicht allgemein bewiesen und steht nicht in den Texten;
  gemessen und live verglichen wird nur, dass sie es tun.

## Verifikation und Tests

323 Tests (`pytest tests/ -n 2` rund drei Minuten auf dem Entwicklerrechner, Richtwert), darunter:

* **Einheiten** (`tests/test_algorithm.py`): Hall-Bedingung gegen Aufzählung, Planwahl, Zerlegung in ganzen Zahlen, Kreissuche und Schritt (Handschritt),
  Kennzahlen, Suche, Reiterformeln, SplitMix64 gegen bekannte Werte.
* **Orakel** (`tests/test_oracle_faires_los.py`): beide Zerlegungsregeln gegen vollständige Aufzählung (27 Instanzen), Wert des schwersten Plans gegen scipy,
  abhängiges Runden gegen den exakten Entscheidungsbaum (P1 und P3 in Brüchen), Los vorab durch ausdrückliches Umbenennen, R in Brüchen, Teammittel an
  zufälligen Mischungen, Suche gegen Aufzählung, LP, Reiter gegen alle 2^m Anfragemengen und alle Vorrangfolgen, die Handbeispiele.
* **Verdikte** (`tests/test_verdicts.py`): Schwellen an gesetzten Zahlen und ein Reglerraster aus 576 Kombinationen von Familie, n, unbeliebt, Regel und Team
  (384 mit Zufalls-Seed 1 und n = 12 oder 24, 128 mit Zufalls-Seed 77, 64 mit n = 48), in dem jede Aussage zu den berechneten Größen passen muss.
* **Presets, Claims, App, Layout, ausgeblendete Regler, Randfälle, PDF, Footer, Laufzeit-Importe, Neuladen der Hilfsmodule.**

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `flo_algorithm.py` | Zerlegungsregeln (fest, größtes Gewicht, vorab), Hall-Bedingung, Planprüfer |
| `flo_rounding.py` | abhängiges Runden und sein exakter Entscheidungsbaum |
| `flo_stats.py` | Los als gewichtete Planliste, Streuungszahl in ganzen Zahlen, Zufallsteams, Vertauschsuche, Vergleich mit dem Würfeln |
| `flo_scenario.py` | Familien, Teams, kleinste Beispiele, Zufallsströme |
| `flo_contention.py` | Reiter: ein Platz |
| `flo_curve.py`, `flo_curve.json` | Experiment 4: gespeicherte Reihe |
| `flo_evaluation.py` | Auswertung und Verdikte (reine Funktionen) |
| `flo_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `flo_pdf_export.py` | PDF-Bericht (erst auf Klick) |
| `flo_presets.py` | Permalink, Presets, ausgeblendete Regler |
| `flo_constants.py`, `flo_layout.py` | Konstanten, fester Kopf |
| `flo_rng.py` | SplitMix64 (unveränderte Vorlage) |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden |
| `tools/flo_make_curve.py` | erzeugt und prüft `flo_curve.json` |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit bzw. Tests (scipy nur für Gegenproben) |
| `tests/` | siehe oben |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |

## Bewusst nicht enthalten

* Tauschsuche auf Rampen (zweites Modell), eine Lagerkulisse.
* „Unabhängig würfeln und reparieren“ als Regel (die verwandte Frage zeigt `zufallsgremium-demo`), eine Mischung mit eigener Schichtfolge je Person, gewichtetes
  Mischen, die Max-Entropie-Verteilung.
* Ein Regler für das eigens gebaute Los für ein bekanntes Team; mehr als eine Schicht je Person; Neid, Wünsche, Nutzen.
* Im Reiter: Münzregeln (bekannte Reihenfolge, zufällige Ankunftszeit) als Auswahl, Matching, Rucksack, wiederholte Tage, Wert gegen Anteil, gekoppelte oder
  falsch geschätzte x.
* Messungen zu Spannbäumen.

## Quellen (Lesestufe)

* Gandhi, Khuller, Parthasarathy, Srinivasan, *Dependent Rounding and its Applications to Approximation Algorithms*,
  [PDF](https://www.cs.umd.edu/~srin/PDF/2006/depround-jou.pdf): Einleitung (P1 bis P3, bipartit) und Abschnitt 2.1 (Verfahren), Textauszug gelesen; Beweise nicht
  nachgeprüft. Die Arbeit sucht in jedem Schritt per Tiefensuche einen Kreis oder einen nicht verlängerbaren Weg, die Demo lost einen Kreis aus; die Beweise zu P1
  bis P3 benutzen die Art der Suche nicht (eigene Lesart).
* Chekuri, Vondrák, Zenklusen, *Dependent Randomized Rounding for Matroid Polytopes and Applications*, [arXiv 0909.4348](https://arxiv.org/abs/0909.4348): Satz 1.1
  und die Bemerkung nach Korollar 1.2 (Textauszug); Beweise nicht nachgeprüft.
* Karlin, Klein, Oveis Gharan, *A (Slightly) Improved Approximation Algorithm for Metric TSP*, [arXiv 2007.01409](https://arxiv.org/abs/2007.01409): Satz 1.1,
  Abschnitt 1.1 und Anfang von Abschnitt 2.4 (Textauszug).
* Borcea, Brändén, Liggett, *Negative Dependence and the Geometry of Polynomials*, [arXiv 0707.2340](https://arxiv.org/abs/0707.2340): Satz 4.9 (stark Rayleigh
  folgt CNA+, also auch negative Assoziation).
* Feige, Vondrák, *The Submodular Welfare Problem with Demand Queries*, Theory of Computing 6 (2010),
  [PDF](https://theoryofcomputing.org/articles/v006a011/v006a011.pdf): Abschnitt 1.2 (Regel, Lemma 1.5, der Satz zur vollen Abstimmung), Textauszug; Beweis nicht
  nachgeprüft.

Eine Neuheit wird nirgends behauptet. Die Gleichung (n−k)/(n−1) und die Schranke R ≤ 6 sind kurze eigene Herleitungen; ob sie in der Literatur stehen, wurde
nicht gezielt gesucht.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Für die Streamlit Cloud ist Python 3.14 vorgesehen; die CI testet mit 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, pandas und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
