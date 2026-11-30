"""Konstanten: Auswahlmöglichkeiten, feste Annahmen, Rechenumfang, Farben und Presets."""

SHIFTS = ("Früh", "Tag", "Spät", "Nacht")
N_CHOICES = (12, 24, 48)                   # je durch 4 teilbar; 48 ist das größte (Rechenzeit der Stichproben wächst etwa mit n)
DEFAULT_N = 48
SEED_MAX, DEFAULT_SEED = 999999, 1

FAMILIES = {
    "gleich": "Gleiche Chancen",
    "arten": "Zwei Arten von Personen",
    "wunsch": "Gemischte Wünsche",
    "plaene": "Mittel aus zwei Plänen",
}
FAMILY_HELP = (
    "Alle ausgedacht. Gleiche Chancen: jede Person je 25 % auf jede Schichtart. Zwei Arten: die halbe Belegschaft 35/35/15/15 %, die andere 15/15/35/35 %. "
    "Gemischte Wünsche: zufällige Chancen in ganzen Prozent (3 bis 85). Mittel aus zwei Plänen: Chance 0, 50 oder 100 %."
)
NUMBERINGS = {"art": "nach Art", "wechsel": "abwechselnd", "mix": "zufällig durchmischt"}
UNPOPULAR = {"nacht": (3,), "spaet_nacht": (2, 3)}
UNPOPULAR_LABELS = {"nacht": "Nacht", "spaet_nacht": "Spät und Nacht"}
RULES = {
    "dr": "Abhängig runden",
    "fest": "Feste Regel",
    "gewicht": "Größtes Gewicht zuerst",
    "vorab": "Los vorab: Nummern und Schichtfolge auslosen",
}
RULE_HELP = (
    "Alle vier Regeln treffen jede Chance genau und halten in jeder Ziehung alle Plätze. Feste Regel und Größtes Gewicht zerlegen das Los in eine feste Liste "
    "von Plänen (Reihenfolge nach Nummern). Los vorab lost vorher die Reihenfolge der Personen und die der Schichtarten aus und wendet dann die feste Regel an. "
    "Abhängiges Runden rundet Schritt für Schritt auf ausgelosten Kreisen."
)
TEAMS = {
    "erste": "Nummern 1 bis n/2",
    "zweite": "Jede zweite Nummer",
    "zufall": "Zufälliges Team",
    "schlecht": "Schlechteste gefundene",
}
TEAM_HELP = (
    "Das Team hat immer n/2 Personen. „Zufälliges Team“ hängt am Zufalls-Seed, nicht an der Losziehung. „Schlechteste gefundene“ ist eine Vertauschsuche "
    "mit 16 Starts: Nach einem ungünstigen Team wird gesucht, nicht gezogen, und die Suche kann ein schlimmeres verfehlen. Bei Stichproben wird auf der "
    "zweiten Hälfte nachgemessen; der Wert kann dann unter dem anderer Teams liegen."
)

# Rechenumfang (Budget): bei n = 48 dauert eine neue Einstellung auf einem Entwicklerrechner wenige Sekunden (am längsten Los vorab mit gemischten Wünschen).
DR_DRAWS = 2000                            # Ziehungen beim abhängigen Runden; Aufwand etwa n * Zahl der offenen Zuweisungen je Ziehung
VORAB_RUNS = 200                           # Auslosungen bei „Los vorab“; je Auslosung eine volle Zerlegung
CLOUD_TEAMS = 2000                         # Zufallsteams im Abschnitt „Die Teams“
SEARCH_STARTS = 16
FAR_LIMIT = 4                              # „weit ab“: |Z - mu| >= 4
TWO_SHIFT_BOUND = 6                        # abhängiges Runden, zwei unbeliebte Schichtarten: R <= 6 folgt aus (P3), Rechnung im 📐-Expander (nicht scharf)
NUMBERING_RUNS = 20                        # andere Nummerierungen, in denen ein auffälliges Nummern-Team nachgerechnet wird

# Feste Regel in anderen Bearbeitungsfolgen: 48 Gleiche, Team Nummern 1 bis 24, unbeliebt Spät und Nacht, ORDER_RUNS ausgelosten und dann festen Folgen
# der Personen (SplitMix64, Zufalls-Seed ORDER_SEED; tests/test_claims.py rechnet nach).
ORDER_RUNS, ORDER_SEED = 200, 2025
ORDER_MEDIAN, ORDER_MIN, ORDER_MAX = 1 / 6, 0.0, 8 / 3
# Größtes Gewicht zuerst in 200 ausgelosten Gleichstandsfolgen (Zufalls-Seed TIE_SEED), dasselbe Team: bei 48 Gleichen und bei zwei Arten nach Art.
TIE_SEED = 2026
TIE_EQUAL_MEDIAN, TIE_EQUAL_MAX = 1 / 6, 25 / 6

# Reiter
E5_TEMPLATES = {"drei": "Drei Anfragende (0,90 / 0,05 / 0,05)", "acht_schief": "Acht, schief", "acht_gleich": "Acht gleiche", "eigene": "Eigene Werte"}
E5_WHO = {"welt": "Die Welt zieht", "selbst": "Sie ziehen selbst"}
E5_RULES = {
    "fv": "Regel von Feige und Vondrák (gleicher Anteil für alle)",
    "gleich": "Gleichlos",
    "los_1mx": "Los mit Gewicht 1 − x",
    "los_1x": "Los mit Gewicht 1 / x",
    "vorrang": "Fester Vorrang",
}
E5_DEFAULT_TEXT = "0,50; 0,20; 0,15; 0,10"

E3_VIEWS = {"los": "das Los oben", "vierer": "zwei Viererkreise", "achter": "Achterkreis"}
E4_FAMILIES = {"gleich": "Gleiche Chancen", "arten": "Zwei Arten, nach Art"}
E4_TEAMS = {"erste": "Nummern 1 bis n/2", "zweite": "Jede zweite Nummer"}

COLOR_TEAM = "#B4552D"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_RULE = "#2F6B65"
COLOR_DR = "#4c78a8"
COLOR_INDEP = "#8a6d3b"
COLOR_MEAN = "#555555"

PRESETS = {
    "48 Gleiche, feste Regel": {"familie": "gleich", "nummerierung": "art", "n": 48, "unbeliebt": "spaet_nacht", "regel": "fest", "team": "erste", "seed": DEFAULT_SEED},
    "Dieselben, abhängig gerundet": {"familie": "gleich", "nummerierung": "art", "n": 48, "unbeliebt": "spaet_nacht", "regel": "dr", "team": "erste", "seed": DEFAULT_SEED},
    "Jede zweite Nummer": {"familie": "gleich", "nummerierung": "art", "n": 48, "unbeliebt": "spaet_nacht", "regel": "fest", "team": "zweite", "seed": DEFAULT_SEED},
    "Zwei Arten: Los vorab": {"familie": "arten", "nummerierung": "art", "n": 48, "unbeliebt": "spaet_nacht", "regel": "vorab", "team": "erste", "seed": DEFAULT_SEED},
    "Eine Schichtart: die Zusage": {"familie": "arten", "nummerierung": "art", "n": 48, "unbeliebt": "nacht", "regel": "dr", "team": "schlecht", "seed": DEFAULT_SEED},
    "Gemischte Wünsche": {"familie": "wunsch", "nummerierung": "art", "n": 48, "unbeliebt": "spaet_nacht", "regel": "fest", "team": "erste", "seed": DEFAULT_SEED},
}
# Regler von Experiment 4, die ein Preset mitsetzt (Familie, Team, n); die zwei letzten Presets lassen sie stehen.
PRESET_E4 = {
    "48 Gleiche, feste Regel": ("gleich", "erste", 48),
    "Dieselben, abhängig gerundet": ("gleich", "erste", 48),
    "Jede zweite Nummer": ("gleich", "zweite", 48),
    "Zwei Arten: Los vorab": ("arten", "erste", 48),
}
PRESET_HELP = {
    "48 Gleiche, feste Regel": "Gewählt: alle gleich, feste Regel, Spät und Nacht unbeliebt, Team = die zuerst abgearbeiteten Nummern 1 bis 24.",
    "Dieselben, abhängig gerundet": "Gewählt: dieselben 48 Gleichen mit abhängigem Runden. Hier hat jedes 24er-Team dieselbe Streuungszahl.",
    "Jede zweite Nummer": "Gewählt: dasselbe Los wie im ersten Preset, aber das Team ist jede zweite Nummer.",
    "Zwei Arten: Los vorab": "Gewählt: zwei Personenarten, Nummern und Schichtfolge vorher ausgelost, Team = genau eine Art.",
    "Eine Schichtart: die Zusage": "Gewählt: nur die Nacht ist unbeliebt, abhängiges Runden, gesucht wird nach einem ungünstigen Team.",
    "Gemischte Wünsche": "Gewählt: zufällige Chancen (Zufalls-Seed 1), feste Regel, Team = Nummern 1 bis 24.",
}
