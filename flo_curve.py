"""Experiment 4: Streuungszahl eines Teams über die Belegschaftsgröße n, Familie „zwei Arten, nach Art“, unbeliebt Spät und Nacht.

Zwei Teams: „erste“ (Nummern 1 bis n/2, genau eine Art) und „zweite“ (jede zweite Nummer, halb und halb). Gespeichert in flo_curve.json
(erzeugt und geprüft mit tools/flo_make_curve.py). Für n = 4, 8, 12 ist „Los vorab“ exakt: Nach der Auslosung hängt die feste Regel nur an der
Folge der Arten und an der Schichtfolge, und innerhalb einer Art sind alle Personen gleich. Alle übrigen Punkte sind Stichproben mit Standardfehler."""

import json
from fractions import Fraction
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import flo_algorithm as A
import flo_scenario as S
import flo_stats as ST

CURVE_FILE = Path(__file__).resolve().parent / "flo_curve.json"
UNPOPULAR = (2, 3)
TEAMS = ("erste", "zweite")
N_EXACT = (4, 8, 12)
N_SAMPLED = (24, 48, 96)
N_ALL = N_EXACT + N_SAMPLED
CURVE_SEED = 2024                                   # eigener Zufalls-Seed der gespeicherten Reihe
RUNS = {24: 4000, 48: 4000, 96: 2000}               # Auslosungen bei „Los vorab“
DRAWS = {4: 100000, 8: 100000, 12: 100000, 24: 40000, 48: 20000, 96: 8000}      # Ziehungen beim abhängigen Runden


def team_for(kind: str, n: int):
    return S.team_first(n) if kind == "erste" else S.team_every_second(n)


def exact_vorab(n: int) -> dict[str, Fraction]:
    """Exakte Streuungszahl von „Los vorab“ für beide Teams: über alle Folgen der Arten und alle 24 Schichtfolgen.

    Team „erste“ ist die ganze Art A: Z = Zahl der A-Personen mit unbeliebter Schicht. Team „zweite“ besteht aus je n/4 Personen beider Arten, und weil die
    Personen einer Art vertauschbar sind, ist die Auswahl innerhalb jeder Art gleichverteilt: Z ist die Summe zweier hypergeometrischer Größen."""
    half, quarter = n // 2, n // 4
    roster = S.fam_arten(n)
    Y, D = roster.Y, roster.D
    P = [sum(Y[i][j] for j in UNPOPULAR) for i in range(n)]
    totals = {t: Fraction(0) for t in TEAMS}
    count = 0
    for a_positions in combinations(range(n), half):                     # Positionen der Art A in der Bearbeitungsfolge
        a_set = set(a_positions)
        next_a, next_b = iter(range(half)), iter(range(half, n))
        order = [next(next_a) if pos in a_set else next(next_b) for pos in range(n)]
        for shift_order in permutations(range(4)):
            parts = A.parts_fest(Y, D, order, shift_order)
            count += 1
            for w, a in parts:
                u_a = sum(1 for i in range(half) if a[i] in UNPOPULAR)
                u_b = sum(1 for i in range(half, n) if a[i] in UNPOPULAR)
                # Team „erste“
                mu = sum(P[:half])
                totals["erste"] += Fraction(w * (D * u_a - mu) ** 2, D)
                # Team „zweite“: je `quarter` Personen aus A (Anzahl `half`, davon u_a unpopulär) und aus B
                mean = Fraction(quarter * (u_a + u_b), half)
                var = sum(Fraction(quarter * u * (half - u) * (half - quarter), half * half * (half - 1)) for u in (u_a, u_b)) if half > 1 else 0
                mu2 = quarter * (P[0] + P[half])
                totals["zweite"] += w * (D * D * var + (D * mean - mu2) ** 2) / D
    result = {}
    for kind in TEAMS:
        team_p = P[:half] if kind == "erste" else [P[0]] * quarter + [P[half]] * quarter
        base = sum(p * (D - p) for p in team_p)
        result[kind] = totals[kind] / (count * base)
    return result


def count_exact_draws(n: int) -> int:
    """Zahl der durchgerechneten Fälle bei exact_vorab: Folgen der Arten mal Schichtfolgen."""
    return comb(n, n // 2) * 24


def sampled_point(n: int, rule: str, seed: int, runs: int = 0, draws: int = 0) -> dict[str, tuple[float, float]]:
    """Stichprobenwert (R, Standardfehler) beider Teams für „vorab“ (runs Auslosungen) oder „dr“ (draws Ziehungen)."""
    roster = S.fam_arten(n)
    lot = ST.build_lottery(roster, rule, seed, draws=draws, runs=runs)
    W = ST.unpopular_matrix(lot, UNPOPULAR)
    P = ST.promised_units(roster, UNPOPULAR)
    out = {}
    for kind in TEAMS:
        st = ST.team_stat(W, lot, P, roster.D, team_for(kind, n))
        out[kind] = (st.ratio, st.se)
    return out


def compute_curve(sizes=N_ALL, progress=None) -> dict:
    """Rechnet die gespeicherte Reihe neu (deterministisch)."""
    out = {"seed": CURVE_SEED, "unpopular": list(UNPOPULAR), "family": "zwei Arten, nach Art", "points": {}}
    for n in sizes:
        point = {}
        if n in N_EXACT:
            exact = exact_vorab(n)
            point["vorab"] = {k: {"value": round(float(v), 6), "se": 0.0, "fraction": f"{v.numerator}/{v.denominator}"} for k, v in exact.items()}
            point["vorab_cases"] = count_exact_draws(n)
        else:
            sample = sampled_point(n, "vorab", CURVE_SEED, runs=RUNS[n])
            point["vorab"] = {k: {"value": round(v, 6), "se": round(s, 6)} for k, (v, s) in sample.items()}
            point["vorab_runs"] = RUNS[n]
        sample = sampled_point(n, "dr", CURVE_SEED, draws=DRAWS[n])
        point["dr"] = {k: {"value": round(v, 6), "se": round(s, 6)} for k, (v, s) in sample.items()}
        point["dr_draws"] = DRAWS[n]
        out["points"][str(n)] = point
        if progress:
            progress(n, point)
    return out


def load_curve() -> dict:
    return json.loads(CURVE_FILE.read_text(encoding="utf-8"))
