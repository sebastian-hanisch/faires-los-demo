"""Jede Zahl aus README und App, über dieselben Funktionen wie die App. Zerlegungen (feste Regel, Größtes Gewicht) und Reiterwerte sind ganzzahlig bzw.
exakt; Stichproben (abhängiges Runden, Los vorab) sind durch den eigenen Zufallsgenerator und ganzzahlige Rechnung auf jeder Plattform dieselben Zahlen,
geprüft auf die genannte Stellenzahl. Das README-Verzeichnis „Zahl → Test“ nennt die Funktionen."""

import re
import statistics
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path

import pytest

import flo_algorithm as A
import flo_constants as C
import flo_contention as CR
import flo_curve as K
import flo_evaluation as E
import flo_rng
import flo_rounding as DR
import flo_scenario as S
import flo_stats as ST

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
U2 = (2, 3)


def de(v, digits=2):
    return E.de(v, digits)


@lru_cache(maxsize=None)
def rule_result(family, unbeliebt, rule, numbering="art", n=48, seed=1):
    return E.analyse_rule(E.Settings(family, numbering, n, unbeliebt, rule, "erste", seed), rule, lottery(family, rule, numbering, n, seed))


@lru_cache(maxsize=None)
def lottery(family, rule, numbering="art", n=48, seed=1):
    return E.build_lot(E.Settings(family, numbering, n, seed=seed), rule)


def team_ratio(roster, parts, U, team):
    lot = ST.lottery_from_parts("fest", parts, roster.D)
    return ST.team_stat(ST.unpopular_matrix(lot, U), lot, ST.promised_units(roster, U), roster.D, team)


# --- Haupttabelle n = 48, unbeliebt Spät und Nacht ---------------------------------------------------------------------------------------------

# (Familie, Regel): (Team 1..24, jede zweite, Median, 95 %, größter, schlechteste gefundene)
TABLE = {
    ("gleich", "fest"): (24.00, 0.00, 0.17, 1.50, 8.17, 24.00),
    ("gleich", "gewicht"): (24.00, 0.00, 0.17, 1.50, 8.17, 24.00),
    ("gleich", "vorab"): (0.51, 0.51, 0.51, 0.51, 0.51, 0.51),
    ("gleich", "dr"): (0.51, 0.51, 0.51, 0.51, 0.51, 0.51),
    ("arten", "fest"): (24.00, 0.00, 0.17, 1.50, 8.17, 24.00),
    ("arten", "gewicht"): (24.00, 0.00, 0.17, 1.50, 8.17, 24.00),
    ("arten", "vorab"): (3.69, 0.44, 0.48, 0.70, 1.51, 3.82),
    ("arten", "dr"): (0.54, 0.48, 0.51, 0.53, 0.57, 0.49),
    ("wunsch", "fest"): (10.26, 0.24, 0.39, 1.22, 3.49, 11.08),
    ("wunsch", "gewicht"): (0.86, 0.21, 0.46, 1.02, 2.24, 5.69),
    ("wunsch", "vorab"): (0.53, 0.50, 0.50, 0.60, 0.75, 1.45),
    ("wunsch", "dr"): (0.53, 0.52, 0.51, 0.55, 0.59, 0.59),
    ("plaene", "fest"): (7.36, 0.29, 0.29, 2.00, 8.00, 10.00),
    ("plaene", "gewicht"): (7.36, 0.29, 0.29, 2.00, 8.00, 10.00),
    ("plaene", "vorab"): (0.47, 0.29, 0.52, 0.71, 0.92, 0.78),
    ("plaene", "dr"): (0.51, 0.31, 0.52, 0.69, 0.84, 0.88),
}
FAMILY_NAME = {"gleich": "Gleiche Chancen", "arten": "Zwei Arten (nach Art)", "wunsch": "Gemischte Wünsche (Seed 1)", "plaene": "Zwei Pläne (Seed 1)"}
RULE_NAME = {"fest": "fest", "gewicht": "größtes Gewicht", "vorab": "Los vorab", "dr": "abhängig runden"}


@pytest.mark.parametrize("family, rule", list(TABLE))
def test_main_table_row(family, rule):
    res = rule_result(family, "spaet_nacht", rule)
    med, p95, top = E.cloud_numbers(res.cloud)
    got = (res.first.ratio, res.second.ratio, med, p95, top, res.worst.ratio)
    expected = TABLE[family, rule]
    assert [round(v, 2) for v in got] == pytest.approx(list(expected), abs=1e-9), got


def readme_row(family, rule):
    cells = [de(v) for v in TABLE[family, rule]]
    return f"| {FAMILY_NAME[family]} | {RULE_NAME[rule]} | " + " | ".join(cells) + " |"


def test_main_table_stands_in_the_readme():
    for family, rule in TABLE:
        assert readme_row(family, rule) in README, readme_row(family, rule)


def test_standard_errors_of_the_sampled_cells():
    res = rule_result("arten", "spaet_nacht", "vorab")
    assert (round(res.first.se, 2), round(res.second.se, 2), round(res.worst.se, 2)) == (0.07, 0.03, 0.09)
    assert (round(rule_result("arten", "spaet_nacht", "dr").first.se, 2), round(rule_result("wunsch", "spaet_nacht", "vorab").worst.se, 2)) == (0.02, 0.06)
    assert (round(rule_result("plaene", "spaet_nacht", "vorab").worst.se, 2), round(rule_result("plaene", "spaet_nacht", "dr").worst.se, 2)) == (0.10, 0.03)


def test_largest_standard_error_in_the_sampled_cells_is_at_most_0_10():
    for (family, rule) in TABLE:
        if rule in ("vorab", "dr"):
            res = rule_result(family, "spaet_nacht", rule)
            assert max(res.first.se, res.second.se, res.worst.se) <= 0.105


def test_share_far_from_the_mean():
    """P(|Z − μ| ≥ 4), n = 48, Spät und Nacht."""
    assert rule_result("gleich", "spaet_nacht", "fest").first.stat.share_far == 1.0
    assert rule_result("gleich", "spaet_nacht", "fest").second.stat.share_far == 0.0
    dr = rule_result("gleich", "spaet_nacht", "dr")
    assert (round(dr.first.stat.share_far * 2000), round(dr.second.stat.share_far * 2000)) == (87, 81)        # 4,35 % und 4,05 %
    assert round(100 * rule_result("arten", "spaet_nacht", "vorab").first.stat.share_far, 1) == 48.9
    assert round(100 * rule_result("arten", "spaet_nacht", "dr").first.stat.share_far, 1) == 1.8


def test_mean_over_all_teams_at_48_people_and_the_extreme_value():
    assert de(E.mean_ratio(48, 24), 3) == "0,511" and de(E.mean_ratio(48, 24)) == "0,51"
    # R = 24 = n/2 ist bei gleichen Chancen der größtmögliche Wert: Var(Z) ist höchstens (k/2)^2 bei Z in [0, k], der Nenner k * p (1 − p)
    assert (24 / 2) ** 2 / (24 * 0.25) == 24
    # die Rechnung "Zum Nachrechnen" in der README: Teamzahl 0 oder 24, je Wahrscheinlichkeit 1/2, gegen unabhängiges Würfeln
    team = rule_result("gleich", "spaet_nacht", "fest").first.stat
    assert team.fixed is False and de(rule_result("gleich", "spaet_nacht", "fest").first.ratio, 2) == "24,00"
    independent = 24 * 0.5 * (1 - 0.5)
    fixed_rule = 0.5 * (0 - 12) ** 2 + 0.5 * (24 - 12) ** 2
    assert (independent, fixed_rule, fixed_rule / independent) == (6.0, 144.0, 24.0)
    readme = " ".join((Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split())
    assert "24 · 0,25 = 6" in readme and "die Varianz ist 144, und R = 144/6 = 24" in readme


def test_random_teams_median_is_quieter_than_dr_in_the_four_instances():
    for family in C.FAMILIES:
        med_fest = E.cloud_numbers(rule_result(family, "spaet_nacht", "fest").cloud)[0]
        med_dr = E.cloud_numbers(rule_result(family, "spaet_nacht", "dr").cloud)[0]
        assert med_fest < med_dr - 0.05


# --- Eine unbeliebte Schicht (Nacht) -------------------------------------------------------------------------------------------------------------

# (Familie, Regel): (Team 1..24, schlechteste gefundene)
ONE_SHIFT = {
    ("gleich", "fest"): (8.00, 8.00), ("gleich", "gewicht"): (8.00, 8.00), ("gleich", "vorab"): (0.51, 0.51), ("gleich", "dr"): (0.51, 0.51),
    ("arten", "fest"): (9.88, 9.88), ("arten", "gewicht"): (9.88, 9.88), ("arten", "vorab"): (2.18, 2.29), ("arten", "dr"): (0.61, 0.57),
    ("wunsch", "fest"): (6.09, 7.03), ("wunsch", "gewicht"): (1.11, 4.67), ("wunsch", "vorab"): (0.60, 1.42), ("wunsch", "dr"): (0.60, 0.70),
    ("plaene", "fest"): (4.50, 9.00), ("plaene", "gewicht"): (4.50, 9.00), ("plaene", "vorab"): (0.64, 0.89), ("plaene", "dr"): (0.61, 0.94),
}


@pytest.mark.parametrize("family, rule", list(ONE_SHIFT))
def test_one_shift_row(family, rule):
    res = rule_result(family, "nacht", rule)
    assert (round(res.first.ratio, 2), round(res.worst.ratio, 2)) == pytest.approx(ONE_SHIFT[family, rule], abs=1e-9)
    if rule == "dr":
        assert res.worst.ratio - 4 * res.worst.se <= 1                          # die bewiesene Grenze


def test_the_other_rules_break_the_one_shift_bound_somewhere():
    assert rule_result("gleich", "nacht", "fest").worst.ratio > 1 and rule_result("wunsch", "nacht", "gewicht").worst.ratio > 1
    res = rule_result("wunsch", "nacht", "vorab")
    assert res.worst.ratio - 2 * res.worst.se > 1
    res = rule_result("arten", "nacht", "vorab")
    assert res.worst.ratio - 2 * res.worst.se > 1
    for family in C.FAMILIES:                                                    # feste Regel und Größtes Gewicht auf jeder der vier Instanzen über 1
        assert rule_result(family, "nacht", "fest").worst.ratio > 1 and rule_result(family, "nacht", "gewicht").worst.ratio > 1
    res = rule_result("plaene", "nacht", "vorab")
    assert res.worst.ratio + 2 * res.worst.se > 1 > res.worst.ratio - 2 * res.worst.se        # nicht trennbar von 1


# --- Welche zwei Schichtarten ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["gleich", "arten"])
def test_all_six_pairs_for_team_1_to_24(family):
    roster = S.make_roster(family, 48, "art", 1)
    parts = A.parts_fest(roster.Y, roster.D)
    assert len(parts) == 4
    for U in combinations(range(4), 2):
        st = team_ratio(roster, parts, U, S.team_first(48))
        if U in ((0, 1), (2, 3)):
            assert st.ratio == 24 and st.support == (0, 24)
        else:
            assert st.ratio == 0 and st.support == (12,)
        assert team_ratio(roster, parts, U, S.team_every_second(48)).ratio == 0
    for j in range(4):
        st = team_ratio(roster, parts, (j,), S.team_first(48))
        expected = {"gleich": (8, 8, 8, 8), "arten": (5.54, 5.54, 9.88, 9.88)}[family][j]
        assert round(st.ratio, 2) == expected


def test_the_fixed_rule_builds_four_plans_in_blocks_of_twelve():
    roster = S.fam_gleich(48)
    parts = A.parts_fest(roster.Y, roster.D)
    assert sorted(w for w, _ in parts) == [5, 5, 5, 5]
    patterns = []
    for _, a in parts:
        assert all(len(set(a[start:start + 12])) == 1 for start in range(0, 48, 12))
        patterns.append("".join(C.SHIFTS[a[start]][0] for start in range(0, 48, 12)))
    assert patterns == ["FTSN", "TFNS", "SNFT", "NSTF"]
    arten = S.fam_arten(48)
    assert sorted(w for w, _ in A.parts_fest(arten.Y, arten.D)) == [3, 3, 7, 7]


def test_same_plans_for_both_decomposition_rules():
    for family, numbering, expected, pair in [
        ("gleich", "art", True, (24.00, 24.00)), ("arten", "art", True, (24.00, 24.00)), ("arten", "wechsel", False, (11.71, 0.00)),
        ("arten", "mix", False, (13.74, 0.17)), ("wunsch", "art", False, (10.26, 0.86)),
    ]:
        roster = S.make_roster(family, 48, numbering, 1)
        assert E.same_decompositions(roster) == expected
        got = tuple(round(team_ratio(roster, parts, U2, S.team_first(48)).ratio, 2)
                    for parts in (A.parts_fest(roster.Y, roster.D), A.parts_gewicht(roster.Y, roster.D)))
        assert got == pair


# --- Bearbeitungsfolgen und Gleichstandsfolgen -----------------------------------------------------------------------------------------------------

def ordered_ratios(roster, builder, seed, runs=C.ORDER_RUNS):
    rng = flo_rng.SplitMix64(seed)
    out = []
    for _ in range(runs):
        order = list(range(48))
        rng.shuffle(order)
        out.append(team_ratio(roster, builder(roster.Y, roster.D, order), U2, S.team_first(48)).ratio)
    return out


def test_other_processing_orders_for_the_fixed_rule():
    values = ordered_ratios(S.fam_gleich(48), A.parts_fest, C.ORDER_SEED)
    assert statistics.median(values) == pytest.approx(C.ORDER_MEDIAN) and de(C.ORDER_MEDIAN) == "0,17"
    assert min(values) == C.ORDER_MIN and max(values) == pytest.approx(C.ORDER_MAX) and de(C.ORDER_MAX) == "2,67"
    assert sum(v == 0 for v in values) == 45 and sum(v > 1 for v in values) == 24
    arten = ordered_ratios(S.fam_arten(48), A.parts_fest, C.ORDER_SEED)
    assert all(v > 1 for v in arten) and (de(statistics.median(arten)), de(min(arten)), de(max(arten))) == ("3,81", "2,43", "6,86")


def test_other_tie_orders_for_the_heaviest_plan_rule():
    values = ordered_ratios(S.fam_gleich(48), A.parts_gewicht, C.TIE_SEED)
    assert statistics.median(values) == pytest.approx(C.TIE_EQUAL_MEDIAN) and max(values) == pytest.approx(C.TIE_EQUAL_MAX)
    assert (de(C.TIE_EQUAL_MEDIAN), de(C.TIE_EQUAL_MAX)) == ("0,17", "4,17") and not any(v == 24 for v in values)
    arten = ordered_ratios(S.fam_arten(48), A.parts_gewicht, C.TIE_SEED)
    assert all(v == 24 for v in arten)


def test_shift_order_decides_the_mixed_wishes_preset():
    """Feste Regel auf „Gemischte Wünsche“: in 8 der 24 Schichtfolgen streut Team 1 bis 24 mindestens 9,6-fach, in den 16 übrigen höchstens 2,2-fach."""
    roster = S.fam_wunsch(48, 1)
    values = [team_ratio(roster, A.parts_fest(roster.Y, roster.D, None, so), U2, S.team_first(48)).ratio for so in permutations(range(4))]
    high = [v for v in values if v >= 9.6]
    low = [v for v in values if v <= 2.2]
    assert len(high) == 8 and len(low) == 16
    assert (de(min(values)), de(max(values))) == ("0,23", "11,74")
    for family in ("gleich", "arten"):
        r = S.make_roster(family, 48, "art", 1)
        values = [team_ratio(r, A.parts_fest(r.Y, r.D, None, so), U2, S.team_first(48)).ratio for so in permutations(range(4))]
        assert sum(v == 24 for v in values) == 8


# --- Abhängiges Runden mit fester Kreiswahl -------------------------------------------------------------------------------------------------------

def dr_lowest_node(Y, D, rng):
    """Abhängiges Runden mit fester Kreiswahl: Start beim kleinsten offenen Knoten, dann stets der kleinste Nachbar (P1 bis P3 gelten weiter)."""
    x = [list(row) for row in Y]
    n = len(x)
    adj = DR.open_graph(x, D)                                  # Nachbarlisten sind aufsteigend sortiert und bleiben es beim Entfernen
    while adj:
        u = min(adj)
        path, seen, prev = [u], {u: 0}, -1
        while True:
            v = next(v for v in adj[u] if v != prev)
            if v in seen:
                cycle = path[seen[v]:]
                break
            seen[v] = len(path)
            path.append(v)
            prev, u = u, v
        first, second, up, down = DR.step_sizes(x, D, cycle)
        DR.apply_step(x, first, second, up if rng.below(up + down) < down else -down)
        for i, j in first + second:
            if not 0 < x[i][j] < D:
                for a, b in ((i, n + j), (n + j, i)):
                    adj[a].remove(b)
                    if not adj[a]:
                        del adj[a]
    return tuple(row.index(D) for row in x)


def test_deterministic_cycle_choice_breaks_the_equal_treatment():
    for family, expected in (("gleich", "0,00"), ("arten", "0,07"), ("wunsch", "0,05")):
        roster = S.make_roster(family, 48, "art", 1)
        rng = flo_rng.SplitMix64(77)
        lot = ST._from_groups("dr", [[(1, dr_lowest_node(roster.Y, roster.D, rng))] for _ in range(2000)], 1)
        assert ST.all_plans_valid(roster, lot)
        st = ST.team_stat(ST.unpopular_matrix(lot, U2), lot, ST.promised_units(roster, U2), roster.D, S.team_first(48))
        assert de(st.ratio) == expected
        if family == "gleich":
            assert de(E.mean_ratio(48, 24)) == "0,51" and st.ratio < 0.01


# --- Vierzig neue Instanzen ----------------------------------------------------------------------------------------------------------------------

def test_forty_new_instances_median_and_team_1_to_24():
    summary = {}
    for family in ("wunsch", "plaene"):
        meds, p95s, firsts = [], [], []
        for seed in range(101, 121):
            roster = S.fam_wunsch(48, seed) if family == "wunsch" else S.fam_plaene(48, seed)
            lot = ST.lottery_from_parts("fest", A.parts_fest(roster.Y, roster.D), roster.D)
            P = ST.promised_units(roster, U2)
            W = ST.unpopular_matrix(lot, U2)
            Cov, weight = ST.covariance_units(W, lot, P, roster.D)
            cloud = ST.ratios_many(Cov, weight, ST.random_team_members(48, C.CLOUD_TEAMS, seed), ST.base_units(P, roster.D))
            med, p95, _ = E.cloud_numbers(cloud)
            meds.append(med)
            p95s.append(p95)
            firsts.append(ST.team_stat(W, lot, P, roster.D, S.team_first(48)).ratio)
        assert sum(m < 0.5 for m in meds) == 20
        summary[family] = (de(min(meds)), de(max(meds)), de(min(p95s)), de(max(p95s)), de(min(firsts)), de(max(firsts)),
                           de(statistics.median(firsts)), sum(f > 1 for f in firsts))
    assert summary["wunsch"] == ("0,36", "0,41", "1,20", "1,43", "8,36", "12,65", "10,47", 20)
    assert summary["plaene"] == ("0,14", "0,33", "1,92", "2,27", "1,00", "12,25", "8,00", 19)


def test_independent_rolling_hits_all_quotas_rarely():
    values = {f: ST.all_quotas_independent(S.make_roster(f, 48, "art", 1)) for f in C.FAMILIES}
    assert {f: de(100 * v, 2) for f, v in values.items()} == {"gleich": "0,30", "arten": "0,33", "wunsch": "0,44", "plaene": "0,93"}


# --- Presets --------------------------------------------------------------------------------------------------------------------------------------

PRESET_VALUES = {
    "48 Gleiche, feste Regel": (24.00, 0.0, 12.0),
    "Dieselben, abhängig gerundet": (0.51, 0.0, 12.0),
    "Jede zweite Nummer": (0.00, 0.0, 12.0),
    "Zwei Arten: Los vorab": (3.69, 0.07, 7.2),
    "Eine Schichtart: die Zusage": (0.57, 0.02, 4.8),
    "Gemischte Wünsche": (10.26, 0.0, 11.22),
}


@pytest.mark.parametrize("name", list(PRESET_VALUES))
def test_preset_values_in_app_and_readme(name):
    s = E.Settings(**C.PRESETS[name])
    res = rule_result(s.familie, s.unbeliebt, s.regel, s.nummerierung, s.n, s.seed)
    view = E.team_view_for(res, s.team, s.seed)
    ratio, se, mu = PRESET_VALUES[name]
    assert (round(view.ratio, 2), round(view.se, 2), round(view.stat.mu, 2)) == (ratio, se, mu)
    shown = de(ratio) + (f" ± {de(se)}" if se else "")
    assert f"| {name} | {shown} |" in README


def test_random_team_counts_in_the_preset_texts():
    s = E.Settings(**C.PRESETS["Zwei Arten: Los vorab"])
    res = rule_result(s.familie, s.unbeliebt, s.regel)
    assert E.count_above(res.cloud, res.first.ratio) == 0
    s = E.Settings(**C.PRESETS["Jede zweite Nummer"])
    res = rule_result(s.familie, s.unbeliebt, s.regel)
    assert E.count_above(res.cloud, res.second.ratio) == 1536


# --- Gespeicherte Reihe (Experiment 4) -----------------------------------------------------------------------------------------------------------

CURVE_TEXT = {4: "1,05", 8: "1,13", 12: "1,32", 24: "2,07", 48: "3,65", 96: "6,89"}


def test_curve_values_and_monotony():
    points = K.load_curve()["points"]
    ones = [points[str(n)]["vorab"]["erste"]["value"] for n in K.N_ALL]
    assert {n: de(v) for n, v in zip(K.N_ALL, ones)} == CURVE_TEXT
    assert ones == sorted(ones)
    assert [points[str(n)]["vorab"]["erste"]["se"] for n in (24, 48, 96)] == pytest.approx([0.012, 0.0149, 0.0289], abs=5e-5)
    for n in K.N_ALL:
        assert points[str(n)]["vorab"]["zweite"]["value"] < 0.5                   # Team halb und halb
        assert points[str(n)]["dr"]["erste"]["value"] < 1                          # abhängiges Runden hier unter 1
    assert all(f"| {n} | {CURVE_TEXT[n]}" in README for n in K.N_ALL)


@pytest.mark.parametrize("n", [4, 8, 12])
def test_curve_exact_points_recomputed(n):
    stored = K.load_curve()["points"][str(n)]["vorab"]
    for team, value in K.exact_vorab(n).items():
        assert stored[team]["fraction"] == f"{value.numerator}/{value.denominator}"
        assert stored[team]["value"] == pytest.approx(float(value), abs=1e-6)
    assert K.count_exact_draws(n) == {4: 144, 8: 1680, 12: 22176}[n]


def test_curve_exact_fractions():
    points = K.load_curve()["points"]
    assert points["4"]["vorab"]["erste"]["fraction"] == "22/21" and points["4"]["vorab"]["zweite"]["fraction"] == "10/21"
    assert points["8"]["vorab"]["erste"]["fraction"] == "331/294" and points["12"]["vorab"]["erste"]["fraction"] == "115463/87318"


def test_curve_sample_point_is_reproducible():
    """Der gespeicherte Stichprobenpunkt n = 24 (Los vorab) wird bitgleich neu erzeugt; alle Punkte prüft tools/flo_make_curve.py --check."""
    stored = K.load_curve()["points"]["24"]["vorab"]
    for team, (value, se) in K.sampled_point(24, "vorab", K.CURVE_SEED, runs=K.RUNS[24]).items():
        assert value == pytest.approx(stored[team]["value"], abs=1e-5) and se == pytest.approx(stored[team]["se"], abs=1e-5)


# --- Reiter ----------------------------------------------------------------------------------------------------------------------------------------

REITER = {
    # Vorlage: (c*, Gleichlos, 1 − x, 1/x, (kleinster, Median, größter) Vorrang)
    "drei": ("0,910", "0,540", "0,892", "0,908", ("0,095", "0,095", "0,902")),
    "acht_schief": ("0,689", "0,611", "0,662", "0,636", ("0,315", "0,333", "0,519")),
    "acht_gleich": ("0,656", "0,656", "0,656", "0,656", ("0,393", "0,393", "0,393")),
}


@pytest.mark.parametrize("template", list(REITER))
def test_reiter_values(template):
    cstar, equal, one_minus, inverse, spread = REITER[template]
    x = CR.TEMPLATES[template]
    assert de(CR.best_common_share(x), 3) == cstar
    assert de(min(CR.service_shares("fv", x)), 3) == cstar
    assert de(min(CR.service_shares("gleich", x)), 3) == equal
    assert de(min(CR.service_shares("los_1mx", x)), 3) == one_minus
    assert de(min(CR.service_shares("los_1x", x)), 3) == inverse
    assert tuple(de(v, 3) for v in CR.priority_spread(x)) == spread


def test_reiter_table_in_the_readme():
    names = {"drei": "drei (0,90 / 0,05 / 0,05)", "acht_schief": "acht, schief", "acht_gleich": "acht gleiche"}
    for template, (cstar, equal, one_minus, inverse, spread) in REITER.items():
        row = f"| {names[template]} | {cstar} | {equal} | {one_minus} | {inverse} | {' / '.join(spread)} |"
        assert row in README, row


def test_reiter_three_requests_largest_first():
    x = CR.TEMPLATES["drei"]
    assert de(min(CR.service_shares("vorrang", x, (0, 1, 2))), 3) == "0,095"


# --- Nachrechnung der auffälligen Nummern-Teams und die gröbere Schranke ---------------------------------------------------------------------------

def test_renumbering_check_of_the_conspicuous_number_teams():
    """n = 48, Spät und Nacht, Zufalls-Seed 1: dieselben Personen in 20 anderen Nummerierungen (README „Auffällige Nummern-Teams“)."""
    assert C.NUMBERING_RUNS == 20 and "20 ausgelosten anderen Nummerierungen" in README
    team = S.team_first(48)
    equal = E.renumbered_ratios(S.fam_gleich(48), U2, "fest", team, 1)
    text = " ".join(README.split())
    assert len(equal) == 20 and (de(min(equal)), de(max(equal))) == ("0,00", "1,50") and "bei 0,00 bis 1,50" in text
    assert not E.is_one_type(S.fam_gleich(48), team)
    arten = S.fam_arten(48)
    assert E.is_one_type(arten, team)
    assert E.renumbered_ratios(arten, U2, "gewicht", team, 1) == (24.0,) * 20
    assert E.is_one_type(S.fam_arten(48, "wechsel"), S.team_every_second(48)) and not E.is_one_type(S.fam_arten(48, "wechsel"), team)
    assert "R bleibt in allen 20 bei 24,00" in text


def test_renumbering_means_the_same_as_renaming_the_people():
    """Gegenprobe auf anderem Weg: Zeilen umsortieren und dieselben Personen mitnehmen gibt dieselben Werte."""
    roster = S.fam_wunsch(12, 3)
    team = S.team_first(12)
    values = E.renumbered_ratios(roster, U2, "fest", team, 5, runs=4)
    rng = S.stream(S.TAG_NUMBERING, 5, 12)
    for value in values:
        order = list(range(12))
        rng.shuffle(order)                                              # neue Nummer -> alte Person
        renamed = S.Roster(tuple(roster.Y[p] for p in order), roster.D)
        new_team = tuple(sorted(order.index(i) for i in team))
        assert team_ratio(renamed, A.parts_fest(renamed.Y, renamed.D), U2, new_team).ratio == pytest.approx(value, abs=1e-12)


def test_two_shift_bound_does_not_hold_for_other_rules():
    assert C.TWO_SHIFT_BOUND == 6
    assert rule_result("gleich", "spaet_nacht", "fest").first.ratio == 24
    point = K.load_curve()["points"]["96"]["vorab"]["erste"]
    assert point["value"] - 4 * point["se"] > 6 and de(point["value"]) == "6,89"
    for family in C.FAMILIES:                                           # abhängiges Runden liegt auf den vier Instanzen weit darunter
        assert rule_result(family, "spaet_nacht", "dr").worst.ratio < 6


# --- App- und README-Texte ---------------------------------------------------------------------------------------------------------------------------

def test_conditions_of_the_extreme_value_stand_together_in_readme_and_app():
    """Das Extrembeispiel der festen Regel steht nie ohne beide Zusätze: Bearbeitungsfolge und die zwei unbeliebten Schichtarten."""
    for paragraph in re.split(r"\n\s*\n", README):
        if re.search(r"(R = 24|24-Fach|24,00-fach|Streuungszahl 24)", paragraph) and "|" not in paragraph:
            assert ("Bearbeitung" in paragraph or "zuerst" in paragraph) and "Spät und Nacht" in paragraph, paragraph
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "Person 1 zuerst" in app and "bei Früh und Nacht immer genau 12" in E.fixed_sentence_teams("fest", 48)


def test_readme_states_the_test_numbers_it_uses():
    assert "2 000 Ziehungen" in README and "200 Auslosungen" in README
    assert C.DR_DRAWS == 2000 and C.VORAB_RUNS == 200 and C.CLOUD_TEAMS == 2000 and C.SEARCH_STARTS == 16
