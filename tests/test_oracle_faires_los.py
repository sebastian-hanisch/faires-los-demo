"""Orakel: jeder Kern gegen einen anderen Rechenweg (Aufzählung, Brüche, LP von scipy). Nichts hiervon benutzt die Funktion, die es prüft."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import exp, factorial

import numpy as np
import pytest

import flo_algorithm as A
import flo_contention as CR
import flo_curve as K
import flo_evaluation as E
import flo_rng
import flo_rounding as DR
import flo_scenario as S
import flo_stats as ST

U2 = (2, 3)


# --- Aufzählung aller Pläne ---------------------------------------------------------------------------------------------------------------------

def plans_on_support(rows, quota):
    """Alle Pläne mit genau `quota` Personen je Schichtart, die nur Zellen mit positivem Wert nutzen (lexikografisch sortiert)."""
    n = len(rows)
    out = []

    def go(i, left, acc):
        if i == n:
            out.append(tuple(acc))
            return
        for j in range(4):
            if rows[i][j] > 0 and left[j] > 0:
                left[j] -= 1
                go(i + 1, left, acc + [j])
                left[j] += 1

    go(0, [quota] * 4, [])
    return out


def oracle_decompose(Y, D, pick):
    rest = [list(r) for r in Y]
    left, parts = D, []
    while left:
        options = plans_on_support(rest, len(Y) // 4)
        a = pick(options, rest)
        w = min(rest[i][a[i]] for i in range(len(Y)))
        parts.append((w, a))
        left -= w
        for i, j in enumerate(a):
            rest[i][j] -= w
    return parts


def pick_lex(options, rest, order=None, shifts=None):
    order = range(len(rest)) if order is None else order
    shifts = range(4) if shifts is None else shifts
    rank = {j: r for r, j in enumerate(shifts)}
    return min(options, key=lambda a: tuple(rank[a[i]] for i in order))


def pick_weight(options, rest, tie=None):
    tie = range(len(rest)) if tie is None else tie
    return min(options, key=lambda a: (-sum(rest[i][a[i]] for i in range(len(rest))), tuple(a[i] for i in tie)))


def small_instances():
    out = [S.fam_gleich(8), S.fam_arten(8), S.fam_arten(8, "wechsel")]
    out += [S.fam_wunsch(8, s) for s in range(1, 13)] + [S.fam_plaene(8, s) for s in range(1, 13)]
    return out


def test_feste_regel_matches_enumeration():
    for roster in small_instances():
        assert A.parts_fest(roster.Y, roster.D) == oracle_decompose(roster.Y, roster.D, pick_lex)


def test_feste_regel_with_other_orders_matches_enumeration():
    rng = flo_rng.SplitMix64(3)
    for roster in small_instances():
        order, shifts = A.draw_relabeling(8, rng)
        expected = oracle_decompose(roster.Y, roster.D, lambda o, r: pick_lex(o, r, order, shifts))
        assert A.parts_fest(roster.Y, roster.D, order, shifts) == expected


def test_groesstes_gewicht_matches_enumeration_with_and_without_other_ties():
    rng = flo_rng.SplitMix64(4)
    for roster in small_instances():
        assert A.parts_gewicht(roster.Y, roster.D) == oracle_decompose(roster.Y, roster.D, pick_weight)
        order = list(range(8))
        rng.shuffle(order)
        expected = oracle_decompose(roster.Y, roster.D, lambda o, r: pick_weight(o, r, order))
        assert A.parts_gewicht(roster.Y, roster.D, order) == expected


@pytest.mark.parametrize("n", [8, 24, 48])
def test_maxweight_value_matches_scipy(n):
    """Nur der Wert: welche von mehreren gleich schweren Pläne scipy wählt, ist löserabhängig."""
    scipy_opt = pytest.importorskip("scipy.optimize")
    for seed in range(8):
        roster = S.fam_wunsch(n, seed)
        a = A.maxweight_assignment(roster.Y)
        cost = np.array([[roster.Y[i][j] if roster.Y[i][j] else -10**6 for j in range(4) for _ in range(n // 4)] for i in range(n)])
        r, c = scipy_opt.linear_sum_assignment(cost, maximize=True)
        assert sum(roster.Y[i][a[i]] for i in range(n)) == int(cost[r, c].sum())


# --- Abhängiges Runden --------------------------------------------------------------------------------------------------------------------------

def thin_instances():
    """Dünn besetzte Instanzen mit vier Personen (dicht besetzte sprengen den exakten Entscheidungsbaum)."""
    return [S.two_four_cycles(), S.eight_cycle(),
            S.Roster(((3, 0, 7, 0), (7, 0, 3, 0), (0, 4, 0, 6), (0, 6, 0, 4)), 10),
            S.Roster(((6, 4, 0, 0), (0, 6, 4, 0), (0, 0, 6, 4), (4, 0, 0, 6)), 10)]


def test_dr_exact_tree_has_the_promised_chances_and_negative_correlation_at_each_shift():
    for roster in thin_instances():
        dist = DR.dr_exact(roster.Y, roster.D)
        assert sum(dist.values()) == 1
        for i in range(4):
            for j in range(4):
                assert sum(p for a, p in dist.items() if a[i] == j) == Fraction(roster.Y[i][j], roster.D)      # (P1) exakt
        assert all(A.check_plan(roster.Y, a) for a in dist)                                                       # (P2)
        for j in range(4):                                                                                         # (P3) an den Schichtknoten
            for r in range(2, 5):
                for people in combinations(range(4), r):
                    for b in (True, False):
                        joint = sum(p for a, p in dist.items() if all((a[i] == j) == b for i in people))
                        prod = 1
                        for i in people:
                            y = Fraction(roster.Y[i][j], roster.D)
                            prod *= y if b else 1 - y
                        assert joint <= prod


def test_dr_sampling_matches_the_exact_tree():
    for roster in thin_instances():
        dist = DR.dr_exact(roster.Y, roster.D)
        rng = flo_rng.SplitMix64(12)
        counts = {}
        runs = 20000
        for _ in range(runs):
            a = DR.dr_draw(roster.Y, roster.D, rng)
            counts[a] = counts.get(a, 0) + 1
        assert set(counts) <= set(dist)
        for a, p in dist.items():
            p = float(p)
            assert abs(counts.get(a, 0) / runs - p) <= 4.5 * (p * (1 - p) / runs) ** 0.5 + 1e-12


# --- Die gröbere Schranke R <= 6 bei zwei unbeliebten Schichtarten ------------------------------------------------------------------------------

def test_two_shift_bound_inequality_per_person():
    """Schritt der Rechnung im 📐-Teil: Die zwei Schichtarten, in denen zusammen höchstens 1/2 liegt, haben y(1−y) zusammen höchstens 1,5 p(1−p).
    Alle Zeilen in Vierzigsteln; die größte Ausschöpfung ist genau 3/2 (bei p = 1/2, eine Chance 1/2)."""
    D = 40
    top = Fraction(0)
    for a, b, c in product(range(D + 1), repeat=3):
        if a + b + c > D:
            continue
        row = (a, b, c, D - a - b - c)
        p = Fraction(a + b, D)
        if p in (0, 1):
            continue
        pair = (0, 1) if p < Fraction(1, 2) else (2, 3)
        if p == Fraction(1, 2):
            pair = max(((0, 1), (2, 3)), key=lambda two: sum(row[j] * (D - row[j]) for j in two))
        top = max(top, sum(Fraction(row[j] * (D - row[j]), D * D) for j in pair) / (p * (1 - p)))
    assert top == Fraction(3, 2)


def test_two_shift_bound_on_exact_trees():
    """Gegenprobe am exakten Entscheidungsbaum: kleine Instanzen, alle Teams, alle sechs Paare. Hier ist R nie über 2; über 1 kommt es vor."""
    rng = flo_rng.SplitMix64(5)
    rosters = thin_instances()
    while len(rosters) < 40:
        mixture = []
        for _ in range(2 + rng.below(2)):
            plan = [0, 1, 2, 3]
            rng.shuffle(plan)
            mixture.append((1 + rng.below(6), plan))
        total = sum(w for w, _ in mixture)
        rosters.append(S.Roster(tuple(tuple(sum(w for w, a in mixture if a[i] == j) for j in range(4)) for i in range(4)), total))
    top = Fraction(0)
    for roster in rosters:
        plans = [(q, a) for a, q in DR.dr_exact(roster.Y, roster.D).items()]
        for U in combinations(range(4), 2):
            for k in range(1, 5):
                for team in combinations(range(4), k):
                    var, base = fraction_ratio(plans, roster, U, team)
                    if base:
                        top = max(top, var / base)
                        assert var <= 6 * base
    assert 1 < top <= 2


# --- Los vorab ------------------------------------------------------------------------------------------------------------------------------------

def test_vorab_exact_curve_matches_explicit_relabelling_for_n4():
    """n = 4, alle 24 Personenfolgen mal 24 Schichtfolgen: umbenennen, mit der Aufzählung zerlegen, zurückbenennen."""
    roster = S.fam_arten(4)
    totals = {"erste": Fraction(0), "zweite": Fraction(0)}
    for order in permutations(range(4)):
        for shifts in permutations(range(4)):
            renamed = [[roster.Y[p][shifts[j]] for j in range(4)] for p in order]
            for w, a in oracle_decompose(renamed, roster.D, pick_lex):
                plan = [None] * 4
                for pos, p in enumerate(order):
                    plan[p] = shifts[a[pos]]
                for kind, team in (("erste", (0, 1)), ("zweite", (0, 2))):
                    mu = sum(Fraction(sum(roster.Y[i][j] for j in U2), roster.D) for i in team)
                    z = sum(1 for i in team if plan[i] in U2)
                    totals[kind] += Fraction(w, roster.D) * (z - mu) ** 2
    base = {k: sum(Fraction(sum(roster.Y[i][j] for j in U2), roster.D) * (1 - Fraction(sum(roster.Y[i][j] for j in U2), roster.D)) for i in t)
            for k, t in (("erste", (0, 1)), ("zweite", (0, 2)))}
    values = {k: totals[k] / 576 / base[k] for k in totals}
    assert values == {"erste": Fraction(22, 21), "zweite": Fraction(10, 21)}
    assert K.exact_vorab(4) == values


def test_handshake_vorab_and_dr_give_every_team_two_thirds(handshake):
    """Handbeispiel A: abhängiges Runden und Los vorab geben jedem der sechs Teams R = 2/3."""
    people = range(4)
    P = {i: Fraction(1, 2) for i in people}
    dr = DR.dr_exact(handshake.Y, handshake.D)
    vorab = {}
    for order in permutations(range(8)):
        if tuple(x for x in order if x >= 4) != (4, 5, 6, 7):    # die sicheren Personen ändern nichts: nur die Reihenfolgen der vier offenen
            continue
        for shifts in permutations(range(4)):
            for w, a in A.parts_fest(handshake.Y, handshake.D, order, shifts):
                vorab[a] = vorab.get(a, 0) + Fraction(w, 2)
    norm = sum(vorab.values())
    for dist, total in ((dr, 1), (vorab, norm)):
        for team in combinations(people, 2):
            mu = sum(P[i] for i in team)
            var = sum(p * (sum(1 for i in team if a[i] == 3) - mu) ** 2 for a, p in dist.items()) / total
            assert var / sum(P[i] * (1 - P[i]) for i in team) == Fraction(2, 3)


# --- Streuungszahl und Teammittel ---------------------------------------------------------------------------------------------------------------

def fraction_ratio(plans, roster, U, team):
    """R aus (Gewicht, Plan)-Liste in Brüchen, ohne numpy und ohne flo_stats."""
    total = sum(w for w, _ in plans)
    p = {i: Fraction(sum(roster.Y[i][j] for j in U), roster.D) for i in team}
    mu = sum(p.values())
    var = sum(Fraction(w, total) * (sum(1 for i in team if a[i] in U) - mu) ** 2 for w, a in plans)
    base = sum(v * (1 - v) for v in p.values())
    return var, base


def test_team_stat_matches_fraction_arithmetic():
    for seed in range(30):
        roster = S.fam_wunsch(8, seed) if seed % 2 else S.fam_plaene(8, seed)
        rule = ("fest", "gewicht", "vorab", "dr")[seed % 4]
        lot = ST.build_lottery(roster, rule, seed, draws=40, runs=5)
        plans = [(int(w), tuple(int(v) for v in row)) for row, w in zip(lot.rows, lot.weights)]
        for U in ((3,), U2):
            P = ST.promised_units(roster, U)
            W = ST.unpopular_matrix(lot, U)
            for team in ((0, 1, 2, 3), (0, 2, 4, 6), (1, 2, 5, 7)):
                var, base = fraction_ratio(plans, roster, U, team)
                st = ST.team_stat(W, lot, P, roster.D, team)
                if base == 0:
                    assert st.fixed
                else:
                    assert st.ratio == pytest.approx(float(var / base), rel=1e-12)


def test_mean_over_all_teams_is_n_minus_k_over_n_minus_1_for_every_exact_lottery():
    """Gegenprobe zu „bei jedem exakten Los“: zufällige Mischungen beliebiger Pläne (jede Mischung ist ein exaktes Los zu ihren eigenen Chancen)."""
    rng = flo_rng.SplitMix64(17)
    for _ in range(12):
        mixture = []
        for _ in range(2 + rng.below(4)):
            plan = [j for j in range(4) for _ in range(2)]
            rng.shuffle(plan)
            mixture.append((1 + rng.below(5), tuple(plan)))
        total = sum(w for w, _ in mixture)
        roster = S.Roster(tuple(tuple(sum(w for w, a in mixture if a[i] == j) for j in range(4)) for i in range(8)), total)
        U = U2 if rng.below(2) else (1,)
        for k in (2, 3, 4, 6):
            num = den = Fraction(0)
            for team in combinations(range(8), k):
                var, base = fraction_ratio(mixture, roster, U, team)
                num += var
                den += base
            if den:
                assert num / den == Fraction(8 - k, 7)


def test_equal_people_and_number_blind_rule_every_team_exactly_n_minus_k_over_n_minus_1():
    """Gegenprobe „alle Teams genau (n−k)/(n−1)“ nur bei gleichen Personen UND nummernblinder Regel; die feste Regel verletzt es."""
    roster = S.fam_gleich(4)
    dist = {}
    for order in permutations(range(4)):
        for shifts in permutations(range(4)):
            for w, a in A.parts_fest(roster.Y, roster.D, order, shifts):
                dist[a] = dist.get(a, 0) + w
    plans = [(w, a) for a, w in dist.items()]
    exact_dr = [(p, a) for a, p in DR.dr_exact(S.two_four_cycles().Y, 2).items()]
    assert exact_dr
    for k in (1, 2, 3):
        for team in combinations(range(4), k):
            for U in combinations(range(4), 2):
                var, base = fraction_ratio(plans, roster, U, team)
                assert var / base == Fraction(4 - k, 3)
    fest = [(w, a) for w, a in A.parts_fest(roster.Y, roster.D)]
    values = {fraction_ratio(fest, roster, U2, t)[0] / fraction_ratio(fest, roster, U2, t)[1] for t in combinations(range(4), 2)}
    assert len(values) > 1


def test_dr_is_number_blind_exactly():
    """Abhängiges Runden: Umbenennen der Personen benennt nur die Planverteilung um (exakter Entscheidungsbaum)."""
    for roster in thin_instances():
        base = DR.dr_exact(roster.Y, roster.D)
        for order in ((2, 0, 3, 1), (3, 2, 1, 0)):               # neue Nummer -> alte Person
            renamed = DR.dr_exact(tuple(roster.Y[p] for p in order), roster.D)
            assert renamed == {tuple(a[p] for p in order): q for a, q in base.items()}


def test_decomposition_rules_are_not_number_blind():
    """Gegenbeispiel: feste Regel und Größtes Gewicht geben einem Team nach dem Umbenennen (samt Team) eine andere Streuungszahl."""
    roster = S.fam_gleich(8)
    order = [7, 0, 6, 1, 5, 2, 4, 3]                             # neue Nummer -> alte Person
    renamed = S.Roster(tuple(roster.Y[p] for p in order), roster.D)
    team = (0, 1, 2, 3)
    new_team = tuple(sorted(order.index(i) for i in team))
    for rule in ("fest", "gewicht"):
        a = ST.build_lottery(roster, rule, 1)
        b = ST.build_lottery(renamed, rule, 1)
        va = ST.team_stat(ST.unpopular_matrix(a, U2), a, ST.promised_units(roster, U2), roster.D, team).ratio
        vb = ST.team_stat(ST.unpopular_matrix(b, U2), b, ST.promised_units(renamed, U2), renamed.D, new_team).ratio
        assert (va, vb) == (4, 0)


# --- Kleinste Beispiele und Handbeispiele ------------------------------------------------------------------------------------------------------------

def test_handshake_c_two_four_cycles(two_cycles):
    ex = E.example_result("vierer")
    plans = plans_on_support(two_cycles.Y, 1)
    assert len(plans) == 4 and len(ex.plans) == 4
    values = {}
    for rule, dist in (("fest", {a: probs["fest"] for a, probs in ex.plans}), ("dr", {a: probs["dr"] for a, probs in ex.plans})):
        for team in combinations(range(4), 2):
            var, base = fraction_ratio([(p * 4, a) for a, p in dist.items() if p], two_cycles, U2, team)
            values[rule, team] = var / base
    assert values["fest", (0, 2)] == 2 and values["dr", (0, 2)] == 1
    assert values["fest", (1, 3)] == 2 and values["dr", (1, 3)] == 1
    assert values["fest", (0, 3)] == 0 and values["dr", (0, 3)] == 1
    assert values["fest", (0, 1)] == 0 and values["dr", (0, 1)] == 0
    for rule in ("fest", "dr"):
        assert sum(values[rule, t] for t in combinations(range(4), 2)) / 6 == Fraction(2, 3)
    assert ex.ratios == {"dr": 1, "fest": 2, "gewicht": 2, "vorab": 1}


def test_handshake_d_and_h9a_eight_cycle_has_exactly_two_plans_and_no_rounded_lottery(eight_cycle):
    plans = plans_on_support(eight_cycle.Y, 1)
    assert plans == [(0, 2, 1, 3), (2, 1, 3, 0)]
    z = sorted(sum(1 for i in (1, 3) if a[i] in U2) for a in plans)
    assert z == [0, 2]                                          # nie 1, Erwartung 1
    ex = E.example_result("achter")
    assert ex.ratios == {"dr": 2, "fest": 2, "gewicht": 2, "vorab": 2} and ex.mean_z == 1 and ex.support == (0, 2)
    assert all(p == Fraction(1, 2) for _, probs in ex.plans for p in probs.values())
    # je einzelner Schichtart höchstens 1
    for j in range(4):
        for k in range(1, 5):
            for team in combinations(range(4), k):
                var, base = fraction_ratio([(1, a) for a in plans], eight_cycle, (j,), team)
                assert base == 0 or var / base <= 1


def test_h9b_closed_four_cycle_couples_opposite_cells_but_not_inside_a_larger_support():
    closed = S.two_four_cycles()
    for a in plans_on_support(closed.Y, 1):
        assert (a[0] == 0) == (a[1] == 2)                       # Person 1 Früh <=> Person 2 Spät
    larger = [[1, 0, 1, 1], [1, 1, 1, 0], [0, 1, 0, 1], [1, 1, 0, 1]]
    plans = plans_on_support(larger, 1)
    assert any((a[0] == 0) != (a[1] == 2) for a in plans)        # im größeren Träger kommen sie nicht immer gemeinsam


def test_h9c_which_two_shift_types_eight_equal_people():
    roster = S.fam_gleich(8)
    parts = oracle_decompose(roster.Y, roster.D, pick_lex)
    assert parts == A.parts_fest(roster.Y, roster.D)
    values = {U: fraction_ratio(parts, roster, U, (0, 1, 2, 3)) for U in combinations(range(4), 2)}
    got = {U: v / b for U, (v, b) in values.items()}
    assert got == {(0, 1): 4, (0, 2): 0, (0, 3): 0, (1, 2): 0, (1, 3): 0, (2, 3): 4}


def test_h6b_heaviest_plan_separates_the_types_under_every_tie_order():
    roster = S.fam_arten(4)
    for tie in permutations(range(4)):
        lot = ST.lottery_from_parts("gewicht", A.parts_gewicht(roster.Y, roster.D, list(tie)), roster.D)
        st = ST.team_stat(ST.unpopular_matrix(lot, U2), lot, ST.promised_units(roster, U2), roster.D, (0, 1))
        assert st.ratio == 2


def test_negative_correlation_is_not_forced_by_the_marginals_of_spanning_trees():
    """Absatz „Und bei Bäumen?“: Zwei Dreiecke an einem Punkt, jeder Spannbaum lässt je Dreieck eine Kante weg. Koppelt man die weggelassenen Kanten,
    stimmt jede Einzelwahrscheinlichkeit (2/3), zwei Kanten aus verschiedenen Dreiecken sind aber positiv korreliert."""
    coupled = [((i, i), Fraction(1, 3)) for i in range(3)]       # weggelassene Kante im ersten und im zweiten Dreieck
    uniform = [((i, j), Fraction(1, 9)) for i in range(3) for j in range(3)]
    for dist in (coupled, uniform):
        assert all(sum(p for (i, _), p in dist if i != e) == Fraction(2, 3) for e in range(3))
        assert all(sum(p for (_, j), p in dist if j != e) == Fraction(2, 3) for e in range(3))
    both = sum(p for (i, j), p in coupled if i != 0 and j != 0)
    assert both > Fraction(2, 3) ** 2
    assert sum(p for (i, j), p in uniform if i != 0 and j != 0) == Fraction(2, 3) ** 2


# --- Suche gegen Aufzählung -----------------------------------------------------------------------------------------------------------------------

def search_cases():
    for n in (12, 16):
        rosters = [S.fam_gleich(n), S.fam_arten(n)] + [S.fam_wunsch(n, s) for s in (1, 2, 3)] + [S.fam_plaene(n, s) for s in (1, 2, 3)]
        yield n, rosters


def test_search_matches_exhaustive_enumeration_in_96_of_96_cases():
    cases = hits = 0
    for n, rosters in search_cases():
        member = np.zeros((len(list(combinations(range(n), n // 2))), n), dtype=np.int64)
        for row, team in enumerate(combinations(range(n), n // 2)):
            member[row, list(team)] = 1
        for roster in rosters:
            for rule in ("fest", "gewicht", "dr"):
                lot = ST.build_lottery(roster, rule, 1, draws=500)
                for U in ((3,), U2):
                    P = ST.promised_units(roster, U)
                    C, weight = ST.covariance_units(ST.unpopular_matrix(lot, U), lot, P, roster.D)
                    base = ST.base_units(P, roster.D)
                    best = np.nanmax(ST.ratios_many(C, weight, member, base))
                    found = ST.worst_group(C, base, ST.search_starts(n, 1))
                    row = np.array([[1 if i in found else 0 for i in range(n)]])
                    cases += 1
                    hits += abs(ST.ratios_many(C, weight, row, base)[0] - best) < 1e-12
    assert (hits, cases) == (96, 96)


# --- LP: gibt es ein Los mit gerundeter Teamzahl? -------------------------------------------------------------------------------------------------

def lp_minimum(roster, U, team):
    scipy_opt = pytest.importorskip("scipy.optimize")
    n = roster.n
    plans = sorted({a for a in permutations([j for j in range(4) for _ in range(n // 4)]) if all(roster.Y[i][a[i]] > 0 for i in range(n))})
    eq, rhs = [[1.0] * len(plans)], [1.0]
    for i in range(n):
        for j in range(4):
            eq.append([1.0 if a[i] == j else 0.0 for a in plans])
            rhs.append(roster.Y[i][j] / roster.D)
    mu = sum(roster.Y[i][j] for i in team for j in U) / roster.D
    cost = [(sum(1 for i in team if a[i] in U) - mu) ** 2 for a in plans]
    res = scipy_opt.linprog(cost, A_eq=np.array(eq), b_eq=np.array(rhs), bounds=(0, None), method="highs")
    assert res.status == 0
    frac = mu - int(mu + 1e-9)
    return res.fun, frac * (1 - frac)


def test_known_team_n8_a_rounded_lottery_exists_in_all_46_computed_cases():
    """🚧: in den nachgerechneten Fällen (n = 8, Team 1 bis 4; 23 Instanzen mal eine bzw. zwei Schichtarten) gibt es ein exaktes Los, bei dem die Teamzahl in
    jeder Ziehung auf- oder abgerundet ist. Erreicht E[(Z − μ)²] die Rundungsgrenze, liegt Z in jedem Plan auf einem der Nachbarwerte."""
    rosters = [S.fam_gleich(8), S.fam_arten(8), S.fam_arten(8, "wechsel")] + [S.fam_wunsch(8, s) for s in range(1, 11)] + [
        S.fam_plaene(8, s) for s in range(1, 11)]
    count = 0
    for roster in rosters:
        for U in ((3,), U2):
            value, bound = lp_minimum(roster, U, (0, 1, 2, 3))
            assert value <= bound + 1e-7
            count += 1
    assert count == 46


def test_known_team_one_shift_rounded_lottery_for_many_teams():
    """Bei EINER unbeliebten Schichtart gibt es das Los für jedes Team (ganzzahliger Fluss); Stichprobe über weitere Teams, alle vier Schichtarten."""
    teams = list(combinations(range(8), 4))[::14] + [(0, 1, 2), (1, 3, 5, 6, 7)]
    for roster in (S.fam_arten(8), S.fam_wunsch(8, 2), S.fam_plaene(8, 1)):
        for j in range(4):
            for team in teams:
                value, bound = lp_minimum(roster, (j,), team)
                assert value <= bound + 1e-7, (j, team)


def test_eight_cycle_lp_cannot_reach_the_rounding_bound():
    value, bound = lp_minimum(S.eight_cycle(), U2, (1, 3))
    assert value == pytest.approx(1.0, abs=1e-7) and bound == 0


# --- Reiter ---------------------------------------------------------------------------------------------------------------------------------------

def brute_shares(rule, x, order=None):
    """q_i über alle 2^m Anfragemengen (andere Aufzählung als im Kern)."""
    m = len(x)
    num = [Fraction(0)] * m
    for asks in product((0, 1), repeat=m):
        weight = 1
        for i in range(m):
            weight *= x[i] if asks[i] else 1 - x[i]
        present = [i for i in range(m) if asks[i]]
        if not present:
            continue
        if rule == "vorrang":
            probs = {i: Fraction(int(i == next(j for j in order if asks[j]))) for i in present}
        elif rule == "fv":
            total = sum(x)
            probs = {}
            for k in present:
                if len(present) == 1:
                    probs[k] = Fraction(1)
                else:
                    here = sum((x[i] for i in present if i != k), Fraction(0))
                    away = sum((x[i] for i in range(m) if not asks[i]), Fraction(0))
                    probs[k] = (here / (len(present) - 1) + away / len(present)) / total
        else:
            w = {i: Fraction(1) if rule == "gleich" else (1 - x[i] if rule == "los_1mx" else 1 / x[i]) for i in present}
            probs = {i: w[i] / sum(w.values()) for i in present}
        for i in present:
            num[i] += weight * probs[i]
    return [num[i] / x[i] for i in range(m)]


def random_requests(rng):
    m = 3 + rng.below(6)
    cuts = [1 + rng.below(100) for _ in range(m)]
    total = sum(cuts) + rng.below(100)
    return tuple(Fraction(c, total) for c in cuts)


def test_service_shares_and_upper_bound_against_brute_force():
    rng = flo_rng.SplitMix64(21)
    for _ in range(40):
        x = random_requests(rng)
        cstar = CR.best_common_share(x)
        for rule in CR.RULES:
            order = list(range(len(x)))
            rng.shuffle(order)
            got = CR.service_shares(rule, x, order if rule == "vorrang" else None)
            assert got == brute_shares(rule, x, order)
            assert min(got) <= cstar                              # keine Regel gibt allen mehr als c*
            someone = 1
            for v in x:
                someone *= 1 - v
            assert sum(v * q for v, q in zip(x, got)) == 1 - someone   # vergeben wird genau, wenn jemand anfragt
        assert CR.service_shares("fv", x) == [cstar] * len(x)


def test_equal_lottery_is_first_come_in_a_random_order():
    """Reiter: „Das Gleichlos ist zugleich wer zuerst kommt bei zufälliger Reihenfolge“: Mittel der Anteile über alle Vorrangfolgen, in Brüchen."""
    rng = flo_rng.SplitMix64(23)
    for _ in range(6):
        x = random_requests(rng)[:5]
        x = x if len(x) >= 3 else (Fraction(1, 6),) * 4
        orders = list(permutations(range(len(x))))
        totals = [Fraction(0)] * len(x)
        for order in orders:
            totals = [a + b for a, b in zip(totals, brute_shares("vorrang", x, order))]
        assert [t / len(orders) for t in totals] == brute_shares("gleich", x)


def test_priority_spread_matches_all_orders():
    rng = flo_rng.SplitMix64(22)
    for _ in range(8):
        x = random_requests(rng)[:5]
        x = x if len(x) >= 3 else (Fraction(1, 5),) * 3
        values = sorted(min(brute_shares("vorrang", x, order)) for order in permutations(range(len(x))))
        count = len(values)
        median = (values[(count - 1) // 2] + values[count // 2]) / 2
        assert CR.priority_spread(x) == (values[0], median, values[-1])
        assert count == factorial(len(x))


def test_gemeinsames_ziehen_note_random_arrival_formula():
    """📐: Ankunft zu zufälliger Zeit t, Annahme mit e^(−t x_i): jede Anfrage hat den Anteil (1 − e^(−Σx))/Σx (numerisch integriert)."""
    for x in CR.TEMPLATES.values():
        total = sum(x)
        grid = np.linspace(0, 1, 20001)
        for i in range(len(x)):
            # keiner der anderen war vorher angenommen: Produkt über j von (1 - x_j * Integral e^(-s x_j) ds) = e^(-t x_j)
            free = np.ones_like(grid)
            for j, xj in enumerate(x):
                if j != i:
                    free *= 1 - xj * (1 - np.exp(-grid * xj)) / xj
            value = np.trapezoid(free * np.exp(-grid * x[i]), grid)
            assert value == pytest.approx((1 - exp(-total)) / total, rel=1e-6)
