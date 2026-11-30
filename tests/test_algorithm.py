"""Einheiten des Kerns an Mini-Instanzen von Hand (DEMO-PLAYBOOK §1b): Hall-Prüfung, Planwahl, Zerlegung, Runden, Kennzahlen, Suche, Reiter."""

from fractions import Fraction
from itertools import combinations, permutations

import numpy as np
import pytest

import flo_algorithm as A
import flo_contention as CR
import flo_rng
import flo_rounding as DR
import flo_scenario as S
import flo_stats as ST

U2 = (2, 3)


# --- Zufallsgenerator (Kopie der Vorlage) -------------------------------------------------------------------------------------------------------

def test_splitmix64_published_values():
    """Bekannte erste Ausgaben von SplitMix64 mit Startwert 0 (Referenzimplementierung von Sebastiano Vigna)."""
    rng = flo_rng.SplitMix64(0)
    assert [rng.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_rng_is_the_unchanged_template():
    """Kopier-Test: flo_rng.py ist die Vorlage aus dem Website-Repo, falls es daneben liegt."""
    from pathlib import Path

    template = Path(__file__).resolve().parents[2] / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not template.is_file():
        pytest.skip("Website-Repo nicht neben der Demo (z. B. in der CI)")
    ours = Path(__file__).resolve().parents[1] / "flo_rng.py"
    assert ours.read_text(encoding="utf-8").splitlines() == template.read_text(encoding="utf-8").splitlines()


# --- Familien -----------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["gleich", "arten", "wunsch", "plaene"])
@pytest.mark.parametrize("n", [12, 24, 48])
def test_every_family_has_valid_rows_and_columns(family, n):
    for seed in (1, 7, 123456):
        for numbering in ("art", "wechsel", "mix"):
            roster = S.make_roster(family, n, numbering, seed)
            A.check_input(roster.Y, roster.D)
            if family == "wunsch":
                assert all(3 <= v <= 85 for row in roster.Y for v in row)


def test_numberings_put_the_two_types_where_promised():
    assert S.types_for(8, "art", 1) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert S.types_for(8, "wechsel", 1) == [0, 1, 0, 1, 0, 1, 0, 1]
    mixed = S.types_for(48, "mix", 1)
    assert sorted(mixed) == [0] * 24 + [1] * 24 and mixed != S.types_for(48, "art", 1)
    assert S.types_for(48, "mix", 2) != mixed


def test_same_seed_same_instance_other_seed_other_instance():
    assert S.fam_wunsch(24, 5) == S.fam_wunsch(24, 5)
    assert S.fam_wunsch(24, 5) != S.fam_wunsch(24, 6)
    assert S.fam_plaene(24, 5) != S.fam_plaene(24, 6)


def test_teams_have_half_the_people():
    assert S.team_first(8) == (0, 1, 2, 3)
    assert S.team_every_second(8) == (0, 2, 4, 6)
    assert len(S.team_random(48, 3)) == 24 and len(set(S.team_random(48, 3))) == 24
    assert S.team_random(48, 3) != S.team_random(48, 4)


def test_streams_are_independent_per_purpose():
    a = S.stream(S.TAG_TEAM, 1, 48).next_u64()
    assert a != S.stream(S.TAG_DR, 1, 48).next_u64() and a != S.stream(S.TAG_TEAM, 2, 48).next_u64() and a != S.stream(S.TAG_TEAM, 1, 24).next_u64()


# --- Hall-Bedingung und Planwahl ----------------------------------------------------------------------------------------------------------------

def _all_plans(masks, capacity):
    """Alle Pläne auf einem Träger mit diesen Platzzahlen (Aufzählung, unabhängig vom Kern)."""
    n = len(masks)
    out = []

    def go(i, left, acc):
        if i == n:
            out.append(tuple(acc))
            return
        for j in range(4):
            if masks[i] >> j & 1 and left[j]:
                left[j] -= 1
                go(i + 1, left, acc + [j])
                left[j] += 1

    go(0, list(capacity), [])
    return out


def test_hall_condition_matches_enumeration_on_random_supports():
    rng = flo_rng.SplitMix64(5)
    seen = {True: 0, False: 0}
    for _ in range(300):
        masks = [1 + rng.below(15) for _ in range(8)]
        expected = bool(_all_plans(masks, [2, 2, 2, 2]))
        assert A.feasible(masks, [2, 2, 2, 2]) == expected
        seen[expected] += 1
    assert min(seen.values()) > 20                              # beide Fälle kommen vor


def test_lex_assignment_hand_case_two_four_cycles(two_cycles):
    # Person 1 nimmt Früh, damit muss Person 2 Spät nehmen; Person 3 nimmt Tag, Person 4 Nacht
    assert A.lex_assignment(two_cycles.Y) == (0, 2, 1, 3)
    # Bearbeitung ab Person 2: sie nimmt Früh, Person 1 muss Spät nehmen
    assert A.lex_assignment(two_cycles.Y, order=[1, 0, 2, 3]) == (2, 0, 1, 3)
    # Schichtfolge Spät zuerst
    assert A.lex_assignment(two_cycles.Y, shift_order=[2, 3, 0, 1]) == (2, 0, 3, 1)


def test_lex_assignment_raises_without_a_plan():
    with pytest.raises(ValueError):
        A.lex_assignment([[1, 0, 0, 0]] * 4)


def test_maxweight_hand_case_prefers_the_heavy_plan_over_the_lexicographic_one(two_cycles):
    # Gewichte: im ersten Kreis ist (Spät, Früh) schwerer als (Früh, Spät)
    rest = [[1, 0, 3, 0], [3, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, 1]]
    assert A.maxweight_assignment(rest)[:2] == (2, 0)
    assert A.lex_assignment(rest)[:2] == (0, 2)


def test_decompose_rebuilds_the_chances_exactly(eight_cycle):
    parts = A.parts_fest(eight_cycle.Y, eight_cycle.D)
    assert sum(w for w, _ in parts) == eight_cycle.D
    assert A.chances_of_parts(parts, 4) == [list(r) for r in eight_cycle.Y]
    assert all(A.check_plan(eight_cycle.Y, a) for _, a in parts)


def test_check_plan_rejects_wrong_plans(two_cycles):
    assert A.check_plan(two_cycles.Y, (0, 2, 1, 3))
    assert not A.check_plan(two_cycles.Y, (0, 0, 1, 3))       # Früh doppelt
    assert not A.check_plan(two_cycles.Y, (1, 2, 0, 3))       # Zuweisung mit Chance 0
    assert not A.check_plan(two_cycles.Y, (0, 2, 1))          # zu kurz


def test_check_input_rejects_bad_tables():
    with pytest.raises(ValueError):
        A.check_input(((1, 0, 0, 0),) * 4, 1)                 # Spalten falsch
    with pytest.raises(ValueError):
        A.check_input(((1, 0, 0, 0),) * 3, 1)                 # n nicht durch 4 teilbar
    with pytest.raises(ValueError):
        A.check_input(((2, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), 1)


def test_vorab_equals_relabelling_by_hand():
    """Das Los vorab ist die feste Regel auf umbenannten Personen und Schichtarten: Umbenennen, zerlegen, zurückbenennen gibt dieselben Pläne."""
    roster = S.fam_wunsch(12, 2)
    for number in range(20):
        order, shifts = A.draw_relabeling(12, flo_rng.SplitMix64(number))
        renamed = [[roster.Y[p][shifts[j]] for j in range(4)] for p in order]
        back = []
        for w, a in A.parts_fest(renamed, roster.D):
            plan = [None] * 12
            for pos, p in enumerate(order):
                plan[p] = shifts[a[pos]]
            back.append((w, tuple(plan)))
        assert A.parts_fest(roster.Y, roster.D, order, shifts) == back


def test_pick_part_uses_the_weights():
    parts = [(1, (0, 1, 2, 3)), (3, (1, 0, 2, 3))]
    rng = flo_rng.SplitMix64(1)
    picks = [A.pick_part(parts, 4, rng)[0] for _ in range(4000)]
    assert abs(picks.count(0) / 4000 - 0.25) < 0.03


# --- Abhängiges Runden --------------------------------------------------------------------------------------------------------------------------

def test_hand_step_b_on_a_four_cycle():
    """Handschritt B: A = 0,7 (zweimal), B = 0,3: auf = 0,3, ab = 0,7, erwartete Änderung 0."""
    x = [[7, 3, 0, 0], [3, 7, 0, 0]]
    cycle = [0, 2, 1, 3]                                        # Person 0 - Früh - Person 1 - Tag (n = 2)
    first, second, up, down = DR.step_sizes(x, 10, cycle)
    assert first == [(0, 0), (1, 1)] and second == [(1, 0), (0, 1)]
    assert (up, down) == (3, 7)
    assert Fraction(down, up + down) * up - Fraction(up, up + down) * down == 0
    DR.apply_step(x, first, second, up)
    assert x == [[10, 0, 0, 0], [0, 10, 0, 0]]


def test_cycles_found_are_cycles_of_the_open_graph():
    roster = S.fam_wunsch(12, 3)
    adj = DR.open_graph(roster.Y, roster.D)
    rng = flo_rng.SplitMix64(3)
    for _ in range(200):
        cycle = DR.find_cycle(adj, sorted(adj), rng)
        assert len(cycle) % 2 == 0 and len(cycle) >= 4 and len(set(cycle)) == len(cycle)
        assert all(cycle[(k + 1) % len(cycle)] in adj[cycle[k]] for k in range(len(cycle)))


def test_open_graph_has_no_leaf():
    """Ganzzahlige Zeilen- und Spaltensummen: kein Knoten hat genau eine offene Kante."""
    for seed in range(20):
        roster = S.fam_wunsch(12, seed)
        assert all(len(v) >= 2 for v in DR.open_graph(roster.Y, roster.D).values())


@pytest.mark.parametrize("family", ["gleich", "arten", "wunsch", "plaene"])
def test_every_dr_draw_holds_the_places(family):
    roster = S.make_roster(family, 12, "art", 4)
    rng = flo_rng.SplitMix64(9)
    for _ in range(200):
        assert A.check_plan(roster.Y, DR.dr_draw(roster.Y, roster.D, rng))


def test_dr_is_deterministic_for_a_seed():
    roster = S.fam_wunsch(24, 1)
    a = [DR.dr_draw(roster.Y, roster.D, flo_rng.SplitMix64(11)) for _ in range(3)]
    assert a[0] == a[1] == a[2]


# --- Lose und Kennzahlen ------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["fest", "gewicht", "vorab", "dr"])
def test_lotteries_hold_places_and_covariance_rows_sum_to_zero(rule):
    roster = S.fam_wunsch(12, 5)
    lot = ST.build_lottery(roster, rule, 1, draws=200, runs=20)
    assert ST.all_plans_valid(roster, lot)
    for U in ((3,), U2):
        P = ST.promised_units(roster, U)
        C, weight = ST.covariance_units(ST.unpopular_matrix(lot, U), lot, P, roster.D)
        assert weight == lot.total_weight
        if rule != "dr":
            # volle Plätze in jedem Plan und exakte Chancen: jede Zeilensumme der Kovarianz ist 0
            assert np.all(C.sum(axis=1) == 0)
        else:
            assert np.all((roster.D * ST.unpopular_matrix(lot, U) - P).sum(axis=1) == 0)   # Gesamtzahl in jedem Plan fest
    if rule != "dr":
        assert ST.chances_exact(roster, lot)


def test_chances_exact_notices_a_wrong_decomposition():
    roster = S.fam_gleich(8)
    parts = A.parts_fest(roster.Y, roster.D)
    broken = [(parts[0][0] + 1, parts[0][1]), (parts[1][0] - 1, parts[1][1]), *parts[2:]]
    assert not ST.chances_exact(roster, ST.lottery_from_parts("fest", broken, roster.D))
    assert ST.chances_exact(roster, ST.lottery_from_parts("fest", parts, roster.D))


def test_all_plans_valid_notices_a_broken_row():
    roster = S.fam_gleich(8)
    lot = ST.build_lottery(roster, "fest", 1)
    rows = lot.rows.copy()
    rows[0, 0] = (rows[0, 0] + 1) % 4
    assert not ST.all_plans_valid(roster, ST.Lottery("fest", rows, lot.weights, lot.group, lot.group_weight, 1))


def test_team_stat_by_hand_handshake(handshake):
    """Handbeispiel A: die feste Regel baut „1, 2 Tag; 3, 4 Nacht“ und umgekehrt. Team {1,2}: R = 2, Team {1,3}: R = 0."""
    parts = A.parts_fest(handshake.Y, handshake.D)
    assert {a[:4] for _, a in parts} == {(1, 1, 3, 3), (3, 3, 1, 1)}
    lot = ST.lottery_from_parts("fest", parts, handshake.D)
    P = ST.promised_units(handshake, (3,))
    W = ST.unpopular_matrix(lot, (3,))
    one = ST.team_stat(W, lot, P, handshake.D, (0, 1))
    two = ST.team_stat(W, lot, P, handshake.D, (0, 2))
    assert one.ratio == 2 and one.dist == (0.5, 0.0, 0.5) and one.support == (0, 2) and not one.zero_variance
    assert two.ratio == 0 and two.zero_variance and two.dist == (0.0, 1.0, 0.0)
    assert one.mu == 1 and one.share_far == 0


def test_team_stat_fixed_and_equal_to_independent(handshake):
    lot = ST.build_lottery(handshake, "fest", 1)
    P = ST.promised_units(handshake, (3,))
    W = ST.unpopular_matrix(lot, (3,))
    sure = ST.team_stat(W, lot, P, handshake.D, (4, 5))          # sicher Früh: Teamzahl steht fest
    assert sure.fixed and np.isnan(sure.ratio) and not sure.equals_independent
    single = ST.team_stat(W, lot, P, handshake.D, (0,))          # ein einzelner mit p = 1/2: genau wie unabhängig
    assert single.equals_independent and single.ratio == 1


def test_share_far_counts_integer_distance():
    roster = S.fam_gleich(48)
    lot = ST.build_lottery(roster, "fest", 1)
    P = ST.promised_units(roster, U2)
    st = ST.team_stat(ST.unpopular_matrix(lot, U2), lot, P, roster.D, S.team_first(48))
    assert st.share_far == 1.0 and st.mu == 12 and st.support == (0, 24) and st.ratio == 24


def test_standard_error_is_the_spread_over_groups():
    roster = S.fam_arten(12)
    lot = ST.build_lottery(roster, "vorab", 3, runs=30)
    P = ST.promised_units(roster, U2)
    W = ST.unpopular_matrix(lot, U2)
    team = S.team_first(12)
    st = ST.team_stat(W, lot, P, roster.D, team)
    base = sum(int(p * (roster.D - p)) for p in P[list(team)])
    values = []
    for g in range(30):
        rows = lot.group == g
        dev = roster.D * W[rows][:, list(team)].sum(axis=1) - int(P[list(team)].sum())
        values.append(float((lot.weights[rows] * dev * dev).sum()) / (lot.group_weight * base))
    assert st.ratio == pytest.approx(np.mean(values), rel=1e-12)
    assert st.se == pytest.approx(np.std(values, ddof=1) / np.sqrt(30), rel=1e-12)


def test_ratios_many_matches_team_stat():
    roster = S.fam_wunsch(12, 3)
    lot = ST.build_lottery(roster, "fest", 1)
    P = ST.promised_units(roster, U2)
    W = ST.unpopular_matrix(lot, U2)
    C, weight = ST.covariance_units(W, lot, P, roster.D)
    member = ST.random_team_members(12, 50, 3)
    assert np.all(member.sum(axis=1) == 6)
    values = ST.ratios_many(C, weight, member, ST.base_units(P, roster.D))
    for row, value in zip(member, values):
        team = tuple(np.flatnonzero(row))
        assert value == pytest.approx(ST.team_stat(W, lot, P, roster.D, team).ratio, rel=1e-12)


def test_independent_distribution_is_poisson_binomial():
    dist = ST.independent_distribution([0.5, 0.5, 0.25])
    assert dist == pytest.approx([0.1875, 0.4375, 0.3125, 0.0625])


def test_all_quotas_independent_hand_case(handshake):
    """Handbeispiel A: unabhängiges Würfeln trifft die Plätze in 6 von 16 Fällen."""
    assert ST.all_quotas_independent(handshake) == pytest.approx(6 / 16)


def test_best_swap_only_returns_strict_improvements():
    roster = S.fam_gleich(8)
    lot = ST.build_lottery(roster, "fest", 1)
    P = ST.promised_units(roster, U2)
    C, _ = ST.covariance_units(ST.unpopular_matrix(lot, U2), lot, P, roster.D)
    base = ST.base_units(P, roster.D)
    best = ST.worst_group(C, base, ST.search_starts(8, 1))
    inside = np.zeros(8, dtype=bool)
    inside[list(best)] = True
    assert ST.best_swap(C, base, inside) is None


def test_search_starts_contain_the_two_number_teams():
    starts = ST.search_starts(48, 1)
    assert len(starts) == 16 and starts[0] == S.team_first(48) and starts[1] == S.team_every_second(48)
    assert all(len(s) == 24 for s in starts)


def test_worst_group_is_none_when_every_team_is_fixed():
    roster = S.Roster(tuple(tuple(1 if j == i % 4 else 0 for j in range(4)) for i in range(8)), 1)
    lot = ST.build_lottery(roster, "fest", 1)
    P = ST.promised_units(roster, U2)
    C, _ = ST.covariance_units(ST.unpopular_matrix(lot, U2), lot, P, roster.D)
    assert ST.worst_group(C, ST.base_units(P, roster.D), ST.search_starts(8, 1)) is None


# --- Reiter ---------------------------------------------------------------------------------------------------------------------------------------

THREE = (Fraction(9, 10), Fraction(1, 20), Fraction(1, 20))


def test_fv_probabilities_sum_to_one_for_every_request_set():
    x = tuple(Fraction(v).limit_denominator(100) for v in CR.TEMPLATES["acht_schief"])
    for r in range(1, 5):
        for A_set in combinations(range(8), r):
            assert sum(CR.fv_probability(x, frozenset(A_set), k) for k in A_set) == 1
    assert CR.fv_probability(x, frozenset({3}), 3) == 1


def test_handshake_h_exact_values():
    """Handbeispiel H: x = (0,90; 0,05; 0,05)."""
    cstar = CR.best_common_share(THREE)
    assert cstar == Fraction(3639, 4000)
    assert CR.service_shares("fv", THREE) == [cstar] * 3
    assert min(CR.service_shares("gleich", THREE)) == Fraction(27, 50)
    assert min(CR.service_shares("vorrang", THREE, (0, 1, 2))) == Fraction(19, 200)
    assert min(CR.service_shares("vorrang", THREE, (1, 2, 0))) == Fraction(361, 400)
    assert min(CR.service_shares("los_1mx", THREE)) == Fraction(49977, 56000)
    assert min(CR.service_shares("los_1x", THREE)) == Fraction(1679, 1850)


def test_lottery_weight_rejects_unknown_rule():
    with pytest.raises(ValueError):
        CR.lottery_weight("fv", 0.1)


def test_priority_spread_uses_only_who_is_last():
    x = THREE
    all_orders = sorted(min(CR.service_shares("vorrang", x, order)) for order in permutations(range(3)))
    assert CR.priority_spread(x) == (all_orders[0], (all_orders[2] + all_orders[3]) / 2, all_orders[-1])


def test_parse_requests_and_limits():
    assert CR.parse_requests("0,5; 0,3; 0,2") == (0.5, 0.3, 0.2)          # Summe genau 1 ist erlaubt
    assert CR.parse_requests(" 0.1 ;0.2;0.3 ;") == (0.1, 0.2, 0.3)
    for bad in ("0,5; 0,6; 0,1", "0,5; 0,5", "a; b; c", "0; 0,5; 0,5", "-0,1; 0,5; 0,5", ";".join(["0,1"] * 9)):
        with pytest.raises(ValueError):
            CR.parse_requests(bad)


def test_every_template_is_valid():
    for x in CR.TEMPLATES.values():
        CR.check_requests(x)
        assert sum(x) == pytest.approx(1.0)
