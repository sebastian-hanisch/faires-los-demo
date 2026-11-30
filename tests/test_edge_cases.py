"""Randfälle: kleinste Belegschaft, Teams ohne Streuung, deterministische Chancen, Grenzen des Reiters (inklusive), Gleichstände."""

from fractions import Fraction

import numpy as np
import pytest

import flo_algorithm as A
import flo_contention as CR
import flo_evaluation as E
import flo_rng
import flo_rounding as DR
import flo_scenario as S
import flo_stats as ST

U2 = (2, 3)


def all_sure(n):
    """Jede Chance 0 oder 1: nur ein Plan erfüllt alles."""
    return S.Roster(tuple(tuple(1 if j == i % 4 else 0 for j in range(4)) for i in range(n)), 1)


def test_smallest_instance_four_people():
    roster = S.fam_gleich(4)
    for rule in ("fest", "gewicht", "vorab", "dr"):
        lot = ST.build_lottery(roster, rule, 1, draws=50, runs=10)
        assert ST.all_plans_valid(roster, lot)
        st = ST.team_stat(ST.unpopular_matrix(lot, U2), lot, ST.promised_units(roster, U2), roster.D, (0,))
        assert st.size == 1 and st.mu == 0.5


def test_deterministic_chances_give_one_plan_and_fixed_teams():
    roster = all_sure(8)
    assert A.parts_fest(roster.Y, roster.D) == [(1, (0, 1, 2, 3, 0, 1, 2, 3))]
    assert A.parts_gewicht(roster.Y, roster.D) == A.parts_fest(roster.Y, roster.D)
    assert DR.dr_draw(roster.Y, roster.D, flo_rng.SplitMix64(1)) == (0, 1, 2, 3, 0, 1, 2, 3)
    for rule in ("fest", "dr"):
        settings = E.Settings("gleich", "art", 8, "spaet_nacht", rule)
        lot = ST.build_lottery(roster, rule, 1, draws=20)
        P = ST.promised_units(roster, U2)
        st = ST.team_stat(ST.unpopular_matrix(lot, U2), lot, P, roster.D, (0, 1, 2, 3))
        assert st.fixed and np.isnan(st.ratio) and st.se == 0
        view = E.view_team(roster, U2, lot, ST.unpopular_matrix(lot, U2), (0, 1, 2, 3), False)
        assert "steht die Zahl vorab fest" in E.verdict_balance(view, 8)[1]
        assert "steht die Zahl vorab fest" in E.verdict_which_team(view, "erste", settings.regel, False, np.array([np.nan]), 8)[1]
    assert E.cloud_numbers(np.array([np.nan, np.nan]))[0] != E.cloud_numbers(np.array([np.nan, np.nan]))[0]   # nan bleibt nan
    assert "vorab fest" in E.verdict_guarantee(False, "dr", False, [], 8)[1]
    assert E.verdict_promise(False, "dr", False, 8, 4)[0] == "info" and "höchstens 6" in E.verdict_promise(False, "dr", False, 8, 4)[1]
    assert E.verdict_promise(False, "fest", False, 8, 4)[0] == "warning"
    assert E.verdict_distance(view)[1] == "Die Teamzahl steht vorab fest."


def test_two_plans_family_at_the_smallest_n_runs_through_the_analysis():
    """Zwei Pläne bei n = 12: Chancen 0, 1/2 oder 1; Teams mit lauter 0 oder 1 sind möglich."""
    for seed in range(15):
        res = E.analyse_rule(E.Settings("plaene", "art", 12, "nacht", "fest", "erste", seed), "fest")
        assert ST.all_plans_valid(res.roster, res.lot) and ST.chances_exact(res.roster, res.lot)
        for choice in ("erste", "zweite", "zufall", "schlecht"):
            v = E.team_view_for(res, choice, seed)
            E.verdict_balance(v, 12), E.verdict_which_team(v, choice, "fest", False, res.cloud, 12)


def test_team_with_one_person_has_ratio_one_for_exact_lotteries():
    roster = S.fam_wunsch(12, 1)
    lot = ST.build_lottery(roster, "fest", 1)
    P = ST.promised_units(roster, U2)
    W = ST.unpopular_matrix(lot, U2)
    for i in range(12):
        st = ST.team_stat(W, lot, P, roster.D, (i,))
        assert st.equals_independent and st.ratio == 1


def test_variance_of_a_team_equals_that_of_its_complement():
    """Die Gesamtzahl unbeliebter Schichten ist in jedem Plan fest, die Nenner von R sind verschieden."""
    roster = S.fam_wunsch(12, 4)
    lot = ST.build_lottery(roster, "vorab", 2, runs=15)
    P = ST.promised_units(roster, U2)
    W = ST.unpopular_matrix(lot, U2)
    team, rest = (0, 1, 5, 7, 9), tuple(i for i in range(12) if i not in (0, 1, 5, 7, 9))
    a, b = ST.team_stat(W, lot, P, roster.D, team), ST.team_stat(W, lot, P, roster.D, rest)
    assert a.num == b.num and a.base_units != b.base_units


def test_random_team_and_numbers_for_every_seed_edge():
    for seed in (0, 999999):
        assert len(S.team_random(12, seed)) == 6
        E.analyse_rule(E.Settings("arten", "mix", 12, "nacht", "gewicht", "erste", seed), "gewicht")


def test_reiter_limits_are_inclusive():
    CR.check_requests((0.5, 0.3, 0.2))                           # Summe genau 1
    CR.check_requests((0.1,) * 3)                                # 3 Anfragende
    CR.check_requests((0.125,) * 8)                              # 8 Anfragende
    for bad in ((0.5, 0.5), (0.1,) * 9, (0.5, 0.5, 0.0), (0.4, 0.4, 0.21)):
        with pytest.raises(ValueError):
            CR.check_requests(bad)


def test_one_person_almost_sure():
    x = (Fraction(98, 100), Fraction(1, 100), Fraction(1, 100))
    cstar = CR.best_common_share(x)
    assert CR.service_shares("fv", x) == [cstar] * 3
    assert min(CR.service_shares("gleich", x)) < cstar < 1


def test_ties_in_the_weight_rule_are_broken_by_the_documented_order():
    """Alle Gewichte gleich: dann liefert Größtes Gewicht denselben Plan wie die feste Regel; eine umgekehrte Gleichstandsfolge einen anderen."""
    roster = S.fam_gleich(8)
    assert A.maxweight_assignment(roster.Y) == A.lex_assignment(roster.Y)
    assert A.maxweight_assignment(roster.Y, list(range(7, -1, -1))) != A.lex_assignment(roster.Y)
