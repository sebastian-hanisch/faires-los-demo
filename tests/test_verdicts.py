"""Verdikte: erst an von Hand gesetzten Zahlen (jede Schwelle, jeder Zweig, jede Zahl im Text), dann über ein Reglerraster: Jede Aussage eines Verdikts
muss zu den berechneten Größen passen (Vorrang eindeutig, keine Lücke, keine Überschneidung)."""

import re
from itertools import product

import numpy as np
import pytest

import flo_constants as C
import flo_contention as CR
import flo_curve as K
import flo_evaluation as E
import flo_rng
import flo_scenario as S
import flo_stats as ST


def view(ratio=0.5, se=0.0, kind="exakt", k=24, num=None, weight=100, base=100, mu_units=1200, D=100, dist=None, support=(0, 1), far=0.1):
    """TeamView mit frei gesetzten Zahlen; num passt (wenn nicht gesetzt) zu ratio."""
    num = round(ratio * weight * base) if num is None else num
    dist = dist if dist is not None else tuple([1.0] + [0.0] * k)
    stat = ST.TeamStat(k, mu_units, D, base, num, weight, ratio if base else float("nan"), se, kind == "exakt", dist, far, support)
    return E.TeamView(tuple(range(k)), stat, stat.ratio if base else float("nan"), se, kind)


# --- Experiment 1 -------------------------------------------------------------------------------------------------------------------------------

def test_balance_fixed_team():
    kind, text = E.verdict_balance(view(base=0), 48)
    assert kind == "info" and "steht die Zahl vorab fest" in text


def test_balance_zero_variance_only_for_exact_decompositions():
    kind, text = E.verdict_balance(view(ratio=0, num=0, mu_units=1200), 48)
    assert kind == "success" and "genau 12,00 unbeliebte Schichten (exakt)" in text
    kind, text = E.verdict_balance(view(ratio=0, num=0, kind="stichprobe"), 48)
    assert "In allen Ziehungen genau der Erwartungswert (aus Stichproben, nicht bewiesen)" in text


def test_balance_all_or_nothing_names_the_probability_and_no_factor():
    dist = tuple([0.3] + [0.0] * 23 + [0.7])
    kind, text = E.verdict_balance(view(ratio=24, dist=dist, support=(0, 24)), 48)
    assert kind == "warning" and "Mit 70,0 % hat das ganze Team eine unbeliebte Schicht" in text
    assert "24" not in text                                      # der Faktor steht nie ohne seine Zusätze im Verdikt


@pytest.mark.parametrize("ratio, se, expected", [(1.21, 0.10, "fache Varianz"), (1.19, 0.10, "nicht trennbar"),
                                                  (0.79, 0.10, "Ruhiger"), (0.81, 0.10, "nicht trennbar")])
def test_balance_two_standard_errors(ratio, se, expected):
    assert expected in E.verdict_balance(view(ratio=ratio, se=se, kind="stichprobe", num=int(ratio * 10000)), 48)[1]


def test_balance_exact_one_is_exactly_independent():
    kind, text = E.verdict_balance(view(ratio=1.0, num=10000, weight=100, base=100), 48)
    assert kind == "info" and "Genau wie beim unabhängigen Würfeln: R = 1" in text
    above = E.verdict_balance(view(ratio=1.0001, num=10001), 48)[1]
    assert "1,00-fache Varianz" in above
    below = E.verdict_balance(view(ratio=0.9999, num=9999), 48)[1]
    assert "Ruhiger" in below


# --- Experiment 2 -------------------------------------------------------------------------------------------------------------------------------

CLOUD = np.array([0.2, 0.4, 0.5, 0.6, 3.0])


def test_which_team_priority_searched_before_equal_treatment():
    v = view(ratio=0.51, kind="gleichbehandlung")
    assert E.verdict_which_team(v, "schlecht", "dr", True, CLOUD, 48)[1].startswith("Gesucht, nicht gezogen")
    assert "Gleichbehandlung" in E.verdict_which_team(v, "erste", "dr", True, CLOUD, 48)[1]


def test_which_team_none_of_the_random_teams_only_for_number_teams_of_exact_rules():
    v = view(ratio=24.0)
    for choice in ("erste", "zweite"):
        assert E.verdict_which_team(v, choice, "fest", False, CLOUD, 48)[1].startswith("Keines der 5 Zufallsteams")
    assert "Keines der" not in E.verdict_which_team(v, "zufall", "fest", False, CLOUD, 48)[1]
    assert "Keines der" not in E.verdict_which_team(v, "erste", "vorab", False, CLOUD, 48)[1]
    assert "Keines der" not in E.verdict_which_team(view(ratio=3.0), "erste", "fest", False, CLOUD, 48)[1]     # gleich dem größten ist nicht größer


def test_which_team_names_a_cause_only_from_the_renumbering_check():
    v = view(ratio=24.0)
    kind, text = E.verdict_which_team(v, "erste", "gewicht", False, CLOUD, 48)             # ohne Nachrechnung: keine Ursache
    assert kind == "warning" and text == "Keines der 5 Zufallsteams streut so stark."
    text = E.verdict_which_team(v, "erste", "gewicht", False, CLOUD, 48, (24.0,) * 20, True)[1]
    assert "Das Team ist genau eine Personenart." in text and "behalten in 20 ausgelosten anderen Nummerierungen R = 24,00." in text
    assert "ändert sich" not in text and "nach Nummern ab" not in text
    text = E.verdict_which_team(v, "erste", "fest", False, CLOUD, 48, (0.0, 0.5, 2.0), False)[1]
    assert "Der Wert ändert sich mit der Nummerierung" in text and "auf R = 0,00 bis 2,00 (Median 0,50)" in text and "Personenart" not in text


def test_which_team_searched_team_of_a_sample_can_lie_below_others():
    sampled = E.verdict_which_team(view(ratio=0.57, se=0.02, kind="stichprobe"), "schlecht", "dr", False, CLOUD, 48)[1]
    assert "kann darum unter dem anderer angezeigter Teams liegen" in sampled
    assert "unter dem anderer" not in E.verdict_which_team(view(ratio=8.0), "schlecht", "fest", False, CLOUD, 48)[1]


def test_which_team_above_below_and_inside_the_mean():
    mean = 24 / 47
    kind, text = E.verdict_which_team(view(ratio=2.0, se=0.1, kind="stichprobe"), "erste", "vorab", False, CLOUD, 48)
    assert kind == "warning" and "Breiter als das Teammittel 0,51: R = 2,00; 1 der 5 Zufallsteams liegen noch höher" in text
    kind, text = E.verdict_which_team(view(ratio=0.1), "zweite", "fest", False, CLOUD, 48)
    assert kind == "success" and "ruhiger als im Mittel" in text
    kind, text = E.verdict_which_team(view(ratio=mean + 0.01, se=0.01, kind="stichprobe"), "erste", "dr", False, CLOUD, 48)
    assert "nicht trennbar" in text


def test_which_team_exactly_the_mean():
    v = view(ratio=24 / 47, num=24 * 47, weight=47, base=47)
    v = E.TeamView(v.team, ST.TeamStat(24, 1200, 100, 47, 24, 1, 24 / 47, 0.0, True, v.stat.dist, 0.0, (0, 1)), 24 / 47, 0.0, "exakt")
    assert "Genau im Teammittel" in E.verdict_which_team(v, "zufall", "fest", False, CLOUD, 48)[1]


def test_extra_lines_only_for_exact_rules():
    dr = view(ratio=0.51, se=0.0, kind="gleichbehandlung")
    quiet = np.array([0.1, 0.1, 0.1, 0.2, 5.0])
    cloud_dr = np.full(5, 0.51)
    lines = E.extra_lines("fest", view(ratio=0.0), dr, quiet, cloud_dr)
    assert len(lines) == 2 and lines[0].startswith("Für dieses Team ist diese Regel ruhiger als abhängiges Runden: R = 0,00 gegen 0,51")
    assert "mittlere Zufallsteam (Median)" in lines[1] and "95-%-Wert" in lines[1]
    assert E.extra_lines("vorab", view(ratio=0.0), dr, quiet, cloud_dr) == []
    assert E.extra_lines("dr", view(ratio=0.0), dr, quiet, cloud_dr) == []


def test_extra_lines_thresholds():
    dr = view(ratio=0.60, se=0.02, kind="stichprobe")
    assert E.extra_lines("fest", view(ratio=0.561), dr, np.full(5, 0.47), np.full(5, 0.51)) == []          # 0,039 < 2 s und Median nur 0,04 darunter
    lines = E.extra_lines("fest", view(ratio=0.559), dr, np.full(5, 0.455), np.full(5, 0.51))
    assert len(lines) == 2 and "± 0,02" in lines[0] and "Breiter" not in lines[1]
    assert E.extra_lines("fest", view(base=0), dr, CLOUD, CLOUD) == []


def test_fixed_sentence_mentions_both_conditions_only_for_exact_rules():
    text = E.fixed_sentence_teams("fest", 48)
    assert "0,511" in text and "Spät und Nacht" in text and "Früh und Nacht immer genau 12" in text
    assert "Spät und Nacht" not in E.fixed_sentence_teams("dr", 48)
    one = E.fixed_sentence_teams("fest", 48, two_shifts=False)          # nur eine unbeliebte Schichtart gewählt: kein Satz über zwei
    assert "0,511" in one and "zwei Schichtarten" not in one and "Früh und Nacht" not in one


# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------------

def cands(*values):
    return [E.Candidate(name, r, s) for name, (r, s) in zip(("schlechteste gefundene", "Nummern 1 bis n/2", "jede zweite Nummer"), values)]


def test_guarantee_proven_case_and_error_alarm():
    kind, text = E.verdict_guarantee(True, "dr", False, cands((0.9, 0.03), (0.5, 0.02)), 48)
    assert kind == "success" and text.startswith("Bewiesen") and "0,90 ± 0,03" in text
    kind, text = E.verdict_guarantee(True, "dr", False, cands((0.9, 0.03), (1.2, 0.04)), 48)
    assert kind == "error" and "1,20 ± 0,04" in text                                    # 1,20 - 4 * 0,04 > 1
    assert E.verdict_guarantee(True, "dr", False, cands((1.15, 0.04)), 48)[0] == "success"    # 0,99: noch kein Alarm
    assert E.verdict_guarantee(True, "dr", True, cands((0.51, 0.0)), 48)[1].startswith("Bewiesen")   # Vorrang vor Gleichbehandlung


def test_guarantee_equal_treatment_then_found_then_nothing():
    assert "Gleichbehandlung" in E.verdict_guarantee(False, "vorab", True, cands((0.51, 0.0)), 48)[1]
    kind, text = E.verdict_guarantee(True, "fest", False, cands((8.0, 0.0)), 48)
    assert kind == "warning" and text.startswith("Diese Regel hält die Grenze nicht: R = 8,00")
    kind, text = E.verdict_guarantee(True, "vorab", False, cands((1.2, 0.2), (0.9, 0.1)), 48)
    assert kind == "info" and "keines klar über 1" in text and "bewiesen ist für diese Regel nichts" in text
    kind, text = E.verdict_guarantee(False, "dr", False, cands((0.6, 0.02), (1.3, 0.1)), 48)
    assert kind == "warning" and "nur die gröbere Grenze R ≤ 6" in text and "1,30 ± 0,10" in text
    kind, text = E.verdict_guarantee(False, "dr", False, cands((1.1, 0.05)), 48)       # 1,1 - 0,1 = 1,0: nicht klar über 1
    assert kind == "info" and "nur die gröbere Grenze R ≤ 6" in text and "keines klar über 1" in text
    assert "vorab fest" in E.verdict_guarantee(False, "dr", False, [], 48)[1]
    kind, text = E.verdict_guarantee(False, "dr", False, cands((6.5, 0.1)), 48)        # 6,5 - 0,4 > 6: Fehleralarm
    assert kind == "error" and "über 6" in text
    assert E.verdict_guarantee(False, "dr", False, cands((6.3, 0.1)), 48)[0] == "warning"


@pytest.mark.parametrize("rule", ["fest", "gewicht", "vorab"])
def test_guarantee_of_another_rule_says_nothing_about_dependent_rounding(rule):
    """Die Kandidaten gehören zur gewählten Regel: Über abhängiges Runden sagt dieses Verdikt dann nichts."""
    kind, text = E.verdict_guarantee(False, rule, False, cands((24.0, 0.0)), 48)
    assert kind == "warning" and text == "Für diese Regel gibt es hier keine Zusage R ≤ 1. Gefunden: R = 24,00 (schlechteste gefundene)."
    kind, text = E.verdict_guarantee(False, rule, False, cands((0.6, 0.0)), 48)
    assert kind == "info" and "keines klar über 1" in text and "Runden" not in text


def test_example_texts_carry_the_closed_cycle_condition():
    for name in ("vierer", "achter"):
        kind, text = E.verdict_example(name, E.example_result(name))
        assert "abgeschlossen" in text and "bei jedem exakten Los gemeinsam" in text
    assert "in einem größeren Träger gilt das nicht" in E.verdict_example("achter", E.example_result("achter"))[1]


# --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------------

def test_vorab_verdicts():
    kind, text = E.verdict_vorab("gleich", "erste", 48, 0.51, 0.0)
    assert kind == "success" and "0,511" in text and "genügt das Los vorab" in text
    kind, text = E.verdict_vorab("arten", "erste", 48, 3.65, 0.015)
    assert kind == "warning" and "nicht jedes Team: R = 3,65 ± 0,01" in text and "wächst der Wert mit n" in text
    assert "(exakt)" in E.verdict_vorab("arten", "erste", 4, 22 / 21, 0.0)[1]
    kind, text = E.verdict_vorab("arten", "zweite", 48, 0.46, 0.006)
    assert kind == "info" and "nicht klar über" in text and "wächst" not in text
    assert "nicht klar über" in E.verdict_vorab("arten", "erste", 48, 1.1, 0.06)[1]
    assert "über dem unabhängigen Würfeln" in E.verdict_vorab("arten", "zweite", 48, 1.5, 0.05)[1]
    assert "Gleichbehandlung" in E.verdict_vorab_dr("gleich", 12, 0.5, 0.0)[1]
    assert "bewiesen ist bei zwei Schichtarten nur R ≤ 6, nicht R ≤ 1" in E.verdict_vorab_dr("arten", 12, 0.59, 0.003)[1]


# --- Experiment 5 -------------------------------------------------------------------------------------------------------------------------------

def test_world_verdicts():
    x = (0.5, 0.3, 0.2)
    cstar = CR.best_common_share(x)
    assert "gemeinsames Ziehen nie schlechter" in E.verdict_world("selbst", "gleich", x, [1] * 3)[1]
    equal = (0.2,) * 4
    assert "denselben Anteil" in E.verdict_world("welt", "los_1x", equal, CR.service_shares("los_1x", equal))[1]
    assert "Mehr kann keine Regel allen geben" in E.verdict_world("welt", "fv", x, [cstar] * 3)[1]
    assert "Prozentpunkte unter" in E.verdict_world("welt", "vorrang", equal, CR.service_shares("vorrang", equal))[1]
    assert "37,0 Prozentpunkte unter" in E.verdict_world("welt", "gleich", CR.TEMPLATES["drei"], CR.service_shares("gleich", CR.TEMPLATES["drei"]))[1]
    near = [cstar - 0.0049] * 3
    kind, text = E.verdict_world("welt", "gleich", x, near)
    assert kind == "info" and "bis auf 0,5 Prozentpunkte" in text
    assert "Prozentpunkte unter" in E.verdict_world("welt", "gleich", x, [cstar - 0.0051] * 3)[1]


# --- Kernfragen -----------------------------------------------------------------------------------------------------------------------------------

def test_validity_verdicts():
    assert E.verdict_validity(E.Validity(False, True, 1, 0.0), "fest")[0] == "error"
    assert E.verdict_validity(E.Validity(True, False, 1, 0.0), "fest")[0] == "error"
    assert E.verdict_validity(E.Validity(True, True, 200, 0.0), "vorab")[1].count("200 Auslosungen") == 1
    assert E.verdict_validity(E.Validity(True, None, 2000, 5.1), "dr")[0] == "error"
    assert E.verdict_validity(E.Validity(True, None, 2000, 2.9), "dr")[1].endswith("höchstens 2,9 Standardfehler ab.")


def test_promise_verdicts():
    assert E.verdict_promise(True, "dr", False, 48, 24)[1].startswith("Ja, bewiesen")
    assert "Gleichbehandlung" in E.verdict_promise(False, "vorab", True, 48, 24)[1]
    kind, text = E.verdict_promise(False, "dr", False, 48, 24)
    assert kind == "info" and "höchstens 6" in text and "R ≤ 1 ist hier nicht zugesagt" in text and "0,511" in text
    for one_shift, rule in ((False, "fest"), (True, "vorab"), (False, "gewicht")):
        kind, text = E.verdict_promise(one_shift, rule, False, 48, 24)
        assert kind == "warning" and "keine Zusage für einzelne Teams" in text and "0,511" in text and "höchstens 6" not in text


# --- Reglerraster ---------------------------------------------------------------------------------------------------------------------------------

FAMILIES = [("gleich", "art"), ("arten", "art"), ("arten", "wechsel"), ("arten", "mix"), ("wunsch", "art"), ("plaene", "art")]


def raster_cases(seed):
    if seed == 1:
        yield from product(FAMILIES, (12, 24), ("nacht", "spaet_nacht"))
    elif seed == 48:                                          # das größte n an zwei Familien (Rechenzeit)
        yield from product([("arten", "art"), ("wunsch", "art")], (48,), ("nacht", "spaet_nacht"))
    else:                                                     # weiterer Zufalls-Seed, kleine n
        yield from product([f for f in FAMILIES if f[1] == "art"], (12,), ("nacht", "spaet_nacht"))


def check_balance(v, text):
    s = v.stat
    if "steht die Zahl vorab fest" in text:
        assert s.base_units == 0
    elif "genau" in text and "unbeliebte Schichten (exakt)" in text:
        assert v.kind == "exakt" and s.num == 0
    elif "Alles oder nichts" in text:
        assert v.kind == "exakt" and s.support == (0, s.size)
    elif "-fache Varianz" in text:
        assert v.ratio - 2 * v.se > 1
    elif "Ruhiger" in text:
        assert v.ratio + 2 * v.se < 1
    elif "Genau wie" in text:
        assert v.kind == "exakt" and s.num == s.weight * s.base_units
    else:
        assert "nicht trennbar" in text and v.kind == "stichprobe" and abs(v.ratio - 1) <= 2 * v.se


def check_which(v, choice, rule, equal_blind, cloud, n, text):
    mean = E.mean_ratio(n, v.size)
    if v.stat.fixed:
        return
    if text.startswith("Gesucht"):
        assert choice == "schlecht"
        return
    assert choice != "schlecht"
    if "Gleichbehandlung" in text:
        assert equal_blind
        return
    assert not equal_blind
    values = cloud[~np.isnan(cloud)]
    if text.startswith("Keines der"):
        assert rule in ST.EXACT_RULES and choice in ("erste", "zweite") and v.ratio > values.max()
        assert "Nummer" not in text                              # ohne Nachrechnung nennt der Satz keine Ursache
    elif "Genau im Teammittel" in text:
        assert v.kind == "exakt" and v.ratio == pytest.approx(mean, abs=1e-12)
    elif text.startswith("Breiter"):
        assert v.ratio - 2 * v.se > mean
        higher = int(re.search(r"(\d[\d ]*) der [\d ]+ Zufallsteams liegen noch höher", text).group(1).replace(" ", ""))
        assert higher == int(np.sum(values > v.ratio + 1e-9))
    elif "ruhiger als im Mittel" in text:
        assert v.ratio + 2 * v.se < mean
    else:
        assert "nicht trennbar" in text and abs(v.ratio - mean) <= 2 * v.se


def check_guarantee(one_shift, rule, equal_blind, candidates, n, kind, text):
    assert kind != "error", text                                  # die bewiesene Grenze wird auf dem ganzen Raster nicht verletzt
    clearly = [c for c in candidates if c.ratio - 2 * c.se > 1 + 1e-9]
    if not candidates:
        assert "vorab fest" in text
    elif one_shift and rule == "dr":
        assert text.startswith("Bewiesen") and max(c.ratio - 4 * c.se for c in candidates) <= 1 + 1e-9
    elif equal_blind:
        assert "Gleichbehandlung" in text and E.mean_ratio(n, n // 2) < 1
    elif "hält die Grenze nicht" in text:
        assert one_shift and clearly
    elif one_shift:
        assert "bewiesen ist für diese Regel nichts" in text and not clearly
    elif rule == "dr":
        assert "nur die gröbere Grenze R ≤ 6" in text and ("Hier gefunden" in text) == bool(clearly)
        assert max(c.ratio - 4 * c.se for c in candidates) <= 6
    else:
        assert "keine Zusage R ≤ 1" in text or "keine Zusage R ≤ 1 bewiesen" in text
        assert ("Gefunden:" in text) == bool(clearly) and "Runden" not in text


@pytest.mark.parametrize("seed, expected", [(1, 6 * 2 * 2 * 4 * 4), (77, 4 * 2 * 4 * 4), (48, 2 * 2 * 4 * 4)])
def test_all_verdicts_hold_over_the_slider_raster(seed, expected):
    checked = 0
    lots = {}
    for (family, numbering), n, unbeliebt in raster_cases(seed):
        results = {}
        for rule in C.RULES:
            key = (family, numbering, n, rule)
            if key not in lots:
                lots[key] = E.build_lot(E.Settings(family, numbering, n, seed=seed), rule)
            s = E.Settings(family, numbering, n, unbeliebt, rule, "erste", seed)
            results[rule] = E.analyse_rule(s, rule, lots[key])
        dr = results["dr"]
        for rule, res in results.items():
            kind, text = E.verdict_validity(E.validity_of(res), rule)
            assert kind == "success", text
            for choice in C.TEAMS:
                v = E.team_view_for(res, choice, seed)
                check_balance(v, E.verdict_balance(v, n)[1])
                check_which(v, choice, rule, res.equal_blind, res.cloud, n, E.verdict_which_team(v, choice, rule, res.equal_blind, res.cloud, n)[1])
                v_dr = E.view_team(res.roster, res.U, dr.lot, ST.unpopular_matrix(dr.lot, res.U), v.team, dr.equal_blind)
                for line in E.extra_lines(rule, v, v_dr, res.cloud, dr.cloud):
                    assert rule in ST.EXACT_RULES
                    if line.startswith("Für dieses Team ist diese Regel ruhiger als abhängiges"):
                        assert v.ratio < v_dr.ratio - 2 * v_dr.se
                    else:
                        med, p95, _ = E.cloud_numbers(res.cloud)
                        med_dr, p95_dr, _ = E.cloud_numbers(dr.cloud)
                        assert med < med_dr - 0.05
                        assert ("Breiter" in line) == (p95 > p95_dr)
                candidates = E.candidates_for(res, v)
                kind, text = E.verdict_guarantee(len(res.U) == 1, rule, res.equal_blind, candidates, n)
                check_guarantee(len(res.U) == 1, rule, res.equal_blind, candidates, n, kind, text)
                promise = E.verdict_promise(len(res.U) == 1, rule, res.equal_blind, n, v.size)[1]
                assert promise.startswith("Ja, bewiesen") == (len(res.U) == 1 and rule == "dr")
                if promise.startswith("Ja, hier aus Gleichbehandlung"):
                    assert res.equal_blind and v.kind in ("gleichbehandlung", "stichprobe", "exakt")
                checked += 1
    assert checked == expected


def test_equal_people_with_blind_rule_show_the_exact_value_everywhere():
    for rule in ("dr", "vorab"):
        res = E.analyse_rule(E.Settings("gleich", "art", 24, "spaet_nacht", rule), rule)
        assert res.equal_blind
        for choice in C.TEAMS:
            v = E.team_view_for(res, choice, 1)
            assert v.ratio == 12 / 23 and v.se == 0 and v.kind == "gleichbehandlung"
        assert np.all(res.cloud == 12 / 23)
    res = E.analyse_rule(E.Settings("gleich", "art", 24, "spaet_nacht", "fest"), "fest")
    assert not res.equal_blind


def test_vorab_verdicts_over_the_stored_curve():
    points = K.load_curve()["points"]
    for n, team in product(K.N_ALL, K.TEAMS):
        value, se = points[str(n)]["vorab"][team]["value"], points[str(n)]["vorab"][team]["se"]
        kind, text = E.verdict_vorab("arten", team, n, value, se)
        if "wächst der Wert mit n" in text:
            assert team == "erste" and value - 2 * se > 1
        else:
            assert value - 2 * se <= 1


def test_world_verdicts_over_random_requests():
    rng = flo_rng.SplitMix64(31)
    for number in range(300):
        m = 3 + rng.below(6)
        if number % 5 == 0:
            x = (1 / m,) * m
        else:
            raw = [1 + rng.below(1000) for _ in range(m)]
            scale = (1 - rng.below(300) / 1000) / sum(raw)
            x = tuple(v * scale for v in raw)
        cstar = CR.best_common_share(x)
        for rule in CR.RULES:
            order = list(range(m))
            rng.shuffle(order)
            shares = CR.service_shares(rule, x, order if rule == "vorrang" else None)
            assert min(shares) <= cstar + 1e-12
            kind, text = E.verdict_world("welt", rule, x, shares)
            if "denselben Anteil" in text:
                assert rule in CR.LOTTERIES and max(x) - min(x) < 1e-12 and max(shares) - min(shares) < 1e-9 and shares[0] == pytest.approx(cstar)
            elif "Mehr kann keine Regel" in text:
                assert rule == "fv" and min(shares) == pytest.approx(cstar) and max(shares) == pytest.approx(cstar)
            elif "Prozentpunkte unter" in text:
                assert 100 * (cstar - min(shares)) > 0.5
            else:
                assert 100 * (cstar - min(shares)) <= 0.5
        assert E.verdict_world("selbst", "fv", x, [1] * m)[1].startswith("Jede Person bekommt genau x")


def test_team_names_blocks():
    v = view(k=24)
    assert E.team_names(v) == "1–24"
    other = E.TeamView((0, 2, 3, 4, 7), v.stat, 0.5, 0.0, "exakt")
    assert E.team_names(other) == "1, 3–5, 8"
    assert S.team_first(8) == (0, 1, 2, 3)
