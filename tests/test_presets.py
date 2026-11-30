"""Presets: Vollständigkeit, gültige Werte, Standard = erstes Preset, und jedes Preset zeigt, was es verspricht (Verdikt-Zeilen je Preset)."""

from functools import lru_cache

import pytest

import flo_constants as C
import flo_curve as K
import flo_evaluation as E
import flo_presets as P
import flo_stats as ST


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert "Gewählt" in C.PRESET_HELP[name]                          # nach Ansicht gewählte Presets sind als gewählt gekennzeichnet


def test_preset_values_are_valid():
    for preset in C.PRESETS.values():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options
            else:
                assert spec.lo <= preset[key] <= spec.hi
        assert preset["seed"] == 1                                        # Auswahlregel: Zufalls-Seed 1
        assert preset["n"] == 48
    for name, (family, team, n) in C.PRESET_E4.items():
        assert name in C.PRESETS and family in C.E4_FAMILIES and team in C.E4_TEAMS and n in K.N_ALL


def test_default_settings_equal_the_first_preset():
    assert E.Settings(**next(iter(C.PRESETS.values()))) == E.Settings()
    assert {k: s.default for k, s in P.SETTING_SPECS.items()} == {P.PRESET_KEYS[k]: v for k, v in next(iter(C.PRESETS.values())).items()}


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


@lru_cache(maxsize=None)
def result_for(settings, rule):
    return E.analyse_rule(settings, rule)


def evaluate(name):
    s = E.Settings(**C.PRESETS[name])
    res = result_for(s, s.regel)
    dr = result_for(s, "dr")
    v = E.team_view_for(res, s.team, s.seed)
    v_dr = E.view_team(res.roster, res.U, dr.lot, ST.unpopular_matrix(dr.lot, res.U), v.team, dr.equal_blind)
    return {
        "view": v,
        "e1": E.verdict_balance(v, s.n)[1],
        "e2": E.verdict_which_team(v, s.team, s.regel, res.equal_blind, res.cloud, s.n)[1],
        "e2x": E.extra_lines(s.regel, v, v_dr, res.cloud, dr.cloud),
        "e3": E.verdict_guarantee(len(res.U) == 1, s.regel, res.equal_blind, E.candidates_for(res, v), s.n)[1],
    }


EXPECTED = {
    # Preset: (E1 enthält, E2 enthält, Zahl der Zusatzzeilen, E3 enthält)
    "48 Gleiche, feste Regel": ("Alles oder nichts", "Keines der 2 000 Zufallsteams", 1,
                                "Für diese Regel gibt es hier keine Zusage R ≤ 1. Gefunden: R = 24,00"),
    "Dieselben, abhängig gerundet": ("Ruhiger als unabhängiges Würfeln", "Gleichbehandlung", 0, "Gleichbehandlung"),
    "Jede zweite Nummer": ("genau 12,00 unbeliebte Schichten (exakt)", "ruhiger als im Mittel", 2, "keine Zusage R ≤ 1"),
    "Zwei Arten: Los vorab": ("fache Varianz", "0 der 2 000 Zufallsteams liegen noch höher", 0, "keine Zusage R ≤ 1"),
    "Eine Schichtart: die Zusage": ("Ruhiger", "Gesucht, nicht gezogen", 0, "Bewiesen"),
    "Gemischte Wünsche": ("fache Varianz", "Keines der 2 000 Zufallsteams", 1, "keine Zusage R ≤ 1"),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_each_preset_shows_what_it_promises(name):
    e1, e2, extra, e3 = EXPECTED[name]
    got = evaluate(name)
    assert e1 in got["e1"], got["e1"]
    assert e2 in got["e2"], got["e2"]
    assert len(got["e2x"]) == extra, got["e2x"]
    assert e3 in got["e3"], got["e3"]


def test_preset_e4_verdicts():
    points = K.load_curve()["points"]
    expected = {"48 Gleiche, feste Regel": "genügt das Los vorab", "Dieselben, abhängig gerundet": "genügt das Los vorab",
                "Jede zweite Nummer": "genügt das Los vorab", "Zwei Arten: Los vorab": "nicht jedes Team"}
    for name, text in expected.items():
        family, team, n = C.PRESET_E4[name]
        value = points[str(n)]["vorab"][team]
        assert text in E.verdict_vorab(family, team, n, value["value"], value["se"])[1]
    assert set(C.PRESET_E4) == set(expected)


def test_median_line_of_preset_1_says_quieter_for_the_middle_team():
    assert any("mittlere Zufallsteam (Median)" in line for line in evaluate("48 Gleiche, feste Regel")["e2x"])
    assert any("ruhiger als abhängiges Runden" in line for line in evaluate("Jede zweite Nummer")["e2x"])
