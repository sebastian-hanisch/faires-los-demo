"""End-to-end mit Streamlits AppTest: Standard, jedes Preset, jede Option jedes Reglers (einzeln), Ecken, Experimente, Reiter, Knöpfe. Kein Python-Fehler
(insbesondere keine doppelten Element-IDs) und die Zahlen der App stimmen mit der Auswertung überein."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import flo_constants as C
import flo_curve as K
import flo_presets as P

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _widget(at, key):
    for kind in ("selectbox", "radio", "number_input"):
        try:
            return getattr(at.sidebar, kind)(key=key)
        except KeyError:
            continue
    raise KeyError(key)


def test_app_loads_without_exception_and_error():
    _ok(_fresh())


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs(name):
    at = _fresh()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ok(at)


def test_default_metrics_show_the_headline_case():
    at = _fresh()
    values = {m.label: m.value for m in at.metric}
    assert values["Streuungszahl R"] == "24,00"
    assert values["Unbeliebte Schichten im Mittel"] == "12,00"
    assert values["Weit ab (|Z − μ| ≥ 4)"] == "100,0 %"
    assert values["R im Mittel über alle Teams"] == "0,51"
    assert any("Person 1 zuerst" in c.value and "Spät, Nacht" in c.value and "Spät und Nacht" in c.value for c in at.caption)
    assert any("Hier bauen beide Regeln dieselben Pläne" in m.value for m in at.markdown)
    assert any(m.value.startswith("Die **Streuungszahl R** ist die Varianz der Teamzahl") for m in at.markdown)


def test_headline_case_makes_no_statement_about_dependent_rounding_and_checks_the_numbering():
    at = _fresh()
    warnings = [w.value for w in at.warning]
    assert "Für diese Regel gibt es hier keine Zusage R ≤ 1. Gefunden: R = 24,00 (schlechteste gefundene)." in warnings
    assert any(w.startswith("Keines der 2 000 Zufallsteams streut so stark. Der Wert ändert sich mit der Nummerierung") for w in warnings)
    assert len([m for m in at.metric if m.label.endswith("schlechteste gefundene")]) == 2


def test_one_type_team_under_the_heaviest_plan_rule_is_not_explained_by_the_numbers():
    at = _fresh()
    at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    at.sidebar.radio(key="regel_radio").set_value("gewicht").run()
    _ok(at)
    text = next(w.value for w in at.warning if w.value.startswith("Keines der"))
    assert text == ("Keines der 2 000 Zufallsteams streut so stark. Das Team ist genau eine Personenart. Dieselben Personen behalten in 20 ausgelosten "
                    "anderen Nummerierungen R = 24,00.")


def test_experiment_3_with_dependent_rounding_shows_the_value_once_and_the_coarse_bound():
    at = _fresh()
    at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    at.sidebar.radio(key="regel_radio").set_value("dr").run()
    _ok(at)
    assert [m.label for m in at.metric if m.label.endswith("schlechteste gefundene")] == ["Abhängig runden: schlechteste gefundene"]
    texts = [e.value for e in list(at.info) + list(at.warning)]
    assert any("nur die gröbere Grenze R ≤ 6" in t for t in texts)
    assert any(t.startswith("Nur eine grobe:") and "höchstens 6" in t for t in texts)
    assert any("bewiesen ist bei zwei Schichtarten nur R ≤ 6" in t or "Abhängiges Runden hier: genau" in t for t in texts)


def test_both_leading_questions_are_verbatim_in_the_intro():
    at = _fresh()
    text = "Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?"
    assert any(text in m.value for m in at.markdown)


def sidebar_options():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            for option in spec.options:
                yield key, option
        else:
            yield key, spec.lo
            yield key, spec.hi


@pytest.mark.parametrize("key, value", list(sidebar_options()))
def test_every_sidebar_option_on_its_own(key, value):
    at = _fresh()
    if key == "nummer_radio":
        at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    _widget(at, key).set_value(value).run()
    _ok(at)


@pytest.mark.parametrize("family, numbering, n, unpopular, rule, team", [
    ("gleich", "art", 12, "nacht", "dr", "erste"), ("plaene", "art", 48, "spaet_nacht", "vorab", "schlecht"),
    ("arten", "mix", 12, "spaet_nacht", "gewicht", "zufall"), ("wunsch", "art", 48, "nacht", "vorab", "zweite"),
    ("plaene", "art", 12, "nacht", "fest", "zweite"), ("arten", "wechsel", 24, "spaet_nacht", "dr", "schlecht"),
])
def test_corner_combinations(family, numbering, n, unpopular, rule, team):
    at = _fresh()
    at.sidebar.selectbox(key="familie_select").set_value(family).run()
    if family == "arten":
        at.sidebar.radio(key="nummer_radio").set_value(numbering).run()
    for key, value in (("n_radio", n), ("unbeliebt_radio", unpopular), ("regel_radio", rule), ("team_radio", team)):
        at.sidebar.radio(key=key).set_value(value).run()
    _ok(at)


def test_new_seed_button_changes_the_seed():
    at = _fresh()
    at.sidebar.selectbox(key="familie_select").set_value("wunsch").run()
    before = at.sidebar.number_input(key="seed_input").value
    next(b for b in at.sidebar.button if "Neu ziehen" in b.label).click().run()
    _ok(at)
    assert at.sidebar.number_input(key="seed_input").value != before


@pytest.mark.parametrize("rule", list(C.RULES))
def test_one_draw_shows_a_grid_for_every_rule(rule):
    at = _fresh()
    at.sidebar.radio(key="regel_radio").set_value(rule).run()
    at.button(key="draw_button").click().run()
    _ok(at)
    assert any(m.value.startswith("**Ziehung 1:**") and "jede Schichtart hat 12 Personen" in m.value for m in at.markdown)
    at.button(key="draw_button").click().run()
    assert any(m.value.startswith("**Ziehung 2:**") for m in at.markdown)
    at.sidebar.radio(key="team_radio").set_value("zweite").run()               # Wechsel der Einstellung: Zähler zurück
    assert not any(m.value.startswith("**Ziehung ") for m in at.markdown)


def test_pdf_is_only_built_on_click():
    at = _fresh()
    assert not at.get("download_button")
    at.button(key="pdf_button").click().run()
    _ok(at)
    assert at.get("download_button")


@pytest.mark.parametrize("view", ["vierer", "achter"])
def test_experiment_3_examples(view):
    at = _fresh()
    at.radio(key="e3_ansicht").set_value(view).run()
    _ok(at)
    texts = [e.value for e in list(at.info) + list(at.warning)]
    assert any("bei jedem exakten Los gemeinsam" in t for t in texts)


@pytest.mark.parametrize("family", list(C.E4_FAMILIES))
@pytest.mark.parametrize("team", list(C.E4_TEAMS))
def test_experiment_4_all_n(family, team):
    at = _fresh()
    at.radio(key="e4_familie").set_value(family).run()
    at.radio(key="e4_team").set_value(team).run()
    for n in K.N_ALL:
        at.radio(key="e4_n").set_value(n).run()
        _ok(at)


def test_experiment_5_templates_rules_and_who():
    at = _fresh()
    for template in C.E5_TEMPLATES:
        at.radio(key="e5_vorlage").set_value(template).run()
        _ok(at)
    at.radio(key="e5_vorlage").set_value("drei").run()
    for rule in C.E5_RULES:
        at.selectbox(key="e5_regel").set_value(rule).run()
        _ok(at)
    at.button(key="e5_shuffle").click().run()
    _ok(at)
    at.radio(key="e5_wer").set_value("selbst").run()
    _ok(at)
    assert not [s for s in at.selectbox if s.key == "e5_regel"]            # bei „Sie ziehen selbst“ ausgeblendet
    at.radio(key="e5_wer").set_value("welt").run()
    assert at.selectbox(key="e5_regel").value == "vorrang"                 # die letzte Wahl bleibt erhalten


def test_experiment_5_own_values_and_wrong_input():
    at = _fresh()
    at.radio(key="e5_vorlage").set_value("eigene").run()
    at.text_input(key="e5_text").set_value("0,4; 0,4; 0,1; 0,1").run()
    _ok(at)
    at.text_input(key="e5_text").set_value("0,9; 0,9; 0,9").run()
    assert not at.exception and any("Die Summe darf höchstens 1 sein" in w.value for w in at.warning)
    at.radio(key="e5_vorlage").set_value("drei").run()
    at.radio(key="e5_vorlage").set_value("eigene").run()
    assert at.text_input(key="e5_text").value == "0,9; 0,9; 0,9"          # die Eingabe bleibt beim Umschalten erhalten


def test_core_questions_and_tables_are_shown():
    at = _fresh()
    headings = [m.value for m in at.markdown]
    for q in ("**1. Stimmt jede Chance, und hält jede Ziehung die Plätze?**", "**4. Darf das Verfahren selbst ziehen?**", "**Und bei Bäumen?**"):
        assert q in headings
    assert any(e.label == "📐 Mathematische Formulierung" for e in at.expander)
    assert len(at.table) >= 1


def test_numbers_in_the_intro_come_from_the_computation():
    import flo_scenario as S
    import flo_stats as ST

    values = [ST.all_quotas_independent(S.make_roster(f, 48, "art", 1)) for f in C.FAMILIES]
    low, high = f"{100 * min(values):.1f}".replace(".", ","), f"{100 * max(values):.1f}".replace(".", ",")
    at = _fresh()
    assert any(f"{low} bis {high} % der Ziehungen" in m.value for m in at.markdown)
    assert (low, high) == ("0,3", "0,9")
