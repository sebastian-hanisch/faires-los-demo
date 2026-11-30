"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Tests unten stellen sicher, dass wirklich
JEDER Regler der Seitenleiste dort steht und dass jede Änderung eines Reglers die Markierung aufhebt (der ausgeblendete Regler „Nummerierung“ nur bei der
Familie „zwei Arten“, wo er gezeichnet wird)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import flo_constants as C
import flo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
ARTEN_PRESET = "Zwei Arten: Los vorab"


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))  # das Stylesheet setzt an der Klasse des Containers an
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    at.sidebar.button(key=f"preset_{ARTEN_PRESET}").click().run()          # dann ist auch die Nummerierung sichtbar
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert "nummer_radio" in schluessel
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"


def test_nummerierung_nur_bei_zwei_arten():
    at = _app()
    assert not [r for r in at.sidebar.radio if r.key == "nummer_radio"]
    at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    assert [r for r in at.sidebar.radio if r.key == "nummer_radio"]


def anderer_wert(state_key, preset_name, spec, wert):
    """Ein anderer Wert, mit dem die Einstellungen KEINEM Preset entsprechen (sonst würde zu Recht ein anderes hervorgehoben)."""
    key = next(k for k, s in P.PRESET_KEYS.items() if s == state_key)
    options = spec.options if spec.options is not None else (spec.lo, wert + 1)
    for o in options:
        changed = dict(C.PRESETS[preset_name], **{key: o})
        if o != wert and changed not in C.PRESETS.values():
            return o
    raise AssertionError(f"kein freier Wert für {state_key}")


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    name = next(iter(C.PRESETS))
    if state_key == "nummer_radio":
        name = ARTEN_PRESET
        at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"
    regler = _regler(at, state_key)
    regler.set_value(anderer_wert(state_key, name, P.SETTING_SPECS[state_key], regler.value)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()
    # erneutes Anklicken markiert wieder
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_preset_setzt_die_regler_von_experiment_4_und_die_ansicht_von_experiment_3():
    at = _app()
    at.radio(key="e3_ansicht").set_value("achter").run()
    at.sidebar.button(key="preset_Jede zweite Nummer").click().run()
    assert at.radio(key="e3_ansicht").value == "los"
    assert (at.radio(key="e4_familie").value, at.radio(key="e4_team").value, at.radio(key="e4_n").value) == ("gleich", "zweite", 48)
    at.sidebar.button(key="preset_Zwei Arten: Los vorab").click().run()
    assert (at.radio(key="e4_familie").value, at.radio(key="e4_team").value) == ("arten", "erste")
