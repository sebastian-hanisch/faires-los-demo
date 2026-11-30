"""Ausblendbare Regler (KEPT): Permalink und Preset legen ihren Wert nur in KEPT ab, nie im Zustand des Reglers - sonst zeigt der Regler später den
Mindestwert, während die App mit dem gesetzten Wert rechnet (nur im echten Browser sichtbar, AppTest sieht es nicht; der Zustand ist die prüfbare Invariante)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import flo_constants as C
import flo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _load(module):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.load_permalink_settings()
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)


def _preset(module, name):
    import importlib

    import streamlit as st
    P = importlib.import_module(module)
    P.apply_preset(name)
    st.session_state["stale"] = sorted(k for k in P.KEPT if k in st.session_state)
    st.session_state["kept"] = sorted(v for v in P.KEPT.values() if v in st.session_state)
    for key in P.KEPT:
        P.seed_widget(key)
    st.session_state["seeded"] = [st.session_state[k] == st.session_state[v] for k, v in P.KEPT.items()]


def test_permalink_writes_only_kept_for_hidden_widgets():
    at = AppTest.from_function(_load, args=("flo_presets",))
    for state_key, spec in P.SETTING_SPECS.items():
        if state_key in P.KEPT:
            at.query_params[spec.url_param] = str(spec.default)
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_writes_only_kept_for_hidden_widgets_and_seed_widget_restores_them(name):
    at = AppTest.from_function(_preset, args=("flo_presets", name))
    at.run()
    assert not at.exception
    assert at.session_state["stale"] == []
    assert at.session_state["kept"] == sorted(P.KEPT.values())
    assert all(at.session_state["seeded"])


def test_hidden_choice_survives_a_detour_through_another_family():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    at.sidebar.radio(key="nummer_radio").set_value("wechsel").run()
    at.sidebar.selectbox(key="familie_select").set_value("gleich").run()
    at.sidebar.selectbox(key="familie_select").set_value("arten").run()
    assert not at.exception
    assert at.sidebar.radio(key="nummer_radio").value == "wechsel"


def test_permalink_values_are_checked_and_applied():
    at = AppTest.from_file(APP, default_timeout=300)
    at.query_params["familie"] = "arten"
    at.query_params["nummern"] = "wechsel"
    at.query_params["n"] = "24"
    at.query_params["regel"] = "unsinn"
    at.query_params["seed"] = "99999999"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.radio(key="nummer_radio").value == "wechsel"
    assert at.sidebar.radio(key="n_radio").value == 24
    assert at.sidebar.radio(key="regel_radio").value == "fest"                # ungültiger Wert: Standard
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MAX      # auf die Grenze gesetzt


def test_parse_param():
    spec = P.SETTING_SPECS["n_radio"]
    assert P.parse_param(spec, "24") == 24 and P.parse_param(spec, "25") is None and P.parse_param(spec, "x") is None
    assert P.parse_param(P.SETTING_SPECS["seed_input"], "-5") == 0
