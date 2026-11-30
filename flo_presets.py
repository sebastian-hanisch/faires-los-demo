"""Permalink (Prüfen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Der Regler „Nummerierung“ ist nur bei der Familie „zwei Arten“ sichtbar (KEPT-Muster): Permalink und Preset legen seinen Wert nur in KEPT ab,
und `seed_widget` setzt ihn unmittelbar vor dem Zeichnen."""

import random
from dataclasses import dataclass

import streamlit as st

import flo_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "familie_select": SettingSpec("familie", str, "gleich", options=tuple(C.FAMILIES)),
    "nummer_radio": SettingSpec("nummern", str, "art", options=tuple(C.NUMBERINGS)),
    "n_radio": SettingSpec("n", int, C.DEFAULT_N, options=C.N_CHOICES),
    "unbeliebt_radio": SettingSpec("unbeliebt", str, "spaet_nacht", options=tuple(C.UNPOPULAR)),
    "regel_radio": SettingSpec("regel", str, "fest", options=tuple(C.RULES)),
    "team_radio": SettingSpec("team", str, "erste", options=tuple(C.TEAMS)),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"familie": "familie_select", "nummerierung": "nummer_radio", "n": "n_radio", "unbeliebt": "unbeliebt_radio", "regel": "regel_radio",
               "team": "team_radio", "seed": "seed_input"}
# Regler, die je nach Familie ausgeblendet sind: Streamlit löscht ihren Zustand, sobald sie nicht gezeichnet werden - der Wert bleibt hier erhalten.
KEPT = {"nummer_radio": "_kept_nummer_radio"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Vor dem Zeichnen eines ausblendbaren Reglers: fehlt sein Zustand, kommt der zuletzt gewählte (oder der Standard-) Wert."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def current(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade nicht gezeichnet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in st.session_state:
        return st.session_state[state_key]
    return st.session_state.get(KEPT.get(state_key, state_key), spec.default)


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def parse_param(spec: SettingSpec, raw):
    """Wert aus der Adresszeile: auf die Auswahl bzw. die Reglergrenzen prüfen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(raw)
    except (ValueError, TypeError):
        return None
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = parse_param(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        value = C.PRESETS[name][key]
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            st.session_state.pop(state_key, None)          # der Regler nimmt den Wert aus KEPT, sobald er gezeichnet wird
        else:
            st.session_state[state_key] = value
    if name in C.PRESET_E4:
        family, team, n = C.PRESET_E4[name]
        st.session_state["e4_familie"] = family
        st.session_state["e4_team"] = team
        st.session_state["e4_n"] = n
    st.session_state["e3_ansicht"] = "los"


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein ausgeblendeter mit seinem gemerkten Wert). Ein ausgeblendeter Regler, der auf die
    Rechnung keinen Einfluss hat (Nummerierung außerhalb von „zwei Arten“), zählt nicht."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    family = current("familie_select")
    for name, preset in C.PRESETS.items():
        if all(
            current(state_key) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
            if not (state_key == "nummer_radio" and family != "arten")
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
