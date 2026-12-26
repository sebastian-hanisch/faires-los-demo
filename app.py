"""Gleiche Chancen, ungleiche Teams - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Schichtlos mit festen Platzzahlen: vier Regeln treffen jede zugesagte Chance genau und halten in jeder Ziehung alle Plätze, streuen die Zahl unbeliebter
Schichten eines Teams aber ganz verschieden. Alle Daten sind ausgedacht.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import math

import pandas as pd
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import flo_algorithm as A
import flo_constants as C
import flo_contention as CR
import flo_curve as K
import flo_evaluation as E
import flo_scenario as S
import flo_stats as ST
from flo_layout import dunkles_design, kopf_css
from flo_pdf_export import build_report
from flo_presets import (
    KEPT,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
)
from flo_visualization import build_chances, build_cloud, build_contention, build_curve, build_plan_grid, build_team_distribution

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Gleiche Chancen, ungleiche Teams – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def _lottery(familie, nummerierung, n, seed, rule):
    return E.build_lot(E.Settings(familie=familie, nummerierung=nummerierung, n=n, seed=seed), rule)


@st.cache_data(show_spinner=False, max_entries=64)
def _result(familie, nummerierung, n, unbeliebt, seed, rule):
    settings = E.Settings(familie=familie, nummerierung=nummerierung, n=n, unbeliebt=unbeliebt, regel=rule, seed=seed)
    return E.analyse_rule(settings, rule, _lottery(familie, nummerierung, n, seed, rule))


@st.cache_data(show_spinner=False, max_entries=64)
def _same_plans(familie, nummerierung, n, seed):
    return E.same_decompositions(S.make_roster(familie, n, nummerierung, seed))


@st.cache_data(show_spinner=False, max_entries=64)
def _renumbered(familie, nummerierung, n, unbeliebt, seed, rule, team):
    """(R derselben Personen in anderen Nummerierungen, Team = genau eine Personenart?)"""
    roster = S.make_roster(familie, n, nummerierung, seed)
    return E.renumbered_ratios(roster, C.UNPOPULAR[unbeliebt], rule, team, seed), E.is_one_type(roster, team)


@st.cache_data(show_spinner=False)
def _quota_range():
    """Unabhängiges Würfeln trifft alle vier Platzzahlen: kleinste und größte Wahrscheinlichkeit über vier Beispiel-Lose mit n = 48 (Zufalls-Seed 1)."""
    values = [ST.all_quotas_independent(S.make_roster(f, 48, "art", C.DEFAULT_SEED)) for f in C.FAMILIES]
    return min(values), max(values)


@st.cache_data(show_spinner=False)
def _stored_curve():
    return K.load_curve()


@st.cache_data(show_spinner=False, max_entries=32)
def _live_point(n, team, seed):
    vorab = K.sampled_point(n, "vorab", seed, runs=C.VORAB_RUNS)[team][0]
    dr = K.sampled_point(n, "dr", seed, draws=C.DR_DRAWS)[team][0]
    return vorab, dr


@st.cache_data(show_spinner=False, max_entries=8)
def _example(view):
    return E.example_result(view)


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


def _kept_widget(key, default, draw):
    """Ausblendbarer Regler im Hauptbereich: den Wert in einem eigenen Schlüssel merken und vor dem Zeichnen wieder einsetzen."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"_kept_{key}", default)
    value = draw()
    st.session_state[f"_kept_{key}"] = value
    return value


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in flo_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎟️ Gleiche Chancen, ungleiche Teams")

quota_low, quota_high = _quota_range()
st.markdown(
    f"""
Die Leitfragen dieser Reihe: **Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?**

Auf der Seite „Ein Weg je Auftrag“ dieser Reihe hält eine Gassenlast beim Würfeln der Wege ihre LP-Grenze nur im Mittel. Hier sind die Grenzen hart: Jede der vier
Schichtarten hat **n/4 Plätze**, und **jede Ziehung** muss sie treffen. Beim unabhängigen Würfeln treffen bei 48 Personen alle vier Zahlen zugleich nur in
{E.de(100 * quota_low, 1)} bis {E.de(100 * quota_high, 1)} % der Ziehungen (vier ausgedachte Beispiel-Lose).

Ein **Los** gibt jeder Person genau ihre **zugesagte Chance** auf jede Schichtart und hält dabei alle Plätze. Ein Los heißt hier **fair**, wenn jede Person genau ihre
zugesagte Chance hat; über Gruppen sagt das nichts. Ein **Team** fragt: Wie viele unbeliebte Schichten bekommen wir zusammen? Die vier Regeln dieser Seite
antworten darauf nicht alle gleich. Zum Einstieg gibt es den Expander **💬 In einfachen Worten**. Weiter unten: **Die Teams**, die Experimente 1 bis 4, der Reiter **Und wenn nicht Sie ziehen?**, **🚧 Wo die Annahmen enden** und der Expander
**📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/faires-schichtlos-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Schichten werden ausgelost. Ein **exaktes** Los gibt jeder Person genau ihre zugesagte Chance und besetzt in jeder Ziehung alle Plätze. Auch wie viele unbeliebte Schichten ein **Team** im Mittel bekommt, steht damit fest. Wie weit eine einzelne Ziehung davon entfernt liegen kann, legt die Zusage an die Personen nicht fest.

Die Demo vergleicht mehrere Losregeln. Beim abhängigen Runden gibt es für jedes Team eine bewiesene Grenze der Schwankung: eine engere bei einer unbeliebten Schichtart, eine gröbere bei zwei. Für die anderen Regeln folgt daraus nichts. Alle Personen, Chancen und Teams sind ausgedacht.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/faires-schichtlos-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert abhängiges Runden", expanded=True):
    st.markdown(
        """
1. Jede Chance, die noch weder 0 noch 1 ist, ist offen. Man sucht einen **Kreis** aus offenen Chancen (abwechselnd Person und Schichtart). Gandhi u. a. suchen ihn per Tiefensuche; diese Seite lost ihn mit einem Zufallsweg aus.
2. Die Chancen auf dem Kreis teilt man abwechselnd in **A** und **B** und verschiebt: A hoch und B runter um denselben Betrag, oder umgekehrt.
3. **Handschritt** auf einem Viererkreis mit 0,7 (A, zweimal) und 0,3 (B, zweimal): nach oben passt höchstens +0,3, nach unten höchstens 0,7. Mit
   Wahrscheinlichkeit 0,7 steigt A um 0,3 (B sinkt), mit 0,3 sinkt A um 0,7 (B steigt). Die erwartete Änderung ist 0,7 · 0,3 − 0,3 · 0,7 = 0: Jede Chance bleibt im
   Mittel, wie sie war. Mindestens eine Chance ist danach 0 oder 1, und jede Zeilen- und Spaltensumme bleibt gleich.
4. Das wiederholt man, bis nichts mehr offen ist: Das Ergebnis ist ein Plan mit vollen Plätzen, und jede Chance stimmt exakt (bewiesen).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Los**")
    familie = st.selectbox("Familie (Chancen je Person)", list(C.FAMILIES), format_func=C.FAMILIES.get, key="familie_select", help=C.FAMILY_HELP)
    if familie == "arten":
        seed_widget("nummer_radio")
        nummerierung = st.radio("Nummerierung der zwei Arten", list(C.NUMBERINGS), format_func=C.NUMBERINGS.get, key="nummer_radio",
                                help="Welche Personennummern zu welcher Art gehören. „Zufällig durchmischt“ hängt am Zufalls-Seed.")
        st.session_state[KEPT["nummer_radio"]] = nummerierung
    else:
        nummerierung = "art"
    n = st.radio("Belegschaft n", C.N_CHOICES, key="n_radio", horizontal=True, help="Je Schichtart gibt es n/4 Plätze, jede Person genau eine Schicht.")
    unbeliebt = st.radio("Unbeliebt", list(C.UNPOPULAR), format_func=C.UNPOPULAR_LABELS.get, key="unbeliebt_radio", horizontal=True)
    st.markdown("**Regel und Team**")
    regel = st.radio("Losregel", list(C.RULES), format_func=C.RULES.get, key="regel_radio", help=C.RULE_HELP)
    team_choice = st.radio("Team (n/2 Personen)", list(C.TEAMS), format_func=C.TEAMS.get, key="team_radio", help=C.TEAM_HELP)
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
                           help="Bestimmt die zufälligen Familien, die zufällige Nummerierung, das zufällige Team, die Zufallsteams und die Stichproben.")
    st.button("🎲 Neu ziehen", width="stretch", on_click=randomize_seed)

sync_query_params({"familie_select": familie, "nummer_radio": st.session_state.get(KEPT["nummer_radio"], "art"), "n_radio": int(n),
                   "unbeliebt_radio": unbeliebt, "regel_radio": regel, "team_radio": team_choice, "seed_input": int(seed)})

settings = E.Settings(familie, nummerierung, int(n), unbeliebt, regel, team_choice, int(seed))

with st.spinner("Lose werden gezogen und gezählt (bei n = 48 wenige Sekunden) ..."):
    result = _result(settings.familie, settings.nummerierung, settings.n, settings.unbeliebt, settings.seed, settings.regel)
    result_dr = result if settings.regel == "dr" else _result(settings.familie, settings.nummerierung, settings.n, settings.unbeliebt, settings.seed, "dr")

roster = result.roster
U = result.U
view = E.team_view_for(result, settings.team, settings.seed)
# Für den Vergleich in den Zusatzzeilen: dasselbe Team beim abhängigen Runden (bei „schlechteste gefundene“ die der gewählten Regel).
view_dr = E.view_team(roster, U, result_dr.lot, ST.unpopular_matrix(result_dr.lot, U), view.team, result_dr.equal_blind)
validity = E.validity_of(result)
k = len(view.team)
mean_r = E.mean_ratio(settings.n, k)
unpopular_text = C.UNPOPULAR_LABELS[settings.unbeliebt]
exact_rule = settings.regel in ST.EXACT_RULES

# --- Hauptbild ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Das Los und ein Team")
family_text = C.FAMILIES[settings.familie] + (f", {C.NUMBERINGS[settings.nummerierung]}" if settings.familie == "arten" else "")
st.markdown(f"**{settings.n} Personen** ({family_text}), je {settings.n // 4} Plätze Früh, Tag, Spät, Nacht. Unbeliebt: **{unpopular_text}**. "
            f"Regel: **{C.RULES[settings.regel]}**. Team: **{C.TEAMS[settings.team]}** (Nummern {E.team_names(view)}).")
st.markdown("Die **Streuungszahl R** ist die Varianz der Teamzahl geteilt durch die beim unabhängigen Würfeln mit denselben Chancen: 1 = gleich groß, "
            "0 = die Zahl schwankt nicht, über 1 = größer.")

if not validity.plans_ok or validity.chances_exact is False:
    _show(E.verdict_validity(validity, settings.regel))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Unbeliebte Schichten im Mittel", E.de(view.stat.mu, 2), help="Erwartungswert: die Summe der zugesagten Chancen im Team. Für dasselbe Team bei jeder Regel gleich.")
m2.metric("Streuungszahl R", "–" if view.stat.fixed else E.de(view.ratio, 2),
          help="Varianz der Teamzahl geteilt durch die Varianz beim unabhängigen Würfeln. 1 heißt: wie unabhängig gewürfelt.")
m3.metric(f"Weit ab (|Z − μ| ≥ {C.FAR_LIMIT})", E.pct(view.stat.share_far), help="Anteil der Ziehungen, in denen die Teamzahl mindestens 4 vom Mittel abweicht.")
m4.metric("R im Mittel über alle Teams", E.de(mean_r, 2),
          help="(n−k)/(n−1): Quotient der Mittel über alle Teams dieser Größe, bei jedem exakten Los gleich.")
st.caption(f"R dieses Teams: {E.ratio_text(view)}.")
if exact_rule:
    st.caption(f"Gerechnet für dieses Team, mit der Bearbeitung nach Nummern (Person 1 zuerst), der Schichtfolge Früh, Tag, Spät, Nacht und "
               f"unbeliebt = {unpopular_text}. Mit anderen Festlegungen kann der Wert ein anderer sein.")

left, right = st.columns(2)
promised, got, band = E.chances_for_plot(result)
with left:
    st.markdown("**Die Zusage: Chance je Person auf eine unbeliebte Schicht**")
    st.plotly_chart(build_chances(promised, got, band, view.team, exact=settings.regel != "dr"), width="stretch", key="chances_chart")
    if settings.regel == "dr":
        st.caption("Punkte: Häufigkeit in den Ziehungen mit 95-%-Rauschband (punktweise). Dass die Chance stimmt, ist bewiesen.")
    elif settings.regel == "vorab":
        st.caption("Punkte: aus den Zerlegungen aller Auslosungen nachgerechnet. Jede einzelne Zerlegung trifft jede Chance genau.")
    else:
        st.caption("Punkte: aus der Zerlegung in ganzen Zahlen nachgerechnet; sie liegen genau auf den Balken.")
with right:
    st.markdown("**Was das Team bekommt: Verteilung der Zahl unbeliebter Schichten**")
    st.plotly_chart(build_team_distribution(view.stat.dist, E.independent_for(result, view), view.stat.mu), width="stretch", key="dist_chart")
    basis = "exakt aus der Zerlegung" if exact_rule else (f"{len(set(result.lot.group.tolist()))} Auslosungen" if settings.regel == "vorab"
                                                          else f"{E.de_int(result.lot.n_groups)} Ziehungen")
    if settings.team == "schlecht" and not exact_rule:
        basis += ", davon gezeigt die zweite Hälfte (gesucht wurde auf der ersten)"
    st.caption(f"Grün: dieses Los ({basis}). Linie: unabhängiges Würfeln mit denselben Chancen; dabei sind die Platzzahlen nicht eingehalten.")

if exact_rule:
    n_parts = len(result.lot.rows)
    note = f"Die Zerlegung besteht aus **{n_parts} Plänen**."
    if _same_plans(settings.familie, settings.nummerierung, settings.n, settings.seed):
        note += " **Hier bauen beide Regeln dieselben Pläne** (Feste Regel und Größtes Gewicht zuerst, live verglichen)."
    st.markdown(note)

draw_key = (settings.familie, settings.nummerierung, settings.n, settings.unbeliebt, settings.regel, settings.team, settings.seed)
if st.session_state.get("flo_draw_for") != draw_key:
    st.session_state["flo_draw_for"] = draw_key
    st.session_state["flo_draw_number"] = 0
if st.button("🎰 Eine Ziehung zeigen", key="draw_button"):
    st.session_state["flo_draw_number"] += 1
if st.session_state["flo_draw_number"]:
    plan = E.single_draw(settings, settings.regel, st.session_state["flo_draw_number"])
    if not A.check_plan(roster.Y, plan):
        st.error("Der gezogene Plan verletzt eine Platzzahl oder nutzt eine Zuweisung mit Chance 0.")
    z = sum(1 for i in view.team if plan[i] in U)
    st.markdown(f"**Ziehung {st.session_state['flo_draw_number']}:** Das Team bekommt **{z}** unbeliebte Schichten; jede Schichtart hat "
                f"{settings.n // 4} Personen.")
    st.plotly_chart(build_plan_grid(plan, view.team, U), width="stretch", key="grid_chart")

# Verdikt von Experiment 2 (auch im PDF): Fällt ein Nummern-Team auf, werden dieselben Personen in anderen Nummerierungen nachgerechnet.
renumbered, one_type = (), False
if E.stands_out(view, settings.team, settings.regel, result.equal_blind, result.cloud):
    renumbered, one_type = _renumbered(settings.familie, settings.nummerierung, settings.n, settings.unbeliebt, settings.seed, settings.regel, view.team)
which = E.verdict_which_team(view, settings.team, settings.regel, result.equal_blind, result.cloud, settings.n, renumbered, one_type)

# PDF erst auf Klick erzeugen (sonst bei jedem Lauf).
pdf_key = repr(draw_key)
if st.button("📄 PDF-Bericht erstellen", key="pdf_button"):
    balance = E.verdict_balance(view, settings.n)
    independent = E.independent_for(result, view)
    dist_rows = [(z_value, E.de(100 * a, 1), E.de(100 * b, 1)) for z_value, (a, b) in enumerate(zip(view.stat.dist, independent))
                 if a > 0.0005 or b > 0.0005]
    st.session_state["flo_pdf"] = (pdf_key, build_report(
        "Gleiche Chancen, ungleiche Teams",
        "Schichtlos mit festen Platzzahlen; alle Daten ausgedacht.",
        [("Belegschaft", f"{settings.n} Personen"), ("Familie", family_text), ("Unbeliebt", unpopular_text), ("Regel", C.RULES[settings.regel]),
         ("Team", f"{C.TEAMS[settings.team]} (Nummern {E.team_names(view)})"), ("Zufalls-Seed", str(settings.seed))],
        [("Unbeliebte Schichten im Mittel", E.de(view.stat.mu, 2)), ("Streuungszahl R", E.ratio_text(view)),
         (f"Anteil |Z - mu| >= {C.FAR_LIMIT}", E.pct(view.stat.share_far)), ("R im Mittel über alle Teams (n-k)/(n-1)", E.de(mean_r, 3)),
         ("Gilt für", f"dieses Team, unbeliebt = {unpopular_text}, Regel {C.RULES[settings.regel]}")],
        dist_rows, [("Experiment 1", balance[1]), ("Experiment 2", which[1])]))
if st.session_state.get("flo_pdf", (None,))[0] == pdf_key:
    st.download_button("⬇️ PDF herunterladen", st.session_state["flo_pdf"][1], file_name="faires_los.pdf", mime="application/pdf", key="pdf_download")

st.markdown("### 🔬 Experiment 1: Gleiche Balken, anderes Team")
st.caption("Wechseln Sie in der Seitenleiste die Losregel (z. B. auf „Abhängig runden“): Die Zusage bleibt, die Verteilung der Teamzahl kann sich ändern.")
_show(E.verdict_balance(view, settings.n))

st.markdown("---")

# --- Die Teams ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 👥 Die Teams")
st.caption(f"Die Streuungszahl R von {E.de_int(C.CLOUD_TEAMS)} Zufallsteams mit je {settings.n // 2} Personen: gewählte Regel gegen abhängiges Runden. "
           "Bei Stichprobenregeln enthält jeder Wert Schätzrauschen; sind alle Personen gleich, steht dort der exakte Wert.")
marks = [("Nummern 1 bis n/2", result.first.ratio, C.COLOR_TEAM, "solid"), ("jede zweite Nummer", result.second.ratio, "#7b4a9e", "dash"),
         ("schlechteste gefundene", result.worst.ratio if result.worst else None, "#c0392b", "dashdot")]
if settings.team == "zufall" and not view.stat.fixed:
    marks.append(("gewähltes Zufallsteam", view.ratio, "#111111", "dot"))
st.plotly_chart(build_cloud(result.cloud, result_dr.cloud, C.RULES[settings.regel], marks, mean_r), width="stretch", key="cloud_chart")
med, p95, top = E.cloud_numbers(result.cloud)
med_dr, p95_dr, top_dr = E.cloud_numbers(result_dr.cloud)
st.markdown(
    f"| {E.de_int(C.CLOUD_TEAMS)} Zufallsteams | Median | 95-%-Wert | größter |\n|---|---|---|---|\n"
    f"| {C.RULES[settings.regel]} | {E.de(med, 2)} | {E.de(p95, 2)} | {E.de(top, 2)} |\n"
    + ("" if settings.regel == "dr" else f"| Abhängig runden | {E.de(med_dr, 2)} | {E.de(p95_dr, 2)} | {E.de(top_dr, 2)} |\n")
)

st.markdown("### 🔬 Experiment 2: Welches Team?")
rows = []
for choice in C.TEAMS:
    v = E.team_view_for(result, choice, settings.seed)
    rows.append({"Team": C.TEAMS[choice] + (" (gewählt)" if choice == settings.team else ""),
                 "R": "–" if v.stat.fixed else E.de(v.ratio, 2),
                 "Standardfehler": "exakt" if v.kind != "stichprobe" else E.de(v.se, 2),
                 f"weit ab (≥ {C.FAR_LIMIT})": E.pct(v.stat.share_far)})
st.table(pd.DataFrame(rows).set_index("Team"))
_show(which)
for line in E.extra_lines(settings.regel, view, view_dr, result.cloud, result_dr.cloud):
    st.info(line)
st.markdown(E.fixed_sentence_teams(settings.regel, settings.n, two_shifts=settings.unbeliebt == "spaet_nacht"))
if exact_rule:
    st.caption(f"Die feste Regel arbeitet die Personen nach Nummern ab. Bei 48 Gleichen und unbeliebt = Spät und Nacht hat das Team 1 bis 24 unter "
               f"{C.ORDER_RUNS} anderen, ausgelosten und dann festen Bearbeitungsfolgen im Median R = {E.de(C.ORDER_MEDIAN, 2)} "
               f"(kleinstes {E.de(C.ORDER_MIN, 2)}, größtes {E.de(C.ORDER_MAX, 2)}). Größtes Gewicht zuerst löst Gleichstände nach den Nummern auf: Bei "
               f"{C.ORDER_RUNS} ausgelosten Gleichstandsfolgen hatte dasselbe Team bei 48 Gleichen im Median R = {E.de(C.TIE_EQUAL_MEDIAN, 2)} (größtes "
               f"{E.de(C.TIE_EQUAL_MAX, 2)}), bei zwei Arten nach Art in jeder dieser Folgen R = 24,00.")

st.markdown("---")

# --- Experiment 3 -------------------------------------------------------------------------------------------------------------------------------

st.markdown("### 🔬 Experiment 3: Wo es eine Zusage gibt")
e3_view = st.radio("Betrachtet wird", list(C.E3_VIEWS), format_func=C.E3_VIEWS.get, key="e3_ansicht", horizontal=True,
                   help="Die zwei kleinsten Beispiele: vier Personen, je Schichtart ein Platz, unbeliebt Spät und Nacht, ohne Zufall in der Rechnung.")
if e3_view == "los":
    one_shift = len(U) == 1
    st.caption(f"Unbeliebt: {unpopular_text} (Regler in der Seitenleiste). Gezeigt ist die Streuungszahl der schlechtesten gefundenen Gruppe. Die Suche "
               "kann ein schlimmeres Team verfehlen; bei Stichproben ist der Wert (auf der zweiten Hälfte der Ziehungen gemessen) eine Schätzung."
               + (" Bei den Zerlegungsregeln ist er mit der Bearbeitung nach Nummern und diesen unbeliebten Schichtarten gerechnet." if exact_rule else ""))
    shown_rules = [(result, C.RULES[settings.regel])] + ([] if settings.regel == "dr" else [(result_dr, C.RULES["dr"])])
    for column, (res, label) in zip(st.columns(2), shown_rules):
        if res.worst is None:
            column.metric(label, "–")
        else:
            column.metric(f"{label}: schlechteste gefundene", E.de(res.worst.ratio, 2))
            column.caption(E.ratio_text(res.worst))
    _show(E.verdict_guarantee(one_shift, settings.regel, result.equal_blind, E.candidates_for(result, view), settings.n))
else:
    ex = _example(e3_view)
    st.markdown("Zwei getrennte Viererkreise: Personen 1 und 2 haben je 50 % Früh und Spät, Personen 3 und 4 je 50 % Tag und Nacht." if e3_view == "vierer"
                else "Achterkreis: Person 1 Früh oder Spät, 2 Spät oder Tag, 3 Tag oder Nacht, 4 Nacht oder Früh, je 50 %.")
    table = []
    for plan, probs in ex.plans:
        row = {"Plan (Person 1 bis 4)": " ".join(C.SHIFTS[s] for s in plan),
               "Teamzahl": sum(1 for i in ex.team if plan[i] in E.EXAMPLE_U)}
        for rule, p in probs.items():
            row[C.RULES[rule]] = str(p) if p else "–"
        table.append(row)
    st.table(pd.DataFrame(table).set_index("Plan (Person 1 bis 4)"))
    team_text = "{" + ", ".join(str(i + 1) for i in ex.team) + "}"
    st.markdown(f"Team {team_text}, unbeliebt Spät und Nacht, zugesagte Erwartung {E.de(ex.mean_z, 0)}; R je Regel: "
                + ", ".join(f"{C.RULES[r]} {E.de(float(v), 2)}" for r, v in ex.ratios.items()) + ".")
    _show(E.verdict_example(e3_view, ex))

st.markdown("**Und bei Bäumen?**")
st.markdown(
    "Beim bipartiten abhängigen Runden ist die negative Korrelation nur zwischen Zuweisungen an derselben Person oder Schichtart bewiesen. Bei "
    "Spannbäumen gibt es Ziehverfahren mit dieser Eigenschaft für jede Kantenmenge (Swap- und Pipage-Runden, Max-Entropie-Verteilung); nicht jede "
    "Spannbaumverteilung mit denselben Einzelwahrscheinlichkeiten hat sie. Eine bekannte Anwendung ist die Rundreise: Karlin, Klein und Oveis Gharan "
    "beweisen für metrische Rundreisen (mit Dreiecksungleichung) mit Max-Entropie-Bäumen im Erwartungswert eine Güte knapp unter dem 3/2-Fachen des "
    "Optimums. Das ist eine Aussage über die Zusage; dass das Verfahren in der Praxis die kürzesten Rundreisen liefert, folgt daraus nicht."
)

st.markdown("---")

# --- Experiment 4 -------------------------------------------------------------------------------------------------------------------------------

st.markdown("### 🔬 Experiment 4: Hilft es, Nummern und Schichtfolge vorher auszulosen?")
st.caption("Eigene Regler dieses Experiments. Unbeliebt: Spät und Nacht. Bei „zwei Arten, nach Art“ ist das Team „Nummern 1 bis n/2“ genau eine Art.")
for key, default in (("e4_familie", "gleich"), ("e4_team", "erste"), ("e4_n", 48)):
    if key not in st.session_state:
        st.session_state[key] = default
c1, c2, c3 = st.columns([2, 2, 3])
e4_family = c1.radio("Familie", list(C.E4_FAMILIES), format_func=C.E4_FAMILIES.get, key="e4_familie")
e4_team = c2.radio("Team", list(C.E4_TEAMS), format_func=C.E4_TEAMS.get, key="e4_team")
e4_n = c3.radio("Belegschaft n ", list(K.N_ALL), key="e4_n", horizontal=True)

live = None
if e4_family == "gleich":
    points = {str(m): {rule: {e4_team: {"value": E.mean_ratio(m, m // 2), "se": 0.0}} for rule in ("vorab", "dr")} for m in K.N_ALL}
else:
    points = _stored_curve()["points"]
    if e4_n <= 48:
        with st.spinner("Live-Punkt wird gerechnet ..."):
            live_vorab, live_dr = _live_point(int(e4_n), e4_team, settings.seed)
        live = {"n": e4_n, "vorab": live_vorab, "dr": live_dr}
st.plotly_chart(build_curve(points, e4_team, live), width="stretch", key="curve_chart")
if e4_family == "gleich":
    st.caption("Bei gleichen Personen und nummernblinden Regeln hat jedes Team genau (n−k)/(n−1): beide Kurven liegen exakt aufeinander (hergeleitet).")
else:
    st.caption("Rauten: exakt (alle Artenfolgen mal 24 Schichtfolgen); Kreise: gespeicherte Stichproben mit 2 Standardfehlern; Kreuze: live mit "
               f"{C.VORAB_RUNS} Auslosungen bzw. {E.de_int(C.DR_DRAWS)} Ziehungen und dem aktuellen Zufalls-Seed.")
point = points[str(e4_n)]
_show(E.verdict_vorab(e4_family, e4_team, int(e4_n), point["vorab"][e4_team]["value"], point["vorab"][e4_team]["se"]))
_show(E.verdict_vorab_dr(e4_family, int(e4_n), point["dr"][e4_team]["value"], point["dr"][e4_team]["se"]))

st.markdown("---")

# --- Reiter --------------------------------------------------------------------------------------------------------------------------------------

(tab_world,) = st.tabs(["🙋 Und wenn nicht Sie ziehen?"])
with tab_world:
    st.markdown("### 🔬 Experiment 5: Und wenn nicht Sie ziehen?")
    st.markdown("Bis hier durften Sie alle gemeinsam losen. Jetzt fragt jede Person unabhängig mit bekannter Wahrscheinlichkeit an, und Sie wählen nur noch "
                "unter den Anfragenden. Es gibt einen Platz; die Anfragewahrscheinlichkeiten x haben zusammen höchstens 1.")
    c1, c2 = st.columns(2)
    template = c1.radio("Anfragewahrscheinlichkeiten x", list(C.E5_TEMPLATES), format_func=C.E5_TEMPLATES.get, key="e5_vorlage")
    who = c2.radio("Wer zieht?", list(C.E5_WHO), format_func=C.E5_WHO.get, key="e5_wer")
    x = CR.TEMPLATES.get(template)
    if template == "eigene":
        text = _kept_widget("e5_text", C.E5_DEFAULT_TEXT, lambda: c1.text_input("3 bis 8 Werte, mit Semikolon getrennt", key="e5_text"))
        try:
            x = CR.parse_requests(text)
        except ValueError as exc:
            st.warning(f"{exc} Gezeigt wird die Vorlage „drei“.")
            x = CR.TEMPLATES["drei"]
    rule5 = "fv"
    order = None
    if who == "welt":
        rule5 = _kept_widget("e5_regel", "gleich", lambda: c2.selectbox("Auflösungsregel", list(C.E5_RULES), format_func=C.E5_RULES.get, key="e5_regel"))
        if rule5 == "vorrang":
            if c2.button("🔀 Reihenfolge würfeln", key="e5_shuffle"):
                st.session_state["e5_order_number"] = st.session_state.get("e5_order_number", 0) + 1
            order = list(range(len(x)))
            number = st.session_state.get("e5_order_number", 0)
            if number:
                S.stream(S.TAG_DRAW, settings.seed, 1000 + number).shuffle(order)
            c2.caption("Vorrang: " + " vor ".join(f"A{i + 1}" for i in order))
    shares = [1.0] * len(x) if who == "selbst" else CR.service_shares(rule5, x, order)
    cstar = CR.best_common_share(x)
    st.plotly_chart(build_contention(x, shares, cstar), width="stretch", key="e5_chart")
    if who == "selbst":
        st.caption("Sie ziehen selbst: Eine Person bekommt den Platz mit Wahrscheinlichkeit x (mit 1 − Σx niemand). So erhält jede ihre volle Chance x; "
                   "gemessen an x ist das der Anteil 1.")
    else:
        st.markdown(f"Kleinster Anteil: **{E.pct(min(shares))}**; mehr als c* = **{E.pct(cstar)}** ist für alle zugleich nicht möglich.")
    if who == "welt" and rule5 == "vorrang":
        low, mid, high = CR.priority_spread(x)
        st.markdown(f"Kleinster Anteil über **alle** {E.de_int(math.factorial(len(x)))} Vorrangfolgen: kleinster {E.pct(low)}, "
                    f"Median {E.pct(mid)}, größter {E.pct(high)}.")
    _show(E.verdict_world(who, rule5, x, shares))
    st.caption("Das Gleichlos ist zugleich „wer zuerst kommt“ bei zufälliger Reihenfolge und braucht kein x. Voraussetzungen hier: unabhängige Anfragen, "
               "bekannte x; beides ist gesetzt.")

st.markdown("---")

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
st.markdown("**1. Stimmt jede Chance, und hält jede Ziehung die Plätze?**")
_show(E.verdict_validity(validity, settings.regel))
st.markdown("**2. Wie weit liegt dieses Team ab?**")
_show(E.verdict_distance(view, exact_rule))
st.markdown("**3. Gilt dafür eine Zusage?**")
_show(E.verdict_promise(len(U) == 1, settings.regel, result.equal_blind, settings.n, k))
st.markdown("**4. Darf das Verfahren selbst ziehen?**")
_show(E.verdict_may_draw(x))

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was außerhalb gilt |
|---|---|
| Eine Schicht je Person, ein Tag, ganzzahlige Platzzahlen | Mehrere Schichten je Person, Ruhezeiten oder Wochenpläne sind hier nicht modelliert. |
| Das Team ist beim Losen unbekannt | Kennt man es vorher, gibt es bei einer unbeliebten Schichtart ein Los, das die Teamzahl in jeder Ziehung auf- oder abrundet (Argument über einen ganzzahligen Fluss). Bei zwei gelang das in allen 23 nachgerechneten kleinen Fällen (n = 8, Team Nummern 1 bis 4), im Allgemeinen nicht (Achterkreis, Experiment 3). Das Verfahren dazu steht nicht auf der Seite. |
| Chancen und Plätze sind Eingabe | Wie man aus Wünschen faire Chancen macht, beantwortet diese Seite nicht. Einfach nacheinander zu ziehen und dabei die Plätze einzuhalten, trifft vorgegebene Chancen nicht von selbst: Die Demo [Zufallsgremium](https://sebastianhanisch-zufallsgremium-demo.streamlit.app/) zeigt an einem Beispiel mit Quoten, dass das einfache Ziehen ungleiche Chancen ergibt, wo gleiche möglich wären (dort sind die Chancen das Ergebnis, nicht die Vorgabe). |
| Alle Daten ausgedacht | Keine echten Dienstpläne, keine Aussage über reale Teams. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/faires-schichtlos-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist für jede Person und jede Schichtart eine zugesagte Chance. Gesucht ist eine Zufallsverteilung über Dienstpläne, die jede Chance genau trifft und in jedem Plan jede Schichtart gleich oft vergibt. Gemessen wird, wie stark die Zahl unbeliebter Schichten eines Teams schwankt, verglichen mit unabhängigem Würfeln, das die Platzzahlen nicht einhält.

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Personen; jede Schichtart hat $n/4$ Plätze |
| $y_{ij}$ | zugesagte Chance, dass Person $i$ Schichtart $j$ bekommt |
| $U$, $p_i$ | unbeliebte Schichtarten und Chance der Person $i$ auf eine davon |
| $G$, $k$ | Team und seine Größe |
| $W_i$, $Z$ | ob $i$ eine unbeliebte Schicht bekommt ($1$ oder $0$), und ihre Summe im Team |
| $R(G)$ | Streuungszahl: Varianz von $Z$ geteilt durch die beim unabhängigen Würfeln |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/faires-schichtlos-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
Hier ist $n$ 12, 24 oder 48 und $k = n/2$; die Zeilensummen von $y$ sind 1, die Spaltensummen $n/4$. Es ist $p_i = \sum_{j\in U} y_{ij}$, $W_i = 1$, wenn $i$ eine Schicht aus $U$ bekommt,
und $Z = \sum_{i\in G} W_i$. Die Streuungszahl ist

$$R(G) = \frac{\operatorname{Var}(Z)}{\sum_{i\in G} p_i\,(1-p_i)}$$

Der Nenner ist die Varianz beim unabhängigen Würfeln (das die Platzzahlen nicht einhält). Ein „Mittel über Teams“ ist hier immer der **Quotient der Mittel**.
Jedes exakte Los ist eine Zufallsverteilung über ganzzahlige Pläne, also eine Mischung davon; dass es zu jeder Tabelle eine gibt, folgt aus der
Ganzzahligkeit des Transportproblems (eine Verallgemeinerung des Satzes von Birkhoff und von Neumann). Verglichen werden Regeln, diese Mischung zu bauen.

**Die vier Regeln.**
- **Feste Regel:** Solange ein Rest bleibt, nimm unter allen vollständigen Plänen, die nur Zuweisungen mit positivem Rest nutzen, den lexikografisch
  kleinsten (Person 1 bekommt die früheste Schichtart, mit der sich alle übrigen noch versorgen lassen, dann Person 2 …); Gewicht = kleinster Rest auf diesem
  Plan; abziehen. Ob sich alle versorgen lassen, prüft die Hall-Bedingung.
- **Größtes Gewicht zuerst:** wie oben, aber der Plan mit der größten Summe der Restanteile; bei Gleichstand der lexikografisch kleinste.
- **Los vorab:** Die Reihenfolge der Personen und **eine** Reihenfolge der Schichtarten gleichverteilt auslosen, dann die feste Regel in diesen Reihenfolgen.
- **Abhängiges Runden:** offene Kanten sind die $y_{ij}$ zwischen 0 und 1. Startknoten gleichverteilt unter den Personen und Schichtarten mit offener
  Kante, dann je Schritt ein Nachbar gleichverteilt, nie direkt zurück, bis sich ein Knoten wiederholt (Gandhi u. a. suchen den Kreis oder einen nicht verlängerbaren
  Weg per Tiefensuche; die Beweise zu P1 bis P3 benutzen die Art der Suche nicht, eigene Lesart). Den Kreis abwechselnd in $A$ und $B$ teilen:

$$\text{auf} = \min\Bigl(\min_{A}(1-y),\ \min_{B} y\Bigr), \qquad \text{ab} = \min\Bigl(\min_{A} y,\ \min_{B}(1-y)\Bigr)$$

Mit Wahrscheinlichkeit $\text{ab}/(\text{auf}+\text{ab})$ steigt $A$ um $\text{auf}$ (B sinkt), sonst sinkt $A$ um $\text{ab}$.

**Was für abhängiges Runden bewiesen ist** (Gandhi, Khuller, Parthasarathy, Srinivasan; bipartiter Graph, ganzzahlige Gradsummen): (P1) jede Chance wird genau
getroffen; (P2) jeder Knoten bekommt in jeder Ziehung genau seine (ganzzahlige) Summe; (P3) negative Korrelation für jede Menge von Kanten **an einem Knoten**.
Daraus folgt bei **einer** unbeliebten Schichtart $R(G) \le 1$ für jedes Team. Für zwei Schichtarten folgt das nicht, nur eine gröbere Grenze (unten).

**Das Mittel steht für jedes exakte Los fest.** Sei $C$ die Kovarianzmatrix der $W_i$. Weil die Chancen exakt sind, ist $C_{ii} = d_i = p_i(1-p_i)$; weil in
jedem Plan jede Schichtart voll ist, ist $\sum_i W_i$ fest, also jede Zeilensumme von $C$ gleich 0. Für ein gleichverteilt gezogenes Team der Größe $k$ ist

$$\frac{\mathbb{E}\bigl[\sum_{i,j\in G} C_{ij}\bigr]}{\mathbb{E}\bigl[\sum_{i\in G} d_i\bigr]} = \frac{n-k}{n-1}$$

(die Diagonale liefert $\tfrac{k}{n}\sum_i d_i$, der Rest $\tfrac{k(k-1)}{n(n-1)}\bigl(0-\sum_i d_i\bigr)$). Sind **alle Personen gleich** und benutzt die Regel
keine Nummern (abhängiges Runden mit ausgelostem Kreis, Los vorab), sind alle $C_{ij}$ außerhalb der Diagonale gleich, und **jedes** Team der Größe $k$ hat genau
diesen Wert. Eine Regel mit Nummern (feste Regel, Größtes Gewicht) kann dagegen einzelne Teams weit darüber und darunter legen. Die Gleichheit hängt auch beim
abhängigen Runden an der **ausgelosten** Kreiswahl: Wählt man stattdessen immer den kleinsten offenen Knoten und Nachbarn (die Zusagen P1 bis P3 gelten
weiter), bekam in einer Messung mit 2 000 Ziehungen das Team 1 bis 24 bei 48 Gleichen und Spät und Nacht R = 0,00 statt 0,51.

**Zwei Schichtarten: $R \le 1$ gilt nicht allgemein, $R \le 6$ beim abhängigen Runden schon.** Auf dem Achterkreis (Experiment 3) gibt es nur zwei Pläne,
die alles erfüllen; das Team der Personen 2 und 4 hat für Spät und Nacht $R = 2$ bei jeder Regel. Die gröbere Grenze ist eine kurze eigene Rechnung (als
scharf ist sie nicht behauptet; ob sie in der Literatur steht, wurde nicht gezielt gesucht). Seien $a, b$ die unbeliebten und $c, d$ die zwei anderen
Schichtarten, $H$ die Teammitglieder mit $p_i \ge 1/2$ und $L$ die übrigen. Nach (P3) ist an einer Schichtart die Varianz der Zahl aus einer Personengruppe
höchstens $\sum y_{ij}(1-y_{ij})$. Die Zahl $Z_L$ der Unbeliebten in $L$ ist die Summe der Zahlen in $a$ und $b$; für $H$ ist $Z_H = |H|$ minus die Zahlen
in $c$ und $d$, weil jede Person eine Schicht hat. Für zwei Chancen $u + v = s \le 1/2$ gilt $u(1-u) + v(1-v) \le s - s^2/2 \le 1{,}5\,s(1-s)$, hier mit
$s = p_i$ in $L$ und $s = 1 - p_i$ in $H$. Mit $\operatorname{Var}(X+Y) \le 2\operatorname{Var}X + 2\operatorname{Var}Y$ folgt für beide Gruppen

$$\operatorname{Var}(Z_L) \le 3\sum_{i\in L} p_i(1-p_i), \qquad \operatorname{Var}(Z_H) \le 3\sum_{i\in H} p_i(1-p_i)$$

und wegen $Z = Z_H + Z_L$, noch einmal mit derselben Ungleichung,

$$\operatorname{Var}(Z) \le 6\sum_{i\in G} p_i(1-p_i), \qquad \text{also } R(G) \le 6.$$

Das braucht exakte Chancen, eine Schicht je Person und die negative Korrelation an den Schichtarten. Für die anderen Regeln der Seite folgt daraus nichts:
Die feste Regel kommt bei 48 Gleichen, Spät und Nacht und dem Team 1 bis 24, das sie zuerst abarbeitet, auf $R = 24$, „Los vorab“ in der gespeicherten Reihe
von Experiment 4 bei $n = 96$ auf 6,89 (Stichprobe). Bei
Spannbäumen ist die Lage anders: Chekuri, Vondrák und Zenklusen beweisen für Swap- und Pipage-Runden auf Matroiden die negative Korrelation für jede
Teilmenge; für das bipartite Runden nur an einem Knoten.

**Reiter (anderes Modell).** Ein Platz, $m$ Anfragende, Anfrage $i$ kommt unabhängig mit bekannter Wahrscheinlichkeit $x_i$, $\sum_i x_i \le 1$. Gemessen wird
$q_i = \Pr[i \text{ bedient} \mid i \text{ fragt an}]$. Weil nur vergeben wird, wenn jemand anfragt, ist $\sum_i x_i q_i$ höchstens
$1-\prod_i (1-x_i)$, also der gleiche Anteil für alle höchstens

$$c^{*} = \frac{1-\prod_i (1-x_i)}{\sum_i x_i}$$

Die Regel von Feige und Vondrák erreicht genau $c^{*}$: Hat nur $k$ angefragt, bekommt $k$ den Platz; haben mehrere angefragt (Menge $A$), bekommt $k \in A$ ihn
mit Wahrscheinlichkeit

$$\frac{1}{\sum_i x_i}\Bigl(\sum_{i\in A\setminus\{k\}} \frac{x_i}{|A|-1} + \sum_{i\notin A} \frac{x_i}{|A|}\Bigr)$$

Die übrigen Regeln des Reiters losen unter den Anfragenden mit Gewicht 1, $1-x_i$ bzw. $1/x_i$ oder nehmen die erste Anfrage in fester Vorrangfolge. Bei
voller Abstimmung (Sie ziehen selbst) bekommt jede Person genau $x_i$. Wer nacheinander entscheiden muss, erreicht anderes: Kommt jede Anfrage zu zufälliger
Zeit $t$ und wird mit Wahrscheinlichkeit $e^{-t x_i}$ angenommen, hat jede den Anteil $(1-e^{-\sum x})/\sum x$ (kurze eigene Rechnung; diese Regel steht nicht im Reiter).
Verwandte Frage mit Werten statt Anteilen: die Demo [Sekretärproblem](https://sebastianhanisch-sekretaerproblem-demo.streamlit.app/).

**Quellen** (gelesen an den genannten Stellen, Beweise nicht nachgeprüft): Gandhi, Khuller, Parthasarathy, Srinivasan,
[Dependent Rounding and its Applications to Approximation Algorithms](https://www.cs.umd.edu/~srin/PDF/2006/depround-jou.pdf), Einleitung (P1 bis P3) und
Abschnitt 2.1 (Verfahren). Chekuri, Vondrák, Zenklusen, [Dependent Randomized Rounding for Matroid Polytopes](https://arxiv.org/abs/0909.4348), Satz 1.1 und
die Bemerkung nach Korollar 1.2. Karlin, Klein, Oveis Gharan, [A (Slightly) Improved Approximation Algorithm for Metric TSP](https://arxiv.org/abs/2007.01409),
Satz 1.1, Abschnitt 1.1 und Anfang von 2.4 (dort: gewichtsuniforme Spannbaumverteilungen sind stark Rayleigh, solche Verteilungen sind negativ assoziiert).
Borcea, Brändén, Liggett, [Negative Dependence and the Geometry of Polynomials](https://arxiv.org/abs/0707.2340), Satz 4.9 (stark Rayleigh folgt CNA+, also auch negative Assoziation). Feige, Vondrák,
[The Submodular Welfare Problem with Demand Queries](https://theoryofcomputing.org/articles/v006a011/v006a011.pdf), Abschnitt 1.2 (Regel und Lemma 1.5).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
