"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import flo_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)",
                      separators=", ")
    return lock_axes(fig)


def build_chances(promised, got, band, team, exact: bool):
    """Zugesagte Chance je Person auf eine unbeliebte Schicht (Balken, Team farbig); Punkte: exakt nachgerechnet oder Häufigkeit mit 95-%-Band."""
    n = len(promised)
    members = set(team)
    xs = list(range(1, n + 1))
    colors = [C.COLOR_TEAM if i in members else C.COLOR_OTHER for i in range(n)]
    fig = go.Figure(go.Bar(x=xs, y=[100 * v for v in promised], marker_color=colors, name="zugesagt (Team farbig)",
                           hovertemplate="Person %{x}: zugesagt %{y:.1f} %<extra></extra>"))
    name = "aus der Zerlegung nachgerechnet" if exact else "Häufigkeit in den Ziehungen (95 %, punktweise)"
    marker = go.Scatter(x=xs, y=[100 * v for v in got], mode="markers", name=name, marker=dict(color="#111111", size=5),
                        hovertemplate="Person %{x}: %{y:.1f} %<extra></extra>")
    if not exact:
        marker.error_y = dict(type="data", array=[100 * v for v in band], thickness=1, width=0, color="#555555")
    fig.add_trace(marker)
    fig.update_yaxes(title_text="Chance auf unbeliebt (%)", range=[0, 105])
    fig.update_xaxes(title_text="Person (Nummer)")
    return _base(fig)


def build_team_distribution(dist, independent, mu: float):
    """Verteilung der Teamzahl Z (Balken) mit Erwartungswert und dem Umriss des unabhängigen Würfelns."""
    k = len(dist) - 1
    xs = list(range(k + 1))
    fig = go.Figure(go.Bar(x=xs, y=[100 * v for v in dist], marker_color=C.COLOR_RULE, name="dieses Los",
                           hovertemplate="%{x} unbeliebte Schichten: %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[100 * v for v in independent], mode="lines", line=dict(color=C.COLOR_INDEP, width=2, shape="hvh"),
                             name="unabhängig gewürfelt (hält die Plätze nicht ein)", hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.add_vline(x=mu, line=dict(color=C.COLOR_MEAN, width=2, dash="dash"), annotation_text="Erwartung", annotation_position="top")
    fig.update_xaxes(title_text="unbeliebte Schichten im Team", range=[-0.6, k + 0.6])
    fig.update_yaxes(title_text="Wahrscheinlichkeit (%)", rangemode="tozero")
    return _base(fig)


def cloud_axis_limit(cloud, cloud_dr, mean: float) -> float:
    values = np.concatenate([cloud[~np.isnan(cloud)], cloud_dr[~np.isnan(cloud_dr)]])
    top = float(values.max()) if len(values) else 1.0
    return max(1.5, 1.1 * max(top, mean))


def build_cloud(cloud, cloud_dr, rule_label: str, marks, mean: float):
    """Histogramm der Streuungszahl über die Zufallsteams: gewählte Regel gegen abhängiges Runden; Marken für bestimmte Teams.

    marks: [(Name, R, Farbe, Strichart)]. Marken rechts außerhalb des Bildes werden als Text am rechten Rand genannt."""
    limit = cloud_axis_limit(cloud, cloud_dr, mean)
    size = limit / 80
    fig = go.Figure()
    for values, name, color in ((cloud, rule_label, C.COLOR_RULE), (cloud_dr, "abhängig runden", C.COLOR_DR)):
        v = values[~np.isnan(values)]
        fig.add_trace(go.Histogram(x=v.tolist(), xbins=dict(start=0, end=limit + size, size=size), name=name, marker_color=color, opacity=0.65,
                                   histnorm="percent", hovertemplate="R ≈ %{x}: %{y:.1f} % der Teams<extra></extra>"))
    outside = []
    for name, value, color, dash in marks:
        if value is None or np.isnan(value):
            continue
        if value > limit:
            outside.append(f"{name}: R = {value:.2f}".replace(".", ","))
            continue
        fig.add_trace(go.Scatter(x=[value, value], y=[0, 1], yaxis="y2", mode="lines", line=dict(color=color, width=2, dash=dash), name=name,
                                 hovertemplate=f"{name}: R = %{{x:.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[mean, mean], y=[0, 1], yaxis="y2", mode="lines", line=dict(color=C.COLOR_MEAN, width=2, dash="dot"),
                             name="Teammittel (n−k)/(n−1)", hovertemplate="Teammittel: %{x:.3f}<extra></extra>"))
    if outside:
        fig.add_annotation(xref="paper", yref="paper", x=1, y=1.08, showarrow=False, xanchor="right", text="rechts außerhalb: " + "; ".join(outside))
    fig.update_layout(barmode="overlay", yaxis2=dict(overlaying="y", range=[0, 1], visible=False, fixedrange=True))
    fig.update_xaxes(title_text="Streuungszahl R eines Teams", range=[0, limit])
    fig.update_yaxes(title_text="Anteil der Zufallsteams (%)")
    return _base(fig, 380)


def build_plan_grid(plan, team, U):
    """Ein gezogener Plan: eine Spalte je Person, eine Zeile je Schichtart; unbeliebte Zuweisungen des Teams farbig."""
    n = len(plan)
    members = set(team)
    fig = go.Figure()
    groups = {
        "Team, unbeliebt": (C.COLOR_TEAM, [i for i in range(n) if i in members and plan[i] in U]),
        "Team, beliebt": ("#E8B7A3", [i for i in range(n) if i in members and plan[i] not in U]),
        "übrige": ("#9aa5b1", [i for i in range(n) if i not in members]),
    }
    for name, (color, idx) in groups.items():
        if idx:
            fig.add_trace(go.Scatter(x=[i + 1 for i in idx], y=[C.SHIFTS[plan[i]] for i in idx], mode="markers", name=name,
                                     marker=dict(color=color, size=9, symbol="square"), hovertemplate="Person %{x}: %{y}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(C.SHIFTS)[::-1])
    fig.update_xaxes(title_text="Person (Nummer)", range=[0.2, n + 0.8])
    return _base(fig, 240)


def build_curve(points: dict, team: str, live=None):
    """R über n für „Los vorab“ und abhängiges Runden (gespeicherte Reihe), optional ein live gerechneter Punkt."""
    ns = sorted(int(k) for k in points)
    labels = [str(n) for n in ns]
    fig = go.Figure()
    for rule, name, color in (("vorab", "Los vorab", C.COLOR_TEAM), ("dr", "abhängig runden", C.COLOR_DR)):
        values = [points[str(n)][rule][team]["value"] for n in ns]
        errors = [2 * points[str(n)][rule][team]["se"] for n in ns]
        symbols = ["diamond" if rule == "vorab" and points[str(n)][rule][team]["se"] == 0 else "circle" for n in ns]
        fig.add_trace(go.Scatter(x=labels, y=values, mode="lines+markers", name=name, line=dict(color=color, width=2),
                                 marker=dict(symbol=symbols, size=9), error_y=dict(type="data", array=errors, thickness=1, width=3),
                                 hovertemplate="n = %{x}: R = %{y:.2f}<extra></extra>"))
    if live:
        fig.add_trace(go.Scatter(x=[str(live["n"])] * 2, y=[live["vorab"], live["dr"]], mode="markers", name="live gerechnet (aktueller Zufalls-Seed)",
                                 marker=dict(color="#111111", symbol="x", size=11), hovertemplate="n = %{x}: R = %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=C.COLOR_MEAN, width=1, dash="dash"), annotation_text="unabhängig gewürfelt: 1")
    fig.update_xaxes(title_text="Belegschaft n (nicht maßstäblich)", type="category", categoryorder="array", categoryarray=labels)
    fig.update_yaxes(title_text="Streuungszahl R", rangemode="tozero")
    return _base(fig)


def build_contention(x, shares, cstar: float):
    """Anteil je Anfrage (bedient, wenn angefragt) mit der Linie c* und der Marke 1."""
    labels = [f"A{i + 1} ({str(round(v, 3)).replace('.', ',')})" for i, v in enumerate(x)]
    fig = go.Figure(go.Bar(x=labels, y=[float(s) for s in shares], marker_color=C.COLOR_RULE, name="bedient, wenn angefragt",
                           hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=float(cstar), line=dict(color=C.COLOR_TEAM, width=2, dash="dash"),
                  annotation_text=f"c* = {float(cstar):.3f}".replace(".", ","), annotation_position="bottom right")
    fig.add_hline(y=1, line=dict(color=C.COLOR_MEAN, width=1, dash="dot"), annotation_text="1 (gemeinsam ziehen)", annotation_position="top left")
    fig.update_xaxes(title_text="Anfragende (in Klammern: x)")
    fig.update_yaxes(title_text="Anteil q", range=[0, 1.12])
    return _base(fig, 340)
