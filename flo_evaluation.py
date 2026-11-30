"""Auswertung und Verdikte. Jedes Verdikt ist eine reine Funktion (Art, Text); die App ruft getattr(st, Art)(Text).

`Settings` sind die Regler der Seitenleiste. `build_lot` (ohne Team und ohne unbeliebte Schichtarten) und `analyse` (ohne Team) sind getrennt, damit die
App die teuren Ziehungen zwischenspeichern kann."""

from dataclasses import dataclass

import numpy as np

import flo_algorithm as A
import flo_constants as C
import flo_contention as CR
import flo_rounding as DR
import flo_scenario as S
import flo_stats as ST


@dataclass(frozen=True)
class Settings:
    familie: str = "gleich"
    nummerierung: str = "art"
    n: int = C.DEFAULT_N
    unbeliebt: str = "spaet_nacht"
    regel: str = "fest"
    team: str = "erste"
    seed: int = C.DEFAULT_SEED


def de(value, digits=2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{value:.{digits}f}".replace(".", ",")


def de_int(value) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrennung."""
    return f"{value:,}".replace(",", " ")


def pct(value, digits=1) -> str:
    return de(100 * value, digits) + " %"


def mean_ratio(n: int, k: int) -> float:
    """Quotient der Mittel über alle Teams der Größe k: (n - k) / (n - 1), bei jedem exakten Los."""
    return (n - k) / (n - 1)


def roster_for(settings: Settings) -> S.Roster:
    return S.make_roster(settings.familie, settings.n, settings.nummerierung, settings.seed)


def build_lot(settings: Settings, rule: str) -> ST.Lottery:
    return ST.build_lottery(roster_for(settings), rule, settings.seed, draws=C.DR_DRAWS, runs=C.VORAB_RUNS)


def same_decompositions(roster) -> bool:
    """Bauen „Feste Regel“ und „Größtes Gewicht zuerst“ dieselben Pläne mit denselben Gewichten?"""
    return sorted(A.parts_fest(roster.Y, roster.D)) == sorted(A.parts_gewicht(roster.Y, roster.D))


@dataclass(frozen=True)
class TeamView:
    """Streuung eines Teams, wie sie angezeigt wird: bei gleichen Personen und nummernblinder Regel exakt (n - k)/(n - 1), sonst aus dem Los."""
    team: tuple[int, ...]
    stat: ST.TeamStat
    ratio: float
    se: float
    kind: str                 # "gleichbehandlung", "exakt" oder "stichprobe"

    @property
    def size(self) -> int:
        return len(self.team)


@dataclass(frozen=True)
class RuleResult:
    """Alles, was zu einer Regel berechnet wird (ohne das gewählte Team)."""
    rule: str
    roster: S.Roster
    U: tuple[int, ...]
    lot: ST.Lottery
    equal_blind: bool                 # alle Personen gleich und die Regel nummernblind
    cloud: np.ndarray                 # R der Zufallsteams
    worst: TeamView | None            # schlechteste gefundene Gruppe (gemessen auf der zweiten Hälfte)
    first: TeamView
    second: TeamView


def view_team(roster, U, lot, W, team, equal_blind: bool, rows_mask=None) -> TeamView:
    P = ST.promised_units(roster, U)
    stat = ST.team_stat(W, lot, P, roster.D, team, rows_mask)
    if stat.fixed:
        return TeamView(tuple(team), stat, float("nan"), 0.0, "exakt" if lot.exact else "stichprobe")
    if equal_blind:
        return TeamView(tuple(team), stat, mean_ratio(roster.n, len(team)), 0.0, "gleichbehandlung")
    return TeamView(tuple(team), stat, stat.ratio, stat.se, "exakt" if lot.exact else "stichprobe")


def find_worst(roster, U, lot, W, seed: int):
    """Vertauschsuche: bei Stichproben auf der ersten Hälfte suchen (die Messung nimmt die zweite)."""
    P = ST.promised_units(roster, U)
    mask = None if lot.exact else ST.half_masks(lot)[0]
    Cov, _ = ST.covariance_units(W, lot, P, roster.D, mask)
    return ST.worst_group(Cov, ST.base_units(P, roster.D), ST.search_starts(roster.n, seed, C.SEARCH_STARTS))


def analyse_rule(settings: Settings, rule: str, lot: ST.Lottery | None = None) -> RuleResult:
    roster = roster_for(settings)
    U = C.UNPOPULAR[settings.unbeliebt]
    lot = lot if lot is not None else build_lot(settings, rule)
    W = ST.unpopular_matrix(lot, U)
    P = ST.promised_units(roster, U)
    equal_blind = roster.all_equal and rule in ST.NUMBER_BLIND_RULES
    Cov, weight = ST.covariance_units(W, lot, P, roster.D)
    members = ST.random_team_members(roster.n, C.CLOUD_TEAMS, settings.seed)
    base = ST.base_units(P, roster.D)
    cloud = ST.ratios_many(Cov, weight, members, base)
    if equal_blind:
        cloud = np.where(np.isnan(cloud), np.nan, mean_ratio(roster.n, roster.n // 2))
    group = find_worst(roster, U, lot, W, settings.seed)
    held = None if lot.exact else ST.half_masks(lot)[1]
    worst = view_team(roster, U, lot, W, group, equal_blind, held) if group is not None else None
    first = view_team(roster, U, lot, W, S.team_first(roster.n), equal_blind)
    second = view_team(roster, U, lot, W, S.team_every_second(roster.n), equal_blind)
    return RuleResult(rule, roster, U, lot, equal_blind, cloud, worst, first, second)


def team_view_for(result: RuleResult, choice: str, seed: int) -> TeamView:
    """Die Teamwahl der Seitenleiste für eine Regel (bei „schlechteste gefundene“ die gefundene Gruppe der Regel)."""
    n = result.roster.n
    if choice == "erste":
        return result.first
    if choice == "zweite":
        return result.second
    if choice == "schlecht" and result.worst is not None:
        return result.worst
    team = S.team_random(n, seed) if choice == "zufall" else S.team_first(n)
    W = ST.unpopular_matrix(result.lot, result.U)
    return view_team(result.roster, result.U, result.lot, W, team, result.equal_blind)


def cloud_numbers(cloud: np.ndarray) -> tuple[float, float, float]:
    """(Median, 95-%-Wert, größter) der Zufallsteams mit definierter Streuungszahl."""
    values = cloud[~np.isnan(cloud)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(values)), float(np.quantile(values, 0.95)), float(values.max())


def count_above(cloud: np.ndarray, value: float) -> int:
    """Zufallsteams mit größerer Streuungszahl als `value` (ohne die Rundung letzter Stellen)."""
    return int(np.sum(cloud[~np.isnan(cloud)] > value + 1e-9))


def team_names(view: TeamView, limit=24) -> str:
    """Personennummern eines Teams als Text (1-basiert), zusammenhängende Blöcke als „1–12“."""
    nums = [i + 1 for i in view.team]
    blocks, start = [], None
    for k, v in enumerate(nums):
        if start is None:
            start = v
        if k + 1 == len(nums) or nums[k + 1] != v + 1:
            blocks.append(str(start) if start == v else f"{start}–{v}")
            start = None
    return ", ".join(blocks[:limit]) + (" …" if len(blocks) > limit else "")


def ratio_text(view: TeamView) -> str:
    """R mit Herkunft: exakt, aus Gleichbehandlung oder Stichprobe mit Standardfehler."""
    if view.stat.fixed:
        return "ohne Wert (die Teamzahl steht vorab fest)"
    if view.kind == "gleichbehandlung":
        return f"{de(view.ratio, 3)} (exakt, aus der Gleichbehandlung)"
    if view.kind == "exakt":
        return f"{de(view.ratio, 2)} (exakt)"
    return f"{de(view.ratio, 2)} ± {de(view.se, 2)} (Standardfehler)"


def expected_in_independent(view: TeamView) -> float:
    return view.stat.base_units / view.stat.D ** 2


# --- Experiment 1: Gleiche Balken, anderes Team -------------------------------------------------------------------------------------------------

def verdict_balance(view: TeamView, n: int) -> tuple[str, str]:
    s = view.stat
    if s.fixed:
        return "info", "Für dieses Team steht die Zahl vorab fest: Jede Chance im Team ist 0 oder 100 %."
    if view.kind == "exakt" and s.zero_variance:
        return "success", f"In jedem Plan dieses Loses bekommt das Team genau {de(s.mu, 2)} unbeliebte Schichten (exakt)."
    if view.kind == "exakt" and s.support == (0, s.size):
        return "warning", (f"Alles oder nichts: Mit {pct(s.dist[s.size])} hat das ganze Team eine unbeliebte Schicht, sonst niemand aus dem Team. "
                           "Jede Person hat trotzdem genau ihre Chance.")
    estimate = "" if view.kind != "stichprobe" else f" (Stichprobe, Standardfehler {de(view.se, 2)})"
    if view.ratio - 2 * view.se > 1:
        return "warning", f"Die Teamzahl hat die {de(view.ratio, 2)}-fache Varianz des unabhängigen Würfelns{estimate}."
    if view.ratio + 2 * view.se < 1:
        if view.kind == "stichprobe" and s.zero_variance:
            return "success", "Ruhiger als unabhängiges Würfeln: In allen Ziehungen genau der Erwartungswert (aus Stichproben, nicht bewiesen)."
        return "success", f"Ruhiger als unabhängiges Würfeln: das {de(view.ratio, 2)}-Fache der Varianz{estimate}."
    if view.kind == "exakt" and s.equals_independent:
        return "info", "Genau wie beim unabhängigen Würfeln: R = 1 (in ganzen Zahlen)."
    return "info", f"Vom unabhängigen Würfeln nicht trennbar: R = {de(view.ratio, 2)} ± {de(view.se, 2)} (2 Standardfehler)."


# --- Experiment 2: Welches Team? --------------------------------------------------------------------------------------------------------------

def stands_out(view: TeamView, choice: str, rule: str, equal_blind: bool, cloud: np.ndarray) -> bool:
    """Ein Nummern-Team einer Zerlegungsregel streut stärker als alle Zufallsteams."""
    values = cloud[~np.isnan(cloud)]
    return bool(not view.stat.fixed and not equal_blind and rule in ST.EXACT_RULES and choice in ("erste", "zweite") and len(values)
                and view.ratio > values.max() + 1e-9)


def renumbered_ratios(roster, U, rule: str, team, seed: int, runs: int = C.NUMBERING_RUNS) -> tuple[float, ...]:
    """R derselben Personen, wenn eine Zerlegungsregel sie in `runs` ausgelosten anderen Nummerierungen sieht (bei „Größtes Gewicht“ wirkt die
    Nummerierung nur über die Gleichstände)."""
    builder = {"fest": A.parts_fest, "gewicht": A.parts_gewicht}[rule]
    rng = S.stream(S.TAG_NUMBERING, seed, roster.n)
    P = ST.promised_units(roster, U)
    out = []
    for _ in range(runs):
        order = list(range(roster.n))
        rng.shuffle(order)
        lot = ST.lottery_from_parts(rule, builder(roster.Y, roster.D, order), roster.D)
        out.append(ST.team_stat(ST.unpopular_matrix(lot, U), lot, P, roster.D, team).ratio)
    return tuple(out)


def is_one_type(roster, team) -> bool:
    """Das Team besteht genau aus allen Personen mit derselben Zeile zugesagter Chancen."""
    rows = {roster.Y[i] for i in team}
    return len(rows) == 1 and sum(row in rows for row in roster.Y) == len(team)


def numbering_sentence(ratio: float, renumbered, one_type: bool) -> str:
    """Was die Nachrechnung in anderen Nummerierungen zeigt (ohne Nachrechnung: kein Satz)."""
    if not renumbered:
        return ""
    intro = " Das Team ist genau eine Personenart." if one_type else ""
    runs = f"{len(renumbered)} ausgelosten anderen Nummerierungen"
    if all(abs(v - ratio) <= 1e-9 for v in renumbered):
        return f"{intro} Dieselben Personen behalten in {runs} R = {de(ratio, 2)}."
    values = sorted(renumbered)
    return (f"{intro} Der Wert ändert sich mit der Nummerierung: Dieselben Personen kommen in {runs} auf R = {de(values[0], 2)} bis "
            f"{de(values[-1], 2)} (Median {de(float(np.median(values)), 2)}).")


def verdict_which_team(view: TeamView, choice: str, rule: str, equal_blind: bool, cloud: np.ndarray, n: int, renumbered=(),
                       one_type: bool = False) -> tuple[str, str]:
    s = view.stat
    if s.fixed:
        return verdict_balance(view, n)
    k = s.size
    mean = mean_ratio(n, k)
    if choice == "schlecht":
        halves = (" Bei Stichproben wird auf der ersten Hälfte gesucht und auf der zweiten gemessen; der Wert kann darum unter dem anderer angezeigter "
                  "Teams liegen.") if view.kind == "stichprobe" else ""
        return "info", (f"Gesucht, nicht gezogen: Die Vertauschsuche findet für diese Regel ein Team mit R = {de(view.ratio, 2)}. "
                        f"Sie garantiert nicht, das schlimmste Team gefunden zu haben.{halves}")
    if equal_blind:
        return "info", f"Hier folgt es aus der Gleichbehandlung: Jedes Team dieser Größe hat genau (n−k)/(n−1) = {de(mean, 3)}."
    values = cloud[~np.isnan(cloud)]
    higher = count_above(cloud, view.ratio)
    if stands_out(view, choice, rule, equal_blind, cloud):
        return "warning", f"Keines der {de_int(len(values))} Zufallsteams streut so stark." + numbering_sentence(view.ratio, renumbered, one_type)
    if view.kind == "exakt" and s.num * (n - 1) == s.weight * s.base_units * (n - k):
        return "info", f"Genau im Teammittel (n−k)/(n−1) = {de(mean, 3)}."
    if view.ratio - 2 * view.se > mean:
        return "warning", (f"Breiter als das Teammittel {de(mean, 2)}: R = {de(view.ratio, 2)}; {de_int(higher)} der {de_int(len(values))} "
                           "Zufallsteams liegen noch höher.")
    if view.ratio + 2 * view.se < mean:
        return "success", f"Für dieses Team ist die Regel ruhiger als im Mittel über alle Teams dieser Größe: R = {de(view.ratio, 2)} gegen {de(mean, 2)}."
    return "info", f"Vom Teammittel nicht trennbar: R = {de(view.ratio, 2)} ± {de(view.se, 2)} gegen {de(mean, 2)} (2 Standardfehler)."


def extra_lines(rule: str, view: TeamView, view_dr: TeamView, cloud: np.ndarray, cloud_dr: np.ndarray) -> list[str]:
    """Zusatzzeilen nur bei den exakten Regeln (bei Stichprobenregeln fielen sie nach Zufall)."""
    lines = []
    if rule not in ST.EXACT_RULES or view.stat.fixed or view_dr.stat.fixed:
        return lines
    if view_dr.ratio - view.ratio > 2 * view_dr.se + 1e-9:
        band = f" ± {de(view_dr.se, 2)}" if view_dr.se else ""
        lines.append(f"Für dieses Team ist diese Regel ruhiger als abhängiges Runden: R = {de(view.ratio, 2)} gegen {de(view_dr.ratio, 2)}{band}.")
    med, p95, _ = cloud_numbers(cloud)
    med_dr, p95_dr, _ = cloud_numbers(cloud_dr)
    if med < med_dr - 0.05:
        text = f"Für das mittlere Zufallsteam (Median) ist diese Regel ruhiger: {de(med, 2)} gegen {de(med_dr, 2)} beim abhängigen Runden."
        if p95 > p95_dr:
            text += f" Breiter ist sie bei den Teams am oberen Rand (95-%-Wert {de(p95, 2)} gegen {de(p95_dr, 2)})."
        lines.append(text)
    return lines


def fixed_sentence_teams(rule: str, n: int, two_shifts: bool = True) -> str:
    k = n // 2
    text = (f"Gemittelt über alle Teams dieser Größe (Quotient der Mittel) ist die Zahl bei jedem exakten Los (n−k)/(n−1) = {de(mean_ratio(n, k), 3)}. "
            "Wie sich das auf die einzelnen Teams verteilt, bestimmt die Regel.")
    if rule in ST.EXACT_RULES and two_shifts:   # der Zusatz handelt von der Wahl zweier Schichtarten; bei nur einer wäre er verwirrend
        text += (" Welche Teams es trifft, hängt auch daran, welche zwei Schichtarten unbeliebt sind. Bei 48 Gleichen und der festen Regel bekommt das "
                 "Team 1 bis 24 bei Spät und Nacht alles oder nichts, bei Früh und Nacht immer genau 12.")
    return text


# --- Experiment 3: Wo es eine Zusage gibt -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    label: str
    ratio: float
    se: float


def candidates_for(result: RuleResult, selected: TeamView) -> list[Candidate]:
    """Teams, an denen Experiment 3 misst: die gefundene, die zwei Nummern-Teams und das gewählte."""
    out = []
    pairs = [("schlechteste gefundene", result.worst), ("Nummern 1 bis n/2", result.first), ("jede zweite Nummer", result.second), ("gewähltes Team", selected)]
    for label, view in pairs:
        if view is not None and not view.stat.fixed:
            out.append(Candidate(label, view.ratio, view.se))
    return out


def verdict_guarantee(one_shift: bool, rule: str, equal_blind: bool, candidates: list[Candidate], n: int) -> tuple[str, str]:
    if not candidates:
        return "info", "Hier stehen die Teamzahlen vorab fest: Jede Chance auf eine unbeliebte Schicht ist 0 oder 100 %."
    worst = max(candidates, key=lambda c: c.ratio)
    label = candidates[0]
    k = n // 2
    if rule == "dr":                                              # die bewiesene Grenze des abhängigen Rundens als Fehleralarm
        limit = 1 if one_shift else C.TWO_SHIFT_BOUND
        over = [c for c in candidates if c.ratio - 4 * c.se > limit + 1e-9]
        if over:
            bad = max(over, key=lambda c: c.ratio)
            return "error", (f"Widerspruch zur bewiesenen Grenze: R = {de(bad.ratio, 2)} ± {de(bad.se, 2)} bei {bad.label} liegt mehr als 4 Standardfehler "
                             f"über {limit}. Das deutet auf einen Fehler in der Rechnung.")
    if one_shift and rule == "dr":
        return "success", ("Bewiesen: Bei einer Schichtart hat bei abhängigem Runden kein Team eine größere Varianz als beim unabhängigen Würfeln. "
                           f"Schätzung ({label.label}): {de(label.ratio, 2)} ± {de(label.se, 2)}.")
    if equal_blind:
        return "success", (f"Hier folgt es aus der Gleichbehandlung: Jedes Team der Größe {k} hat genau (n−k)/(n−1) = {de(mean_ratio(n, k), 3)}, "
                           "also unter 1.")
    found = [c for c in candidates if c.ratio - 2 * c.se > 1 + 1e-9]
    shown = ""
    if found:
        worst = max(found, key=lambda c: c.ratio)
        shown = f"R = {de(worst.ratio, 2)}" + (f" ± {de(worst.se, 2)}" if worst.se else "") + f" ({worst.label})"
    if one_shift:
        if found:
            return "warning", f"Diese Regel hält die Grenze nicht: {shown}."
        return "info", "Unter den geprüften Teams keines klar über 1 gefunden; bewiesen ist für diese Regel nichts."
    if rule == "dr":
        proven = (f"Bewiesen ist beim abhängigen Runden mit zwei Schichtarten nur die gröbere Grenze R ≤ {C.TWO_SHIFT_BOUND} (📐); "
                  "R ≤ 1 gilt nicht allgemein.")
        if found:
            return "warning", f"{proven} Hier gefunden: {shown}."
        return "info", f"{proven} Unter den geprüften Teams hier keines klar über 1 gefunden."
    if found:
        return "warning", f"Für diese Regel gibt es hier keine Zusage R ≤ 1. Gefunden: {shown}."
    return "info", "Für diese Regel ist hier keine Zusage R ≤ 1 bewiesen; unter den geprüften Teams keines klar über 1 gefunden."


@dataclass(frozen=True)
class ExampleResult:
    roster: S.Roster
    team: tuple[int, ...]
    plans: list                 # (Plan, {Regel: Wahrscheinlichkeit})
    ratios: dict                # {Regel: R des Teams}
    mean_z: float
    support: tuple              # mögliche Werte der Teamzahl über alle Pläne


def _exact_distribution(roster, rule):
    """Exakte Planverteilung auf den kleinen Beispielen: Zerlegungen, alle 24 x 24 Auslosungen bzw. der Entscheidungsbaum von dr."""
    from fractions import Fraction
    from itertools import permutations

    Y, D = roster.Y, roster.D
    if rule == "dr":
        return DR.dr_exact(Y, D)
    if rule in ("fest", "gewicht"):
        parts = A.parts_fest(Y, D) if rule == "fest" else A.parts_gewicht(Y, D)
        out = {}
        for w, a in parts:
            out[a] = out.get(a, 0) + Fraction(w, D)
        return out
    out, count = {}, 0
    for order in permutations(range(roster.n)):
        for shifts in permutations(range(4)):
            count += 1
            for w, a in A.parts_fest(Y, D, order, shifts):
                out[a] = out.get(a, 0) + Fraction(w, D)
    return {a: p / count for a, p in out.items()}


EXAMPLES = {"vierer": (S.two_four_cycles, (0, 2)), "achter": (S.eight_cycle, (1, 3))}
EXAMPLE_U = (2, 3)


def example_result(view: str) -> ExampleResult:
    """Alle Pläne der zwei kleinsten Beispiele mit Wahrscheinlichkeit je Regel und die Streuungszahl des Beispiel-Teams (unbeliebt Spät und Nacht)."""
    from fractions import Fraction

    maker, team = EXAMPLES[view]
    roster = maker()
    U = EXAMPLE_U
    dists = {rule: _exact_distribution(roster, rule) for rule in C.RULES}
    plans = sorted({a for d in dists.values() for a in d})
    ratios, values = {}, set()
    p = [Fraction(sum(roster.Y[i][j] for j in U), roster.D) for i in range(roster.n)]
    mu = sum(p[i] for i in team)
    base = sum(p[i] * (1 - p[i]) for i in team)
    for rule, dist in dists.items():
        var = sum(q * (sum(1 for i in team if a[i] in U) - mu) ** 2 for a, q in dist.items())
        ratios[rule] = var / base
    for a in plans:
        values.add(sum(1 for i in team if a[i] in U))
    return ExampleResult(roster, team, [(a, {rule: dists[rule].get(a, 0) for rule in C.RULES}) for a in plans], ratios, float(mu), tuple(sorted(values)))


def verdict_example(view: str, ex: ExampleResult) -> tuple[str, str]:
    team = ", ".join(str(i + 1) for i in ex.team)
    if view == "achter":
        r = float(ex.ratios["dr"])
        return "warning", (f"Nur zwei Pläne erfüllen alles, also ist jedes exakte Los dasselbe, auch das abhängige Runden. Team {{{team}}}: R = {de(r, 0)}. "
                           f"Zugesagt ist im Mittel {de(ex.mean_z, 0)} unbeliebte Schicht, aber in keinem Plan bekommt das Team genau {de(ex.mean_z, 0)}. "
                           "Zwei gegenüberliegende Zuweisungen eines Viererkreises kommen, wenn er wie in den Beispielen für sich steht (abgeschlossen), "
                           "bei jedem exakten Los gemeinsam; in einem größeren Träger gilt das nicht.")
    return "info", (f"In jedem der zwei getrennten (abgeschlossenen) Viererkreise kommen die gegenüberliegenden Zuweisungen bei jedem exakten Los gemeinsam; "
                    f"ob beide Kreise gemeinsam oder getrennt gewürfelt werden, legt die Regel fest. Team {{{team}}}: R = {de(float(ex.ratios['fest']), 0)} "
                    f"bei der festen Regel, {de(float(ex.ratios['dr']), 0)} beim abhängigen Runden.")


# --- Experiment 4: Los vorab ------------------------------------------------------------------------------------------------------------------

def verdict_vorab(family: str, team: str, n: int, ratio: float, se: float) -> tuple[str, str]:
    if family == "gleich":
        return "success", (f"Vorab ausgelost sind Gleiche gleich gestellt: Jedes Team der Größe {n // 2} hat genau (n−k)/(n−1) = "
                           f"{de(mean_ratio(n, n // 2), 3)}. Hier genügt das Los vorab.")
    band = f" ± {de(se, 2)}" if se else " (exakt)"
    if team == "erste" and ratio - 2 * se > 1:
        return "warning", (f"Das Los vorab stellt gleiche Personen gleich, nicht jedes Team: R = {de(ratio, 2)}{band}; in der gemessenen Reihe wächst "
                           "der Wert mit n.")
    if ratio - 2 * se > 1:
        return "warning", f"Für dieses Team liegt „Los vorab“ über dem unabhängigen Würfeln: R = {de(ratio, 2)}{band}."
    return "info", f"Für dieses Team liegt „Los vorab“ nicht klar über dem unabhängigen Würfeln: R = {de(ratio, 2)}{band}."


def verdict_vorab_dr(family: str, n: int, ratio: float, se: float) -> tuple[str, str]:
    if family == "gleich":
        return "info", f"Abhängiges Runden hier: genau (n−k)/(n−1) = {de(mean_ratio(n, n // 2), 3)} (Gleichbehandlung)."
    return "info", (f"Abhängiges Runden hier: R = {de(ratio, 2)} ± {de(se, 2)} (gemessen; bewiesen ist bei zwei Schichtarten nur R ≤ "
                    f"{C.TWO_SHIFT_BOUND}, nicht R ≤ 1).")


# --- Experiment 5: Und wenn nicht Sie ziehen? -----------------------------------------------------------------------------------------------

def verdict_world(who: str, rule: str, x, shares) -> tuple[str, str]:
    if who == "selbst":
        return "success", ("Jede Person bekommt genau x. Dem erreichbaren Anteil nach ist gemeinsames Ziehen nie schlechter: Was eine Auflösungsregel "
                           "ausgibt, ließe sich auch direkt ziehen.")
    cstar = CR.best_common_share(x)
    low = min(shares)
    if rule in CR.LOTTERIES and max(x) - min(x) < 1e-12:
        return "info", f"Bei gleichen x gibt jedes dieser Lose allen denselben Anteil: {pct(low)} = c*."
    if rule == "fv":
        return "success", (f"Alle bekommen c* = {pct(cstar)}. Mehr kann keine Regel allen geben, weil nur vergeben wird, wenn jemand anfragt. "
                           "Die Regel braucht die x aller.")
    points = 100 * (cstar - low)
    if points > 0.5:
        return "warning", f"Die am schlechtesten gestellte Anfrage liegt {de(points, 1)} Prozentpunkte unter dem, was allen zugleich möglich wäre ({pct(cstar)})."
    return "info", f"Hier kommt die einfache Regel bis auf {de(max(points, 0.0), 1)} Prozentpunkte an {pct(cstar)} heran."


# --- Kernfragen ---------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Validity:
    plans_ok: bool
    chances_exact: bool | None          # None bei abhängigem Runden (Stichprobe)
    groups: int
    max_z: float                        # größte Abweichung der Häufigkeit in Standardfehlern (nur dr)


def validity_of(result: RuleResult) -> Validity:
    roster, lot = result.roster, result.lot
    ok = ST.all_plans_valid(roster, lot)
    if result.rule == "dr":
        freq = ST.marginal_counts(lot, roster.n) / lot.total_weight
        y = np.array(roster.Y) / roster.D
        sd = np.sqrt(y * (1 - y) / lot.total_weight)
        z = np.where(sd > 0, np.abs(freq - y) / np.where(sd > 0, sd, 1), np.where(np.abs(freq - y) > 1e-12, np.inf, 0.0))
        return Validity(ok, None, lot.n_groups, float(z.max()))
    return Validity(ok, ST.chances_exact(roster, lot), lot.n_groups, 0.0)


def verdict_validity(v: Validity, rule: str) -> tuple[str, str]:
    if not v.plans_ok:
        return "error", "Mindestens ein Plan verletzt eine Platzzahl oder nutzt eine Zuweisung mit Chance 0. Das ist ein Fehler der Rechnung."
    if rule == "dr":
        if v.max_z > 5:
            return "error", f"Eine Häufigkeit weicht um {de(v.max_z, 1)} Standardfehler von der Zusage ab. Das deutet auf einen Fehler."
        return "success", (f"Ja. Alle {de_int(v.groups)} Ziehungen halten jede Platzzahl. Dass jede Person genau ihre Chance hat, ist für abhängiges Runden "
                           f"bewiesen; gemessen weichen die Häufigkeiten höchstens {de(v.max_z, 1)} Standardfehler ab.")
    if v.chances_exact is not True:
        return "error", "Mindestens eine Zerlegung trifft eine zugesagte Chance nicht genau. Das ist ein Fehler der Rechnung."
    if rule == "vorab":
        return "success", (f"Ja. Alle Pläne halten jede Platzzahl, und bei jeder der {de_int(v.groups)} Auslosungen trifft die Zerlegung jede Chance in "
                           "ganzen Zahlen genau.")
    return "success", "Ja. Jeder Plan der Zerlegung hält jede Platzzahl, und jede Chance ist in ganzen Zahlen genau getroffen."


def verdict_distance(view: TeamView, exact_rule: bool = False) -> tuple[str, str]:
    s = view.stat
    if s.fixed:
        return "info", "Die Teamzahl steht vorab fest."
    condition = " Gerechnet für dieses Team, mit der Bearbeitung nach Nummern und den gewählten unbeliebten Schichtarten." if exact_rule else ""
    return "info", (f"R = {ratio_text(view)}; in {pct(s.share_far)} der Ziehungen liegt die Teamzahl um {C.FAR_LIMIT} oder mehr von ihrem "
                    f"Erwartungswert {de(s.mu, 2)} entfernt.{condition}")


def verdict_promise(one_shift: bool, rule: str, equal_blind: bool, n: int, k: int) -> tuple[str, str]:
    mean = de(mean_ratio(n, k), 3)
    if one_shift and rule == "dr":
        return "success", "Ja, bewiesen: Bei einer unbeliebten Schichtart und abhängigem Runden ist R für jedes Team höchstens 1."
    if equal_blind:
        return "success", f"Ja, hier aus Gleichbehandlung: Alle Personen sind gleich, also hat jedes Team genau R = (n−k)/(n−1) = {mean}."
    fixed = f"das Mittel über alle Teams der Größe {k} (Quotient der Mittel): {mean}, bei jedem exakten Los."
    if rule == "dr":
        return "info", (f"Nur eine grobe: Bei abhängigem Runden ist R auch bei zwei unbeliebten Schichtarten für jedes Team höchstens "
                        f"{C.TWO_SHIFT_BOUND} (aus (P3), eigene kurze Rechnung unter 📐). R ≤ 1 ist hier nicht zugesagt. Fest steht außerdem {fixed}")
    return "warning", f"Für diese Regel gibt es hier keine Zusage für einzelne Teams. Fest steht nur {fixed}"


def verdict_may_draw(x) -> tuple[str, str]:
    return "info", ("Hier ja: Das Verfahren zieht den ganzen Plan, jede Person bekommt genau ihre zugesagte Chance. Fragen die Personen dagegen selbst "
                    f"an und Sie wählen nur unter den Anfragenden (Reiter, Werte dort gewählt), ist ein gleicher Anteil für alle höchstens "
                    f"{pct(CR.best_common_share(x))}.")


# --- Zahlen für das Hauptbild -------------------------------------------------------------------------------------------------------------------

def chances_for_plot(result: RuleResult):
    """(zugesagte Chance je Person auf eine unbeliebte Schicht, gemessene bzw. exakt nachgerechnete, halbe Breite des 95-%-Bands)."""
    roster, lot = result.roster, result.lot
    y = np.array([sum(row[j] for j in result.U) / roster.D for row in roster.Y])
    counts = ST.marginal_counts(lot, roster.n)
    got = counts[:, list(result.U)].sum(axis=1) / lot.total_weight
    if result.rule == "dr":
        band = 1.96 * np.sqrt(y * (1 - y) / lot.total_weight)
    else:
        band = np.zeros(roster.n)
    return y, got, band


def independent_for(result: RuleResult, view: TeamView) -> np.ndarray:
    y = [sum(result.roster.Y[i][j] for j in result.U) / result.roster.D for i in view.team]
    return ST.independent_distribution(y)


def single_draw(settings: Settings, rule: str, number: int):
    """Eine Ziehung für das Planraster (eigener Strom je Zufalls-Seed und Zähler)."""
    roster = roster_for(settings)
    rng = S.stream(S.TAG_DRAW, settings.seed, number)
    if rule == "dr":
        return DR.dr_draw(roster.Y, roster.D, rng)
    if rule == "vorab":
        return A.pick_part(A.parts_vorab(roster.Y, roster.D, rng), roster.D, rng)
    parts = A.parts_fest(roster.Y, roster.D) if rule == "fest" else A.parts_gewicht(roster.Y, roster.D)
    return A.pick_part(parts, roster.D, rng)
