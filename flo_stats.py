"""Das Los als gewichtete Planliste und die Kennzahlen eines Teams, durchgehend in ganzen Zahlen.

Ein `Lottery` ist eine Liste von Plänen (Zeilen) mit ganzzahligen Gewichten, in Gruppen gleichen Gewichts:
  fest, gewicht   eine Gruppe = die Zerlegung selbst (Gewichtssumme D): exakt
  vorab           eine Gruppe je Auslosung = die Zerlegung nach dieser Auslosung: jede für sich exakt, die Auslosungen sind eine Stichprobe
  dr              eine Gruppe je Ziehung (Gewicht 1): Stichprobe
Gruppenstreuung: R(G) = Var(Z) / Summe über das Team von p_i (1 - p_i), Z = Zahl der Teammitglieder mit einer unbeliebten Schicht, p_i ihre zugesagte Chance.
Der Nenner ist die Varianz beim unabhängigen Würfeln. Zähler und Nenner sind ganze Zahlen, darum sind R, Var(Z) = 0 und R = 1 auf jeder Plattform gleich."""

from dataclasses import dataclass

import numpy as np

import flo_algorithm as A
import flo_rounding as DR
import flo_scenario as S

EXACT_RULES = ("fest", "gewicht")
NUMBER_BLIND_RULES = ("dr", "vorab")      # die Verteilung ist nach jeder Umbenennung der Personen dieselbe


@dataclass(frozen=True)
class Lottery:
    rule: str
    rows: np.ndarray        # Pläne, Form (Zeilen, n)
    weights: np.ndarray     # ganzzahlige Gewichte je Zeile
    group: np.ndarray       # Gruppennummer je Zeile (Zerlegung bzw. Ziehung)
    group_weight: int       # Gewichtssumme je Gruppe
    n_groups: int

    @property
    def exact(self) -> bool:
        return self.rule in EXACT_RULES

    @property
    def total_weight(self) -> int:
        return self.group_weight * self.n_groups


def _from_groups(rule, groups, group_weight):
    rows, weights, group = [], [], []
    for g, parts in enumerate(groups):
        for w, a in parts:
            rows.append(a)
            weights.append(w)
            group.append(g)
    return Lottery(rule, np.array(rows, dtype=np.int8), np.array(weights, dtype=np.int64), np.array(group, dtype=np.int64), group_weight, len(groups))


def lottery_from_parts(rule, parts, D) -> Lottery:
    """Eine einzelne Zerlegung (fest, gewicht) als Lottery."""
    return _from_groups(rule, [parts], D)


def build_lottery(roster, rule: str, seed: int, draws: int = 2000, runs: int = 200) -> Lottery:
    """Los nach Regel `rule`; draws = Ziehungen bei 'dr', runs = Auslosungen bei 'vorab'."""
    Y, D = roster.Y, roster.D
    if rule == "fest":
        return lottery_from_parts(rule, A.parts_fest(Y, D), D)
    if rule == "gewicht":
        return lottery_from_parts(rule, A.parts_gewicht(Y, D), D)
    if rule == "vorab":
        rng = S.stream(S.TAG_VORAB, seed, roster.n)
        return _from_groups(rule, [A.parts_vorab(Y, D, rng) for _ in range(runs)], D)
    if rule == "dr":
        rng = S.stream(S.TAG_DR, seed, roster.n)
        return _from_groups(rule, [[(1, DR.dr_draw(Y, D, rng))] for _ in range(draws)], 1)
    raise ValueError(f"unbekannte Regel {rule}")


def all_plans_valid(roster, lot: Lottery) -> bool:
    """Unabhängige Prüfung aller Zeilen: jede Zelle mit positiver Chance, jede Schichtart genau n/4 Personen (vektorisiert, ohne die Regeln)."""
    rows = lot.rows
    n = roster.n
    if rows.shape[1] != n or rows.min() < 0 or rows.max() > 3:
        return False
    if any(not np.all((rows == j).sum(axis=1) == n // 4) for j in range(4)):
        return False
    Y = np.array(roster.Y)
    return bool(np.all(Y[np.arange(n)[None, :], rows] > 0))


def marginal_counts(lot: Lottery, n: int) -> np.ndarray:
    """Gewichtete Zahl je Person und Schichtart (durch total_weight geteilt: die Chance im Los bzw. die Häufigkeit)."""
    out = np.zeros((n, 4), dtype=np.int64)
    for j in range(4):
        out[:, j] = ((lot.rows == j).astype(np.int64) * lot.weights[:, None]).sum(axis=0)
    return out


def chances_exact(roster, lot: Lottery) -> bool:
    """Trifft jede Gruppe (Zerlegung) die zugesagten Chancen genau? In ganzen Zahlen, ohne Toleranz. Nur für Zerlegungen sinnvoll."""
    n, Y = roster.n, np.array(roster.Y, dtype=np.int64)
    for j in range(4):
        counts = np.zeros((lot.n_groups, n), dtype=np.int64)
        np.add.at(counts, lot.group, (lot.rows == j).astype(np.int64) * lot.weights[:, None])
        if not np.all(counts == Y[:, j][None, :] * (lot.group_weight // roster.D)):
            return False
    return True


# --- Unbeliebte Schichtarten -------------------------------------------------------------------------------------------------------------------

def unpopular_matrix(lot: Lottery, U) -> np.ndarray:
    """W[Zeile, i] = 1, wenn Person i in diesem Plan eine Schichtart aus U hat."""
    W = np.zeros(lot.rows.shape, dtype=np.int64)
    for j in U:
        W |= (lot.rows == j)
    return W


def promised_units(roster, U) -> np.ndarray:
    """P[i] = zugesagte Chance auf eine unbeliebte Schicht mal D (ganze Zahl)."""
    return np.array([sum(row[j] for j in U) for row in roster.Y], dtype=np.int64)


def base_units(P: np.ndarray, D: int) -> np.ndarray:
    """P (D - P) je Person: die Varianz beim unabhängigen Würfeln mal D^2."""
    return P * (D - P)


def covariance_units(W, lot: Lottery, P, D, rows_mask=None) -> tuple[np.ndarray, int]:
    """(C, Gewicht): C = Summe über die Zeilen von w (D W - P)(D W - P)^T in ganzen Zahlen; Cov = C / (D^2 * Gewicht)."""
    V = D * W - P[None, :]
    w = lot.weights
    if rows_mask is not None:
        V, w = V[rows_mask], w[rows_mask]
    return (V * w[:, None]).T @ V, int(w.sum())


def half_masks(lot: Lottery) -> tuple[np.ndarray, np.ndarray]:
    """Erste und zweite Hälfte der Gruppen (zum Suchen bzw. Messen bei Stichprobenregeln)."""
    cut = lot.n_groups // 2
    return lot.group < cut, lot.group >= cut


@dataclass(frozen=True)
class TeamStat:
    size: int
    mu_units: int          # Erwartung der Teamzahl mal D
    D: int
    base_units: int        # Summe P (D - P) über das Team
    num: int               # Summe w (D Z - mu_units)^2
    weight: int            # Gewichtssumme
    ratio: float           # R(G); nan, wenn die Teamzahl schon beim unabhängigen Würfeln feststeht
    se: float              # Standardfehler von R (0 bei einer einzelnen Zerlegung)
    exact: bool
    dist: tuple[float, ...]       # Wahrscheinlichkeit je Z = 0 .. |G|
    share_far: float       # Anteil mit |Z - mu| >= 4
    support: tuple[int, ...]      # Werte von Z mit positivem Gewicht

    @property
    def mu(self) -> float:
        return self.mu_units / self.D

    @property
    def fixed(self) -> bool:
        """Die Teamzahl steht schon vorab fest (alle Chancen des Teams 0 oder 1)."""
        return self.base_units == 0

    @property
    def zero_variance(self) -> bool:
        """In jedem gezogenen Plan genau mu (bei einer Zerlegung ein Beweis, bei Stichproben nur die gezogenen Pläne)."""
        return self.num == 0

    @property
    def equals_independent(self) -> bool:
        """R = 1 in ganzen Zahlen."""
        return self.base_units > 0 and self.num == self.weight * self.base_units


def team_stat(W, lot: Lottery, P, D, team, rows_mask=None) -> TeamStat:
    """Kennzahlen eines Teams, wahlweise nur über die Zeilen in rows_mask (ganze Gruppen)."""
    idx = np.array(team, dtype=np.int64)
    w, g = lot.weights, lot.group
    if rows_mask is not None:
        W, w, g = W[rows_mask], w[rows_mask], g[rows_mask]
    Z = W[:, idx].sum(axis=1)
    mu = int(P[idx].sum())
    base = int(base_units(P, D)[idx].sum())
    dev = D * Z - mu
    sq = w * dev * dev
    total = int(w.sum())
    num = int(sq.sum())
    ratio = num / (total * base) if base > 0 else float("nan")
    se = 0.0
    if not lot.exact and base > 0:
        used = np.unique(g)
        per_group = np.bincount(g, weights=sq.astype(float))[used] / (lot.group_weight * base)
        if len(used) > 1:
            se = float(per_group.std(ddof=1) / np.sqrt(len(used)))
    dist = np.bincount(Z, weights=w.astype(float), minlength=len(idx) + 1) / total
    far = float(w[np.abs(dev) >= 4 * D].sum()) / total
    return TeamStat(len(idx), mu, D, base, num, total, ratio, se, lot.exact, tuple(float(v) for v in dist), far, tuple(int(z) for z in np.unique(Z)))


# --- Viele Teams, Suche, Vergleich mit dem Würfeln -----------------------------------------------------------------------------------------------

def random_team_members(n: int, count: int, seed: int) -> np.ndarray:
    """`count` Zufallsteams der Größe n/2 als 0/1-Matrix; eigener Zufallsstrom je Zufalls-Seed und n."""
    rng = S.stream(S.TAG_CLOUD, seed, n)
    out = np.zeros((count, n), dtype=np.int64)
    people = list(range(n))
    for r in range(count):
        for i in range(n // 2):                       # teilweises Mischen: die ersten n/2 Plätze sind das Team
            j = i + rng.below(n - i)
            people[i], people[j] = people[j], people[i]
        out[r, people[: n // 2]] = 1
    return out


def ratios_many(C: np.ndarray, weight: int, member: np.ndarray, base: np.ndarray) -> np.ndarray:
    """R für viele Teams aus der ganzzahligen Kovarianz; nan, wo die Teamzahl feststeht."""
    num = ((member @ C) * member).sum(axis=1)
    den = (member @ base) * weight
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def search_starts(n: int, seed: int, count: int = 16) -> list[tuple[int, ...]]:
    """16 Startteams: die zwei Nummern-Teams, dann zufällige."""
    rng = S.stream(S.TAG_SEARCH, seed, n)
    starts = [S.team_first(n), S.team_every_second(n)]
    while len(starts) < count:
        people = list(range(n))
        rng.shuffle(people)
        starts.append(tuple(sorted(people[: n // 2])))
    return starts


def best_swap(C, base, inside: np.ndarray):
    """Bester Tausch eines Mitglieds gegen eine Person außerhalb: gibt (raus, rein) zurück, wenn R dadurch exakt steigt, sonst None."""
    a = inside.astype(np.int64)
    Ca = C @ a
    num, den = int(a @ Ca), int(a @ base)
    ins, out = np.flatnonzero(inside), np.flatnonzero(~inside)
    diag = np.diag(C)
    new_num = num - 2 * Ca[ins][:, None] + 2 * Ca[out][None, :] + diag[ins][:, None] + diag[out][None, :] - 2 * C[np.ix_(ins, out)]
    new_den = den - base[ins][:, None] + base[out][None, :]
    # Ganzzahlen unter 2^53 und eine korrekt gerundete Division: gleiche Brüche geben dieselbe Gleitkommazahl, argmax nimmt den ersten Tausch.
    value = np.where(new_den > 0, new_num / np.where(new_den > 0, new_den, 1), -np.inf)
    u, v = divmod(int(np.argmax(value)), len(out))
    if new_den[u, v] <= 0:
        return None
    if den > 0 and not int(new_num[u, v]) * den > num * int(new_den[u, v]):
        return None
    return int(ins[u]), int(out[v])


def worst_group(C, base, starts) -> tuple[int, ...] | None:
    """Vertauschsuche: das Team mit der größten Streuungszahl unter den gefundenen (untere Schranke, keine Garantie).

    Teams ohne Streuung beim unabhängigen Würfeln zählen nicht (None, wenn es nur solche gibt). Die Streuungszahl selbst liefert team_stat."""
    n = len(base)
    best_team, best_num, best_den = None, -1, 1
    for start in starts:
        inside = np.zeros(n, dtype=bool)
        inside[list(start)] = True
        while True:
            swap = best_swap(C, base, inside)
            if swap is None:
                break
            inside[swap[0]] = False
            inside[swap[1]] = True
        a = inside.astype(np.int64)
        num, den = int(a @ C @ a), int(a @ base)
        if den > 0 and num * best_den > best_num * den:
            best_team, best_num, best_den = tuple(int(i) for i in np.flatnonzero(inside)), num, den
    return best_team


def independent_distribution(chances) -> np.ndarray:
    """Verteilung der Teamzahl beim unabhängigen Würfeln (Poisson-Binomialverteilung) aus den Chancen der Teammitglieder."""
    dist = np.array([1.0])
    for p in chances:
        new = np.zeros(len(dist) + 1)
        new[:-1] += dist * (1.0 - p)
        new[1:] += dist * p
        dist = new
    return dist


def all_quotas_independent(roster) -> float:
    """Wahrscheinlichkeit, dass unabhängiges Würfeln alle vier Platzzahlen zugleich trifft (Rekursion über die Belegungszahlen)."""
    cap = roster.n // 4
    states = {(0, 0, 0, 0): 1.0}
    for row in roster.Y:
        new = {}
        for s, p in states.items():
            for j in range(4):
                if row[j] and s[j] < cap:
                    t = s[:j] + (s[j] + 1,) + s[j + 1:]
                    new[t] = new.get(t, 0.0) + p * row[j] / roster.D
        states = new
    return states.get((cap,) * 4, 0.0)
