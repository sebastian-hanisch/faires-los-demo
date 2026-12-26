"""Abhängiges Runden (nach Gandhi, Khuller, Parthasarathy, Srinivasan 2006, Abschnitt 2.1) auf dem bipartiten Graphen Personen - Schichtarten.
Abweichung: Die Arbeit sucht den Kreis per Tiefensuche, hier wird er mit einem Zufallsweg ausgelost.

Offene Kanten sind die Werte 0 < x < D. Ein Schritt sucht einen Kreis (Zufallsweg: Start gleichverteilt unter den Knoten mit offener Kante, dann je Schritt
ein Nachbar gleichverteilt, nie direkt zurück, bis sich ein Knoten wiederholt), teilt ihn abwechselnd in A und B und verschiebt:
  auf = min(min über A von (D - x), min über B von x),  ab = min(min über A von x, min über B von (D - x));
mit Wahrscheinlichkeit ab/(auf+ab) A um auf erhöhen (B senken), sonst A um ab senken (B erhöhen). Der erwartete Zuwachs ist 0, mindestens eine Kante schließt sich.
Weil alle Zeilen- und Spaltensummen ganzzahlig sind, hat der Graph der offenen Kanten kein Blatt: jeder maximale Weg ist ein Kreis."""

from fractions import Fraction

M = 4


def open_graph(x, D):
    """Nachbarlisten der offenen Kanten; Personen sind 0..n-1, Schichtart j ist der Knoten n + j."""
    n = len(x)
    adj = {}
    for i in range(n):
        for j in range(M):
            if 0 < x[i][j] < D:
                adj.setdefault(i, []).append(n + j)
                adj.setdefault(n + j, []).append(i)
    return adj


def find_cycle(adj, active, rng):
    """Zufallsweg bis zur ersten Wiederholung; gibt die Knoten des Kreises in Laufrichtung zurück."""
    u = active[rng.below(len(active))]
    path, seen, prev = [u], {u: 0}, -1
    while True:
        options = adj[u]
        if prev >= 0:
            options = [v for v in options if v != prev]
        v = options[rng.below(len(options))]
        if v in seen:
            return path[seen[v]:]
        seen[v] = len(path)
        path.append(v)
        prev, u = u, v


def step_sizes(x, D, cycle):
    """Kanten des Kreises abwechselnd als A und B, dazu die Schrittweiten (auf, ab); beide sind positiv."""
    n = len(x)
    cells = []
    for k in range(len(cycle)):
        u, v = cycle[k], cycle[(k + 1) % len(cycle)]
        cells.append((u, v - n) if u < n else (v, u - n))
    first, second = cells[0::2], cells[1::2]
    if len(first) != len(second):
        raise RuntimeError("kein gerader Kreis")
    up = min(min(D - x[i][j] for i, j in first), min(x[i][j] for i, j in second))
    down = min(min(x[i][j] for i, j in first), min(D - x[i][j] for i, j in second))
    if up <= 0 or down <= 0:
        raise RuntimeError("Schrittweite nicht positiv")
    return first, second, up, down


def apply_step(x, first, second, delta):
    for i, j in first:
        x[i][j] += delta
    for i, j in second:
        x[i][j] -= delta


def dr_draw(Y, D, rng):
    """Eine Ziehung durch abhängiges Runden; gibt den Plan zurück."""
    x = [list(row) for row in Y]
    n = len(x)
    adj = open_graph(x, D)
    active = sorted(adj)
    while active:
        cycle = find_cycle(adj, active, rng)
        first, second, up, down = step_sizes(x, D, cycle)
        apply_step(x, first, second, up if rng.below(up + down) < down else -down)
        for i, j in first + second:                     # nur Kanten des Kreises können sich geschlossen haben
            if not 0 < x[i][j] < D:
                for u, v in ((i, n + j), (n + j, i)):
                    adj[u].remove(v)
                    if not adj[u]:
                        del adj[u]
                        active.remove(u)
    return tuple(row.index(D) for row in x)


def dr_exact(Y, D):
    """Exakte Verteilung von dr_draw durch Aufzählung aller Zufallsentscheidungen: {Plan: Wahrscheinlichkeit als Bruch}. Nur für kleine Instanzen."""
    memo = {}

    def walks(adj):
        nodes = sorted(adj)
        out = []

        def go(path, seen, prev, prob):
            u = path[-1]
            options = [v for v in adj[u] if v != prev]
            for v in options:
                p = prob / len(options)
                if v in seen:
                    out.append((tuple(path[seen[v]:]), p))
                else:
                    seen[v] = len(path)
                    path.append(v)
                    go(path, seen, u, p)
                    path.pop()
                    del seen[v]

        for s in nodes:
            go([s], {s: 0}, -1, Fraction(1, len(nodes)))
        return out

    def solve(state):
        if state in memo:
            return memo[state]
        x = [list(row) for row in state]
        adj = open_graph(x, D)
        if not adj:
            result = {tuple(row.index(D) for row in x): Fraction(1)}
        else:
            moves = {}
            for cycle, p in walks(adj):
                first, second, up, down = step_sizes(x, D, cycle)
                for delta, q in ((up, Fraction(down, up + down)), (-down, Fraction(up, up + down))):
                    z = [row[:] for row in x]
                    apply_step(z, first, second, delta)
                    key = tuple(map(tuple, z))
                    moves[key] = moves.get(key, 0) + p * q
            result = {}
            for key, p in moves.items():
                for a, q in solve(key).items():
                    result[a] = result.get(a, 0) + p * q
        memo[state] = result
        return result

    return solve(tuple(map(tuple, Y)))
