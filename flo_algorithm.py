"""Zerlegungsregeln (nur Standardbibliothek, ganze Zahlen): ein Los als gewichtete Liste ganzzahliger Pläne.

Eingabe Y: n x 4, ganze Zahlen mit Zeilensumme D und Spaltensumme D*n/4; die zugesagte Chance ist y_ij = Y[i][j] / D.
Ein Plan ist ein Tupel a mit a[i] = Schichtart der Person i (0 Früh, 1 Tag, 2 Spät, 3 Nacht). Eine Zerlegung ist eine Liste (Gewicht, Plan) mit Gewichtssumme D;
gezogen wird ein Plan mit Wahrscheinlichkeit Gewicht / D. Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b).

Regeln:
  fest      in jedem Schritt der lexikografisch kleinste zulässige Plan auf dem Träger des Rests (Person 1 bekommt die früheste Schichtart, mit der sich
            alle übrigen noch versorgen lassen, dann Person 2 ...)
  gewicht   in jedem Schritt der Plan mit der größten Summe der Restanteile; Gleichstand: der lexikografisch kleinste
  vorab     vor der Ziehung die Reihenfolge der Personen und EINE Reihenfolge der Schichtarten gleichverteilt auslosen, dann 'fest' in diesen Reihenfolgen
"""

M = 4

# Teilmengen von Schichtarten als Zahlen 1..15 (Bit j = Schichtart j).
_SUBSETS = range(1, 16)
# Für das Hinzufügen/Entfernen einer Person mit Träger m: alle Teilmengen S, die m ganz enthalten.
_SUPER = tuple(tuple(s for s in _SUBSETS if m & s == m) for m in range(16))
# Alle Teilmengen, die die Schichtart j enthalten.
_CONTAIN = tuple(tuple(s for s in _SUBSETS if s >> j & 1) for j in range(M))
_SIZE = tuple(bin(s).count("1") for s in range(16))


def check_input(Y, D):
    """Zeilensummen D, Spaltensummen D*n/4, Werte >= 0; sonst ValueError."""
    n = len(Y)
    if n == 0 or n % M:
        raise ValueError(f"n = {n} ist nicht durch {M} teilbar")
    for row in Y:
        if len(row) != M or sum(row) != D or min(row) < 0:
            raise ValueError("Zeile ohne Summe D oder mit negativem Wert")
    for j in range(M):
        if sum(row[j] for row in Y) != D * n // M:
            raise ValueError("Spalte ohne Summe D*n/4")


def support_masks(rest):
    """Träger je Person als Zahl: Bit j gesetzt, wenn der Rest für Schichtart j positiv ist."""
    return [sum(1 << j for j in range(M) if row[j] > 0) for row in rest]


def hall_slack(masks, capacity):
    """slack[S] = Plätze in den Schichtarten S minus Personen, deren Träger ganz in S liegt (Index 0 unbenutzt)."""
    slack = [0] * 16
    for s in _SUBSETS:
        slack[s] = sum(capacity[j] for j in range(M) if s >> j & 1)
    for m in masks:
        for s in _SUPER[m]:
            slack[s] -= 1
    return slack


def feasible(masks, capacity):
    """Hall-Bedingung: Es gibt einen Plan auf dem Träger genau dann, wenn keine Teilmenge S mehr gebundene Personen als Plätze hat
    (bei gleich vielen Personen wie Plätzen)."""
    return min(hall_slack(masks, capacity)[1:]) >= 0


def lex_assignment(rest, order=None, shift_order=None):
    """Lexikografisch kleinster zulässiger Plan auf dem Träger von rest.

    order: Reihenfolge der Personen (Standard: 0, 1, 2, ...); shift_order: Reihenfolge der Schichtarten (Standard: 0..3)."""
    n = len(rest)
    order = range(n) if order is None else order
    shift_order = range(M) if shift_order is None else shift_order
    masks = support_masks(rest)
    slack = hall_slack(masks, [n // M] * M)
    if min(slack[1:]) < 0:
        raise ValueError("kein zulässiger Plan im Träger")
    a = [None] * n
    for i in order:
        m = masks[i]
        for s in _SUPER[m]:                       # Person i verlässt die offenen Personen
            slack[s] += 1
        for j in shift_order:
            if m >> j & 1 and all(slack[s] > 0 for s in _CONTAIN[j]):
                for s in _CONTAIN[j]:             # ein Platz in j wird vergeben
                    slack[s] -= 1
                a[i] = j
                break
        if a[i] is None:
            raise ValueError("kein zulässiger Plan im Träger")
    return tuple(a)


def maxweight_assignment(rest, tiebreak_order=None):
    """Plan mit der größten Summe der Restanteile; Gleichstand: der lexikografisch kleinste nach tiebreak_order.

    Eigener Transportlöser (nacheinander kürzeste verbessernde Wege) mit ganzen Zahlen: der Gleichstandsterm j * 5^(n-1-Rang) steckt als kleinere
    Stelle in den Kosten, so dass das Ergebnis eindeutig und auf jeder Plattform gleich ist."""
    n = len(rest)
    order = list(range(n)) if tiebreak_order is None else list(tiebreak_order)
    rank = {p: r for r, p in enumerate(order)}
    base = 5
    big = base ** (n + 1)
    cost = [[None] * M for _ in range(n)]
    for i in range(n):
        for j in range(M):
            if rest[i][j] > 0:
                cost[i][j] = -rest[i][j] * big + j * base ** (n - 1 - rank[i])
    cap = [n // M] * M
    held = [set() for _ in range(M)]
    for i in range(n):
        dist = [cost[i][j] for j in range(M)]
        via = [None] * M
        edges = {}
        for j in range(M):
            for k in range(M):
                if j == k:
                    continue
                best = None
                for p in sorted(held[j]):
                    if cost[p][k] is not None:
                        d = cost[p][k] - cost[p][j]
                        if best is None or d < best[0]:
                            best = (d, p)
                if best is not None:
                    edges[j, k] = best
        for _ in range(M):
            for (j, k), (d, p) in edges.items():
                if dist[j] is not None and (dist[k] is None or dist[j] + d < dist[k]):
                    dist[k] = dist[j] + d
                    via[k] = (j, p)
        ends = [j for j in range(M) if dist[j] is not None and len(held[j]) < cap[j]]
        if not ends:
            raise ValueError("kein zulässiger Plan im Träger")
        node = min(ends, key=lambda j: dist[j])
        moves = []
        seen = set()
        while via[node] is not None:
            if node in seen:
                raise RuntimeError("Kreis im Verbesserungsweg")
            seen.add(node)
            j, p = via[node]
            moves.append((p, j, node))
            node = j
        for p, j, k in moves:
            held[j].remove(p)
            held[k].add(p)
        held[node].add(i)
    a = [None] * n
    for j in range(M):
        for p in held[j]:
            a[p] = j
    return tuple(a)


def decompose(Y, D, chooser):
    """Zerlegungsschleife: Plan wählen, mit dem kleinsten Rest auf diesem Plan abziehen, bis nichts übrig ist."""
    rest = [list(row) for row in Y]
    left, parts = D, []
    while left > 0:
        a = chooser(rest)
        w = min(rest[i][a[i]] for i in range(len(rest)))
        if not 0 < w <= left:
            raise RuntimeError("Zerlegungsschritt ohne zulässiges Gewicht")
        parts.append((w, a))
        left -= w
        for i, j in enumerate(a):
            rest[i][j] -= w
    if any(v for row in rest for v in row):
        raise RuntimeError("Rest nicht aufgebraucht")
    return parts


def parts_fest(Y, D, order=None, shift_order=None):
    """Feste Regel; mit order/shift_order eine andere, dann feste Bearbeitungsfolge."""
    return decompose(Y, D, lambda rest: lex_assignment(rest, order, shift_order))


def parts_gewicht(Y, D, tiebreak_order=None):
    """Größtes Gewicht zuerst; tiebreak_order ist die Folge, nach der Gleichstände aufgelöst werden."""
    return decompose(Y, D, lambda rest: maxweight_assignment(rest, tiebreak_order))


def draw_relabeling(n, rng):
    """Eine Auslosung der Regel 'vorab': Reihenfolge der Personen und eine Reihenfolge der Schichtarten, beide gleichverteilt."""
    order = list(range(n))
    rng.shuffle(order)
    shifts = list(range(M))
    rng.shuffle(shifts)
    return order, shifts


def parts_vorab(Y, D, rng):
    """Eine Auslosung der Regel 'vorab': auslosen, dann die feste Regel in diesen Reihenfolgen (zurückbenennen entfällt, weil nur die Reihenfolgen geändert werden)."""
    order, shifts = draw_relabeling(len(Y), rng)
    return parts_fest(Y, D, order, shifts)


def pick_part(parts, D, rng):
    """Ziehung aus einer Zerlegung: Plan mit Wahrscheinlichkeit Gewicht / D."""
    u = rng.below(D)
    for w, a in parts:
        if u < w:
            return a
        u -= w
    raise RuntimeError("Gewichtssumme kleiner als D")


def check_plan(Y, a):
    """Unabhängiger Prüfer eines Plans: jede Person genau eine Schichtart mit positiver Chance, jede Schichtart genau n/4 Personen."""
    n = len(Y)
    if len(a) != n or any(j not in range(M) or Y[i][j] <= 0 for i, j in enumerate(a)):
        return False
    return all(sum(1 for j in a if j == k) == n // M for k in range(M))


def chances_of_parts(parts, n):
    """Zugewiesene Gewichte je Person und Schichtart: bei einer exakten Zerlegung gleich Y (in ganzen Zahlen)."""
    total = [[0] * M for _ in range(n)]
    for w, a in parts:
        for i, j in enumerate(a):
            total[i][j] += w
    return total
