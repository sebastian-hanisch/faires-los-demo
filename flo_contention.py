"""Reiter „Und wenn nicht Sie ziehen?“: ein Platz, Anfrage i kommt unabhängig mit bekannter Wahrscheinlichkeit x_i, Summe x <= 1.

Eine Auflösungsregel sieht nur, wer angefragt hat, und gibt den Platz einer davon. Gemessen wird je Anfrage q_i = Pr[bedient | angefragt], exakt durch
Aufzählen aller Anfragemengen (bei höchstens 8 Anfragenden 255). Rechnet in Gleitkommazahlen oder, wenn x als Brüche kommt, exakt in Brüchen."""

from itertools import combinations
from math import prod

LOTTERIES = ("gleich", "los_1mx", "los_1x")       # Regeln, die unter den Anfragenden mit Gewichten losen
RULES = ("fv", *LOTTERIES, "vorrang")

TEMPLATES = {
    "drei": (0.90, 0.05, 0.05),
    "acht_schief": (0.40, 0.25, 0.15, 0.08, 0.05, 0.04, 0.02, 0.01),
    "acht_gleich": (0.125,) * 8,
}
MIN_REQUESTS, MAX_REQUESTS = 3, 8


def check_requests(x):
    """3 bis 8 Werte, jeder größer 0, Summe höchstens 1 (mit Rundungsspielraum für Gleitkommazahlen)."""
    if not MIN_REQUESTS <= len(x) <= MAX_REQUESTS:
        raise ValueError(f"Es braucht {MIN_REQUESTS} bis {MAX_REQUESTS} Werte.")
    if any(not v > 0 for v in x):
        raise ValueError("Jeder Wert muss größer als 0 sein.")
    if sum(x) > 1 + 1e-9:
        raise ValueError("Die Summe darf höchstens 1 sein.")


def parse_requests(text: str) -> tuple[float, ...]:
    """Eingabe „0,5; 0,3; 0,2“ (Semikolon als Trenner, Dezimalkomma oder -punkt)."""
    parts = [p.strip() for p in str(text).replace("\n", ";").split(";") if p.strip()]
    try:
        values = tuple(float(p.replace(",", ".")) for p in parts)
    except ValueError as exc:
        raise ValueError("Bitte Zahlen mit Semikolon trennen, z. B. 0,5; 0,3; 0,2.") from exc
    check_requests(values)
    return values


def fv_probability(x, A, k):
    """Regel von Feige und Vondrák (2010, Abschnitt 1.2): Chance, den Platz an k zu geben, wenn genau die Menge A angefragt hat (k in A)."""
    if len(A) == 1:
        return 1
    zero = x[0] * 0                                   # hält Brüche exakt: eine leere Summe bliebe sonst eine ganze Zahl, und int / int ergäbe eine Kommazahl
    total = sum(x, zero)
    others = sum((x[i] for i in A if i != k), zero)
    absent = sum((x[i] for i in range(len(x)) if i not in A), zero)
    return (others / (len(A) - 1) + absent / len(A)) / total


def lottery_weight(rule, x_i):
    """Gewicht eines Anfragenden bei den drei Losen: gleich, 1 - x oder 1 / x."""
    if rule == "gleich":
        return x_i ** 0                               # die Eins im Zahlentyp von x
    if rule == "los_1mx":
        return 1 - x_i
    if rule == "los_1x":
        return 1 / x_i
    raise ValueError(f"kein Los: {rule}")


def award_probability(rule, x, A, k, order=None):
    """Chance, dass k den Platz bekommt, wenn genau A anfragt; bei 'vorrang' gewinnt die erste Anfrage in `order`."""
    if rule == "fv":
        return fv_probability(x, A, k)
    if rule == "vorrang":
        first = next(i for i in order if i in A)
        return 1 if first == k else 0
    weights = {i: lottery_weight(rule, x[i]) for i in A}
    return weights[k] / sum(weights.values())


def service_shares(rule, x, order=None):
    """q_i = Pr[i bekommt den Platz | i hat angefragt], über alle Mengen der übrigen Anfragenden."""
    m = len(x)
    if rule == "vorrang" and order is None:
        order = tuple(range(m))
    shares = []
    for k in range(m):
        others = [i for i in range(m) if i != k]
        q = 0
        for r in range(m):
            for rest in combinations(others, r):
                A = frozenset((k, *rest))
                weight = prod((x[i] if i in A else 1 - x[i]) for i in others)
                q += weight * award_probability(rule, x, A, k, order)
        shares.append(q)
    return shares


def best_common_share(x):
    """c* = (1 - Produkt (1 - x_i)) / Summe x_i: mehr kann keine Regel allen zugleich geben, weil nur vergeben wird, wenn jemand anfragt."""
    return (1 - prod(1 - v for v in x)) / sum(x)


def priority_min_share(x, last: int):
    """Kleinster Anteil bei fester Vorrangfolge mit `last` am Ende: nur der Letzte ist am schlechtesten gestellt, q = Produkt (1 - x_j) über die übrigen.

    Die Anteile fallen entlang der Folge (jeder bekommt den Platz nur, wenn keiner vor ihm anfragt), darum hängt der kleinste nur am Letzten."""
    return prod(1 - v for i, v in enumerate(x) if i != last)


def priority_spread(x) -> tuple[float, float, float]:
    """Kleinstes, Median und größtes des kleinsten Anteils über ALLE m! Vorrangfolgen (jede Person ist in gleich vielen Folgen die letzte)."""
    values = sorted(priority_min_share(x, last) for last in range(len(x)))
    m = len(values)
    median = values[m // 2] if m % 2 else (values[m // 2 - 1] + values[m // 2]) / 2
    return values[0], median, values[-1]
