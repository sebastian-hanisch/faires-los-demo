"""Szenarien: zugesagte Chancen je Person und Schichtart, ganzzahlig (alle Familien sind ausgedacht).

Zufall nur über den eigenen Generator (flo_rng.SplitMix64), damit derselbe Zufalls-Seed auf jeder Plattform dieselbe Instanz gibt. Jeder Zweck hat seinen
eigenen Strom (`stream`), so dass zum Beispiel die Teamwahl nicht an der Losziehung hängt."""

from dataclasses import dataclass

from flo_rng import SplitMix64

M = 4
SHIFTS = ("Früh", "Tag", "Spät", "Nacht")

# Feste Kennzahlen je Zweck: jeder Strom ist (Zweck, Zufalls-Seed) und damit unabhängig von den anderen.
TAG_WUNSCH, TAG_PLAENE, TAG_MIX, TAG_TEAM, TAG_CLOUD, TAG_SEARCH, TAG_VORAB, TAG_DR, TAG_DRAW, TAG_NUMBERING = range(1, 11)

TYPE_A = (7, 7, 3, 3)          # Chancen in Zwanzigsteln: 0,35 / 0,35 / 0,15 / 0,15
TYPE_B = (3, 3, 7, 7)
EQUAL_ROW = (5, 5, 5, 5)       # jede Chance 1/4


def stream(tag: int, seed: int, extra: int = 0) -> SplitMix64:
    """Eigener Zufallsstrom je Zweck, Zufalls-Seed und Zusatzzahl (z. B. n)."""
    return SplitMix64(SplitMix64(tag * 1_000_003 + extra * 10_007 + seed).next_u64())


@dataclass(frozen=True)
class Roster:
    """Zugesagte Chancen als ganze Zahlen Y[i][j] mit gemeinsamem Nenner D."""
    Y: tuple[tuple[int, ...], ...]
    D: int

    @property
    def n(self) -> int:
        return len(self.Y)

    @property
    def all_equal(self) -> bool:
        """Alle Personen haben dieselbe Zeile (dann hat bei nummernblinder Regel jedes Team gleich viel Streuung)."""
        return len(set(self.Y)) == 1


def types_for(n: int, numbering: str, seed: int) -> list[int]:
    """Art (0 oder 1) je Person bei der Familie 'zwei Arten', je die halbe Belegschaft."""
    types = [0] * (n // 2) + [1] * (n // 2)
    if numbering == "art":
        return types
    if numbering == "wechsel":
        return [i % 2 for i in range(n)]
    if numbering == "mix":
        stream(TAG_MIX, seed, n).shuffle(types)
        return types
    raise ValueError(f"unbekannte Nummerierung {numbering}")


def fam_gleich(n: int) -> Roster:
    return Roster(tuple(EQUAL_ROW for _ in range(n)), 20)


def fam_arten(n: int, numbering: str = "art", seed: int = 1) -> Roster:
    return Roster(tuple(TYPE_A if t == 0 else TYPE_B for t in types_for(n, numbering, seed)), 20)


def fam_wunsch(n: int, seed: int) -> Roster:
    """Zufällige Chancen in ganzen Prozent: Start überall 25, dann 60 n zufällige 2x2-Umbuchungen, jeder Wert bleibt in [3, 85]."""
    rng = stream(TAG_WUNSCH, seed, n)
    Y = [[25] * M for _ in range(n)]
    for _ in range(60 * n):
        i = rng.below(n)
        k = (i + 1 + rng.below(n - 1)) % n
        j = rng.below(M)
        col = (j + 1 + rng.below(M - 1)) % M
        room = min(85 - Y[i][j], Y[i][col] - 3, Y[k][j] - 3, 85 - Y[k][col])
        if room <= 0:
            continue
        d = 1 + rng.below(room)
        Y[i][j] += d
        Y[i][col] -= d
        Y[k][j] -= d
        Y[k][col] += d
    return Roster(tuple(map(tuple, Y)), 100)


def fam_plaene(n: int, seed: int, count: int = 2) -> Roster:
    """Mittel aus `count` zufälligen Plänen: Chance je Zelle = Zahl der Pläne mit dieser Zuweisung / count."""
    rng = stream(TAG_PLAENE, seed, n)
    Y = [[0] * M for _ in range(n)]
    for _ in range(count):
        plan = [j for j in range(M) for _ in range(n // M)]
        rng.shuffle(plan)
        for i, j in enumerate(plan):
            Y[i][j] += 1
    return Roster(tuple(map(tuple, Y)), count)


def make_roster(family: str, n: int, numbering: str, seed: int) -> Roster:
    if family == "gleich":
        return fam_gleich(n)
    if family == "arten":
        return fam_arten(n, numbering, seed)
    if family == "wunsch":
        return fam_wunsch(n, seed)
    if family == "plaene":
        return fam_plaene(n, seed)
    raise ValueError(f"unbekannte Familie {family}")


# --- Teams -------------------------------------------------------------------------------------------------------------------------------------

def team_first(n: int) -> tuple[int, ...]:
    """Nummern 1 bis n/2."""
    return tuple(range(n // 2))


def team_every_second(n: int) -> tuple[int, ...]:
    """Jede zweite Nummer (1, 3, 5, ...)."""
    return tuple(range(0, n, 2))


def team_random(n: int, seed: int) -> tuple[int, ...]:
    """Zufälliges Team der Größe n/2; hängt am Zufalls-Seed, nicht an der Losziehung."""
    people = list(range(n))
    stream(TAG_TEAM, seed, n).shuffle(people)
    return tuple(sorted(people[: n // 2]))


# --- Die zwei kleinsten Beispiele -------------------------------------------------------------------------------------------------------------

def two_four_cycles() -> Roster:
    """Zwei getrennte Viererkreise: Personen 1, 2 je halb Früh/Spät, Personen 3, 4 je halb Tag/Nacht; je Schichtart ein Platz."""
    return Roster(((1, 0, 1, 0), (1, 0, 1, 0), (0, 1, 0, 1), (0, 1, 0, 1)), 2)


def eight_cycle() -> Roster:
    """Achterkreis: Person 1 Früh|Spät, 2 Spät|Tag, 3 Tag|Nacht, 4 Nacht|Früh, jede Chance 1/2."""
    return Roster(((1, 0, 1, 0), (0, 1, 1, 0), (0, 1, 0, 1), (1, 0, 0, 1)), 2)
