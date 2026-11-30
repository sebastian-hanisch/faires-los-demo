"""Gemeinsame Mini-Instanzen: an ihnen wird jede Einheit von Hand geprüft (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import flo_scenario as S  # noqa: E402


@pytest.fixture
def two_cycles():
    """Zwei getrennte Viererkreise (Handbeispiel C)."""
    return S.two_four_cycles()


@pytest.fixture
def eight_cycle():
    """Achterkreis (Handbeispiel D)."""
    return S.eight_cycle()


@pytest.fixture
def handshake():
    """Handbeispiel A, eingebettet in vier Schichtarten: Personen 1 bis 4 je halb Tag und Nacht (zwei Plätze je), Personen 5, 6 sicher Früh, 7, 8 sicher
    Spät. D = 2, je Schichtart zwei Plätze."""
    rows = ((0, 1, 0, 1),) * 4 + ((2, 0, 0, 0),) * 2 + ((0, 0, 2, 0),) * 2
    return S.Roster(rows, 2)
