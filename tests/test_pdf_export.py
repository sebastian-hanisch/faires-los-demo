"""PDF: der Bericht wird aus den echten Verdikten jedes Presets gebaut, enthält keine Zeichen außerhalb der Kernschriften und die Zahlen stehen darin."""

import re
import zlib

import pytest

import flo_constants as C
import flo_evaluation as E
from flo_pdf_export import build_report, latin1


def pdf_text(data: bytes) -> str:
    """Text aller (komprimierten) Inhaltsströme, ohne Zusatzbibliothek."""
    out = []
    for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.S):
        try:
            out.append(zlib.decompress(stream).decode("latin-1"))
        except zlib.error:
            out.append(stream.decode("latin-1"))
    return " ".join(m for chunk in out for m in re.findall(r"\((.*?)\) Tj", chunk))


@pytest.mark.parametrize("name", ["48 Gleiche, feste Regel", "Zwei Arten: Los vorab", "Eine Schichtart: die Zusage"])
def test_report_for_a_preset(name):
    s = E.Settings(**C.PRESETS[name])
    res = E.analyse_rule(s, s.regel)
    v = E.team_view_for(res, s.team, s.seed)
    balance = E.verdict_balance(v, s.n)[1]
    which = E.verdict_which_team(v, s.team, s.regel, res.equal_blind, res.cloud, s.n)[1]
    for text in (balance, which, E.ratio_text(v), E.team_names(v), C.RULES[s.regel], C.PRESET_HELP[name]):
        assert "?" not in latin1(text).replace("?", "") and latin1(text).count("?") == text.count("?"), text
    dist = [(z, E.de(100 * a, 1), "0,0") for z, a in enumerate(v.stat.dist) if a > 0.0005]
    data = build_report("Gleiche Chancen, ungleiche Teams", "Test", [("Regel", C.RULES[s.regel])], [("Streuungszahl R", E.ratio_text(v))], dist,
                        [("Experiment 1", balance), ("Experiment 2", which)])
    assert data[:4] == b"%PDF"
    text = pdf_text(data)
    assert "Gleiche Chancen, ungleiche Teams" in text and "Experiment 2" in text
    assert E.de(v.ratio, 2) in text.replace("\\", "")


def test_latin1_replaces_special_characters():
    assert latin1("(n−k)/(n−1) – „x“ ≥ 4 … μ") == '(n-k)/(n-1) - "x" >= 4 ... mu'
    assert latin1("ä ö ü ß") == "ä ö ü ß"
