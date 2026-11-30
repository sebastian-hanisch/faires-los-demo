"""PDF-Bericht zur aktuellen Einstellung (fpdf2, Kernschriften: nur Latin-1; Sonderzeichen werden ersetzt)."""

from fpdf import FPDF

REPLACEMENTS = {
    "−": "-", "–": "-", "—": "-", "…": "...", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'", "≈": "etwa ", "≤": "<=", "≥": ">=",
    "μ": "mu", "∏": "Produkt ", "Σ": "Summe ", "→": "->", "±": "+/-", "×": "x", "€": "EUR", "𝑛": "n", "ᵢ": "i",
}


def latin1(text: str) -> str:
    """Text für die Kernschriften: bekannte Zeichen ersetzen, alles Übrige außerhalb von Latin-1 als '?' (der Test prüft, dass keines vorkommt)."""
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def plain(markdown: str) -> str:
    """Fett-Markierungen entfernen."""
    return markdown.replace("**", "")


def build_report(title: str, intro: str, settings_rows, metric_rows, dist_rows, verdicts) -> bytes:
    """settings_rows/metric_rows: [(Bezeichnung, Wert)], dist_rows: [(Z, Anteil dieses Los, Anteil unabhängig)], verdicts: [(Überschrift, Text)]."""
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.epw

    def line(text, size=10, style="", gap=0.0):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(width, size * 0.5, latin1(plain(text)), new_x="LMARGIN", new_y="NEXT")
        if gap:
            pdf.ln(gap)

    line(title, 15, "B", 2)
    line(intro, 10, "", 3)
    line("Einstellungen", 12, "B", 1)
    for label, value in settings_rows:
        line(f"{label}: {value}")
    pdf.ln(3)
    line("Ergebnis für das gewählte Team", 12, "B", 1)
    for label, value in metric_rows:
        line(f"{label}: {value}")
    pdf.ln(3)
    line("Verteilung der Zahl unbeliebter Schichten im Team", 12, "B", 1)
    pdf.set_font("Helvetica", "B", 9)
    for text, w in (("Zahl", 25), ("dieses Los (%)", 45), ("unabhängig gewürfelt (%)", 55)):
        pdf.cell(w, 5, latin1(text), border=1)
    pdf.ln(5)
    pdf.set_font("Helvetica", "", 9)
    for z, a, b in dist_rows:
        for text, w in ((str(z), 25), (a, 45), (b, 55)):
            pdf.cell(w, 4.5, latin1(text), border=1)
        pdf.ln(4.5)
    pdf.ln(3)
    line("Verdikte", 12, "B", 1)
    for head, text in verdicts:
        line(head, 10, "B")
        line(text, 10, "", 2)
    line("Alle Chancen, Personen und Teams sind ausgedacht.", 8, "I")
    return bytes(pdf.output())
