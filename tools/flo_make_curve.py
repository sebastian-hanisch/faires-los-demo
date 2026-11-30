"""Erzeugt flo_curve.json (Experiment 4). Mit --check wird neu gerechnet und mit der Datei verglichen (deterministisch: eigener Zufallsgenerator,
ganzzahlige Rechnung). Laufzeit einige Minuten; ausgeführt mit `python tools/flo_make_curve.py [--check]` aus dem Demo-Ordner."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import flo_curve as K  # noqa: E402


def main(argv):
    start = time.perf_counter()

    def progress(n, point):
        print(f"n = {n}: vorab {point['vorab']}  dr {point['dr']}  ({time.perf_counter() - start:.0f} s)", flush=True)

    new = K.compute_curve(progress=progress)
    if "--check" in argv:
        old = K.load_curve()
        problems = []
        for n, point in new["points"].items():
            stored = old["points"].get(n)
            if stored is None:
                problems.append(f"n = {n} fehlt in der Datei")
                continue
            for rule in ("vorab", "dr"):
                for team, value in point[rule].items():
                    if abs(value["value"] - stored[rule][team]["value"]) > 1e-5 or abs(value["se"] - stored[rule][team]["se"]) > 1e-5:
                        problems.append(f"n = {n}, {rule}, {team}: neu {value}, gespeichert {stored[rule][team]}")
        if sorted(old["points"]) != sorted(new["points"]):
            problems.append("andere Menge von n")
        for p in problems:
            print("FEHLER:", p)
        print(f"{len(new['points'])} Punkte geprüft, {len(problems)} Fehler")
        return 1 if problems else 0
    K.CURVE_FILE.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben: {K.CURVE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
