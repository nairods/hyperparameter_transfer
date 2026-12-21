"""Write the per-arm parametrisation table of docs/derivations.md from hpt.parametrization.

python -m analysis.rules_table           # rewrite the table between the markers in the doc
python -m analysis.rules_table --check   # exit 1 if the doc table differs from the code (used by tests)
"""
import argparse
import os
import sys

from hpt.parametrization import get_tensor_rule

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(PROJECT_DIR, "docs", "derivations.md")
START, END = "<!-- rules-table:start -->", "<!-- rules-table:end -->"
ARMS = ["sp", "sp_sqrtD", "mup", "umup", "std_lecun", "std_glorot", "std_torch"]
WIDTHS = (64, 1024)
D_BASE, N_IN, N_OUT = 64, 16, 5


def shapes(width):
    return [("input", N_IN, width), ("hidden", width, width), ("output", width, N_OUT)]


def fmt(v):
    return "0" if v == 0 else f"{v:.4g}"


def table():
    lines = ["| arm | role | σ (stored std) D=64 / 1024 | m (multiplier) D=64 / 1024 | "
             "c (kernel LR mult) D=64 / 1024 | init |",
             "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for i, role in enumerate(("input", "hidden", "output")):
            rs = [get_tensor_rule(arm, role, *shapes(w)[i][1:], w, D_BASE) for w in WIDTHS]
            dist = rs[0].dist + (", bias U" if rs[0].bias_init_std else "")
            lines.append(f"| {arm} | {role} | " + " | ".join(
                " / ".join(fmt(getattr(r, k)) for r in rs) for k in ("init_std", "multiplier", "lr_mult"))
                + f" | {dist} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    doc = open(DOC).read()
    i, j = doc.index(START) + len(START), doc.index(END)
    new = "\n" + table() + "\n"
    if a.check:
        ok = doc[i:j] == new
        print("rules table up to date" if ok else "rules table differs from hpt.parametrization")
        sys.exit(0 if ok else 1)
    with open(DOC, "w") as f:
        f.write(doc[:i] + new + doc[j:])
    print("wrote table to", DOC)


if __name__ == "__main__":
    main()
