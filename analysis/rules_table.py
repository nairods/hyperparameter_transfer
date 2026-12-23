"""Write the per-arm parametrisation table of docs/derivations.md from hpt.parametrization.

Reads no sweep: the table is generated from the code (hpt.parametrization.get_tensor_rule), so the
documented init std / multiplier / LR multiplier of every arm can never drift from what training
uses. For each arm and layer role it lists the values at D=64 (= d_base) and D=1024 for the
jet-tagging MLP (16 inputs, 5 classes). The table lives between the START / END markers in the doc.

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
WIDTHS = (64, 1024)                   # the two widths shown in each cell ("D=64 / 1024")
D_BASE, N_IN, N_OUT = 64, 16, 5       # base width; input features and classes of the jet dataset


def shapes(width):
    """(role, fan_in, fan_out) of the three dense layers of the depth-3 MLP at this width."""
    return [("input", N_IN, width), ("hidden", width, width), ("output", width, N_OUT)]


def fmt(v):
    """Format a rule value with 4 significant digits (exact zero as "0")."""
    return "0" if v == 0 else f"{v:.4g}"


def table():
    """Return the Markdown table (header + one row per arm and role) as a string."""
    lines = ["| arm | role | σ (stored std) D=64 / 1024 | m (multiplier) D=64 / 1024 | "
             "c (kernel LR mult) D=64 / 1024 | init |",
             "|---|---|---|---|---|---|"]
    for arm in ARMS:
        for i, role in enumerate(("input", "hidden", "output")):
            # the TensorRule of this layer at each of the two widths
            rules = [get_tensor_rule(arm, role, *shapes(w)[i][1:], w, D_BASE) for w in WIDTHS]
            dist = rules[0].dist + (", bias U" if rules[0].bias_init_std else "")
            lines.append(f"| {arm} | {role} | " + " | ".join(
                " / ".join(fmt(getattr(rule, k)) for rule in rules)
                for k in ("init_std", "multiplier", "lr_mult"))
                + f" | {dist} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    with open(DOC) as f:
        doc = f.read()
    # character range of the current table, strictly between the two markers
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
