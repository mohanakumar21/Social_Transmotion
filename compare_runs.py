import csv
import os
import sys

ADOPT_BEST = 0.298                   # best validation at least 0.01 below the first run (0.3082)
ADOPT_E19, ADOPT_E19_BEST = 0.319, 0.313   # or clearly less overfitting at epoch 19 with a no-worse best


def load(arg):
    path = arg if arg.endswith(".csv") else os.path.join("experiments", arg, "metrics.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return os.path.basename(os.path.dirname(path)) if not arg.endswith(".csv") else os.path.basename(path), \
        [float(r["val_aswaee"]) for r in rows]


print(f"{'run':<34s} {'epochs':>6s} {'best val':>9s} {'at epoch':>9s} {'val@9':>8s} {'val@19':>8s}  verdict")
for arg in sys.argv[1:]:
    name, vals = load(arg)
    best = min(vals)
    v9 = f"{vals[9]:.4f}" if len(vals) > 9 else "-"
    v19 = vals[19] if len(vals) > 19 else None
    ok = best <= ADOPT_BEST or (v19 is not None and v19 <= ADOPT_E19 and best <= ADOPT_E19_BEST)
    verdict = "ADOPT (passes the rule)" if ok else "no clear gain"
    print(f"{name:<34s} {len(vals):6d} {best:9.4f} {vals.index(best):9d} {v9:>8s} "
          f"{('-' if v19 is None else format(v19, '.4f')):>8s}  {verdict}")