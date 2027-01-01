"""Sammenligner to nett som har spilt de samme åpningene mot den samme motstanderen.

Bruk: python sammenlign.py "A*.pgn" "B*.pgn" [FRA TIL]
FRA og TIL velger åpninger, for eksempel 1 250.
De to partiene fra samme åpning regnes som én måling, og nettene sammenlignes åpning for åpning.
"""
import glob, math, re, sys
from collections import Counter

import numpy as np


def poeng(monster):
    ut = {}
    for f in sorted(glob.glob(monster)):
        for g in re.split(r"\n(?=\[Event )", open(f).read()):
            h = dict(re.findall(r'\[(\w+) "(.*?)"\]', g))
            if h:
                hvit = h["White"].startswith("Eget nett")
                assert int(h["Round"]) not in ut, f"Runde {h['Round']} finnes to ganger"
                ut[int(h["Round"])] = 0.5 if h["Result"] == "1/2-1/2" else float((h["Result"] == "1-0") == hvit)
    return ut


def elo(p):
    return 400 * math.log10(p / (1 - p))


def par(p, runder):
    return np.array([(p[r] + p[r + 1]) / 2 for r in runder])


if __name__ == "__main__":
    a, b = poeng(sys.argv[1]), poeng(sys.argv[2])
    fra, til = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 4 else (1, 10**9)
    runder = [r for r in sorted(a) if r % 2 and fra <= (r + 1) // 2 <= til and all(q in p for q in (r, r + 1) for p in (a, b))]
    x, y = par(a, runder), par(b, runder)
    for navn, p, z in (("A", a, x), ("B", b, y)):
        n = Counter(p[q] for r in runder for q in (r, r + 1))
        f = 1.96 * z.std(ddof=1) / math.sqrt(len(z))
        print(f"{navn}: {n[1.0]}-{n[0.5]}-{n[0.0]}, {z.mean():.1%}, {elo(z.mean()):+.0f} Elo ({elo(z.mean() - f):+.0f} til {elo(z.mean() + f):+.0f})")
    rng, e = np.random.default_rng(0), []
    for _ in range(10000):
        j = rng.integers(len(x), size=len(x))
        e.append(elo(x[j].mean()) - elo(y[j].mean()))
    d = x - y
    f = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
    print(f"Forskjell A - B: {d.mean():+.1%} av poengene ({d.mean() - f:+.1%} til {d.mean() + f:+.1%}), {elo(x.mean()) - elo(y.mean()):+.0f} Elo "
          f"({np.percentile(e, 2.5):+.0f} til {np.percentile(e, 97.5):+.0f}), {len(runder)} åpninger")
