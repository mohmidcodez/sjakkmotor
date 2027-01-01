"""Har generasjon 3 lært av feilene, eller bare husket dem?

Bruk: python laert_eller_pugget.py
Måler hvor ofte nettene fortsatt gjør en stor feil uten søk i to like store utvalg fra gen3_feil:
stillinger som var med i treningen, og de siste 2 %, som ble holdt utenfor.
Denne målingen ble lagt til etter at partiene var spilt, for å forklare resultatet.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from feil_uten_sok import forventet, nettets_trekk, vurder_trekk

NETT = ["gen3.pt", "kontroll3.pt", "gen2.pt"]

if __name__ == "__main__":
    q = np.load("gen3_feil/feil.npz")
    antall = len(q["b"])
    grense = int(antall * 0.98)  # samme deling som i tren.py
    trent = np.sort(np.random.default_rng(1).choice(grense, antall - grense, replace=False))
    for navn, j in (("holdt utenfor", np.arange(grense, antall)), ("brukt i trening", trent)):
        B = q["b"][j]
        trekk = np.array([q["t"][j].astype(int)] + [nettets_trekk(f, B) for f in NETT]).T
        with ProcessPoolExecutor(4) as ex:
            deler = ex.map(vurder_trekk, [(B[i::16], trekk[i::16]) for i in range(16)])
            r = np.array([y for d in deler for y in d], float)
        stor = forventet(r.max(1, keepdims=True)) - forventet(r) >= 0.10
        print(f"{navn}, {len(r)} stillinger:", ", ".join(f"{n} {s:.1%}" for n, s in zip(["fasit"] + NETT, stor.mean(0))))
        d = stor[:, 1].astype(float) - stor[:, 2]
        f = 1.96 * d.std(ddof=1) / len(d) ** 0.5
        print(f"  gen3 mot kontroll3: {d.mean():+.1%} (95 %: {d.mean() - f:+.1%} til {d.mean() + f:+.1%})", flush=True)
