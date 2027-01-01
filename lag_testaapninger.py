"""Lager 500 nye åpninger til testen av en generasjon.

Bruk: python lag_testaapninger.py NAVN FRØ [DATAMAPPE ...]     (gen2 ble laget med frø 101)
Alle åpningene gir ulike stillinger. De finnes ikke i tidligere åpningsfiler, og heller ikke i
treningsdataene i mappene som oppgis. Kandidatene lagres, så utvalget kan gjøres på nytt når mer treningsdata er klar.
"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

from kamp import lag_aapninger
from nett import kod_brett


def stilling(l):
    b = chess.Board()
    for t in l.split():
        b.push_uci(t)
    return kod_brett(b).tobytes()


if __name__ == "__main__":
    navn, fro = sys.argv[1], int(sys.argv[2])
    ut, kandidater = f"aapninger_{navn}.txt", f"kandidater_{navn}.txt"
    if not os.path.exists(kandidater):
        with ProcessPoolExecutor(4) as ex:
            l = sorted({q for d in ex.map(lag_aapninger, [140] * 4, range(fro, fro + 4)) for q in d})
        open(kandidater, "w").write("\n".join(l))
    brukt = {stilling(l) for f in glob.glob("aapninger*.txt") if f != ut for l in open(f).read().split("\n")}
    kand = {stilling(l): l for l in open(kandidater).read().split("\n")}
    for m in sys.argv[3:]:
        for f in glob.glob(m + "/*.npz"):
            brukt |= {s for x in np.load(f)["b"] if (s := x.tobytes()) in kand}
    l = sorted(v for k, v in kand.items() if k not in brukt)
    np.random.default_rng(2).shuffle(l)
    print(len(kand), "ulike stillinger,", len(kand) - len(l), "tatt ut, bruker", min(500, len(l)))
    assert len(l) >= 500
    open(ut, "w").write("\n".join(l[:500]))
