"""Måler hvor mye hvert nett taper på trekkene sine når det ikke får søke.

Bruk: python feil_uten_sok.py DATAMAPPER NETT.pt [NETT.pt ...] [--antall 1200] [--alle]
Flere datamapper skilles med komma. Uten --alle brukes bare jevne stillinger, der ingen er klart foran.
Bruker de siste 2 % av hver datafil, som aldri er brukt i trening. Stockfish 19 vurderer hvert trekk
med 20 000 stillinger. Tapet er forskjellen til det beste av trekkene som sammenlignes. Fasiten er med
i sammenligningen, så vi også ser hvor god den er.
"""
import argparse, glob, math
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

from nett import kod_trekk
from rask import last_vurdering
from uci import STOCKFISH_19, Motor


def brett(x):
    """Gjør en kodet stilling om til et brett. Spilleren som skal trekke, blir alltid hvit."""
    b = chess.Board(None)
    for felt in range(64):
        if x[felt]:
            b.set_piece_at(felt, chess.Piece((int(x[felt]) - 1) % 6 + 1, bool(x[felt] <= 6)))
    b.turn = chess.WHITE
    b.set_castling_fen("".join(s for i, s in enumerate("KQkq") if int(x[64]) >> i & 1) or "-")
    if x[65]:
        b.ep_square = chess.square(int(x[65]) - 1, 5)
    return b


def lovlige(b):
    return {kod_trekk(t, True): t for t in b.legal_moves if t.promotion in (None, chess.QUEEN)}


def nettets_trekk(fil, B):
    vurder = last_vurdering(fil)
    p = np.concatenate([vurder(B[i:i + 200])[0] for i in range(0, len(B), 200)])
    ut = []
    for q, x in zip(p, B):
        l = list(lovlige(brett(x)))
        ut.append(l[int(np.argmax(q[l]))])
    return ut


def vurder_trekk(oppgave):
    m, ut = Motor(STOCKFISH_19), []
    for x, trekk in zip(*oppgave):
        b, verdi = brett(x), {}
        l = lovlige(b)
        if trekk[0] not in l:  # fasiten forvandler til noe annet enn dronning
            continue
        for t in set(trekk):
            c = b.copy()
            c.push(l[t])
            if c.is_game_over():
                verdi[t] = 1000 if c.is_checkmate() else 0
            else:
                verdi[t] = -np.clip(m.sok("fen " + c.fen(), 20000)[1], -1000, 1000)
        ut.append([verdi[t] for t in trekk])
    m.stopp()
    return ut


def forventet(cp):
    return 1 / (1 + np.exp(-cp / 200))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("data"); a.add_argument("nett", nargs="+")
    a.add_argument("--antall", type=int, default=1200); a.add_argument("--alle", action="store_true")
    a = a.parse_args()
    B, T, V = [], [], []
    for f in sorted(f for m in a.data.split(",") for f in glob.glob(m + "/*.npz")):
        q = np.load(f)
        n = int(len(q["b"]) * 0.98)
        B.append(q["b"][n:]); T.append(q["t"][n:]); V.append(q["v"][n:])
    B, T, V = (np.concatenate(x) for x in (B, T, V))
    grense = 10**6 if a.alle else 300
    j = np.random.default_rng(8).permutation(np.flatnonzero(np.abs(V.astype(int)) < grense))[:a.antall]
    trekk = np.array([T[j].astype(int)] + [nettets_trekk(f, B[j]) for f in a.nett]).T
    with ProcessPoolExecutor(4) as ex:
        r = np.array([y for d in ex.map(vurder_trekk, [(B[j][i::16], trekk[i::16]) for i in range(16)]) for y in d], float)
    tap = r.max(1, keepdims=True) - r
    stor = forventet(r.max(1, keepdims=True)) - forventet(r) >= 0.10
    for i, navn in enumerate(["fasit"] + a.nett):
        print(f"{navn}: {len(r)} stillinger, taper {tap[:, i].mean():.0f} centibonde i snitt, over 100 i {(tap[:, i] > 100).mean():.1%}, "
              f"minst 0,10 forventet poeng i {stor[:, i].mean():.1%}")
    for i in range(2, len(a.nett) + 1):  # parvis, siden alle nettene får de samme stillingene
        d = stor[:, 1].astype(float) - stor[:, i]
        f = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
        print(f"{a.nett[0]} mot {a.nett[i - 1]}: {d.mean():+.2%} store feil (95 %: {d.mean() - f:+.2%} til {d.mean() + f:+.2%})")
