"""Finner stillingene der nettet gjør en stor feil, og lager grundigere fasit for dem.

Bruk: python finn_feil.py NETT.pt DATAMAPPE UTMAPPE [MAKS_DELER]
For hver stilling velger nettet et trekk uten søk. Er det et annet enn fasiten, sjekker Stockfish raskt
hva trekket koster. Ser det ut som en stor feil, sjekkes stillingen på nytt med et grundig søk.
Utmappen får to mapper: `feil` med de bekreftede feilene, og `tilfeldig` med like mange tilfeldige
stillinger fra samme sted og med like grundig fasit. Den siste er til kontrollen.
De siste 2 % av hver datafil brukes ikke, så de kan brukes til å måle nettene etterpå.
"""
import glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from feil_uten_sok import brett, lovlige
from nett import kod_trekk, lag_nett
from uci import STOCKFISH_16, Motor

RASKT, GRUNDIG = 400, 5000   # stillinger Stockfish får undersøke
GRENSE = 0.10                # tap i forventet poeng som regnes som en stor feil
DEL = 20000                  # stillinger per del
ARBEIDERE = 4


def poeng(cp):
    return 1 / (1 + np.exp(-np.clip(cp, -3000, 3000) / 200))


def motor():
    global M
    if "M" not in globals():
        M = Motor(STOCKFISH_16)
    return M


def grundig(b):
    t, cp, _ = motor().sok("fen " + b.fen(), GRUNDIG)
    return kod_trekk(b.parse_uci(t), True), int(np.clip(cp, -3000, 3000))


def let(oppgave):
    """Gir (nummer, trekk, vurdering) for stillingene der nettet gjør en bekreftet stor feil."""
    ut = []
    for i, x, fasit, cp, forslag in zip(*oppgave):
        b = brett(x)
        l = lovlige(b)
        valgt = next((t for t in forslag if t in l), None)
        if valgt is None or valgt == fasit:
            continue
        uci = l[valgt].uci()
        if poeng(cp) - poeng(motor().sok("fen " + b.fen(), f"{RASKT} searchmoves {uci}")[1]) < GRENSE:
            continue
        t, v = grundig(b)
        if t != valgt and poeng(v) - poeng(motor().sok("fen " + b.fen(), f"{GRUNDIG} searchmoves {uci}")[1]) >= GRENSE:
            ut.append((i, t, v))
    return ut


def ny_fasit(oppgave):
    return [(i, *grundig(brett(x))) for i, x in zip(*oppgave)]


def main(nettfil, data, ut, maks=None):
    d = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.load(nettfil, map_location=d)
    nett = lag_nett(**q["form"]).to(d)
    nett.load_state_dict(q["vekter"])
    nett.eval()
    B, T, V = [], [], []
    for f in sorted(glob.glob(data + "/*.npz")):
        z = np.load(f)
        n = int(len(z["b"]) * 0.98)
        B.append(z["b"][:n]); T.append(z["t"][:n]); V.append(z["v"][:n])
    B, T, V = (np.concatenate(x) for x in (B, T, V))
    rekke = np.random.default_rng(3).permutation(len(B))
    deler = [rekke[i:i + DEL] for i in range(0, len(rekke) - DEL + 1, DEL)][:maks]
    for m in ("feil", "tilfeldig"):
        os.makedirs(f"{ut}/{m}", exist_ok=True)
    with ProcessPoolExecutor(ARBEIDERE) as ex:
        delt = lambda *x: [[y[i::ARBEIDERE * 4] for y in x] for i in range(ARBEIDERE * 4)]
        for nr, j in enumerate(deler):
            if os.path.exists(f"{ut}/feil/{nr:03d}.npz"):
                continue
            start = time.time()
            with torch.inference_mode():
                p = [nett(torch.from_numpy(B[j[i:i + 500]]).to(d))[0].topk(8).indices.cpu().numpy() for i in range(0, len(j), 500)]
            funn = [r for x in ex.map(let, delt(j, B[j], T[j], V[j].astype(float), np.concatenate(p))) for r in x]
            valg = np.random.default_rng([4, nr]).choice(j, len(funn), replace=False)
            kontroll = [r for x in ex.map(ny_fasit, delt(valg, B[valg])) for r in x]
            for m, r in (("tilfeldig", kontroll), ("feil", funn)):  # `feil` skrives sist, for den viser at delen er ferdig
                i, t, v = (np.array(x) for x in zip(*r))
                np.savez_compressed(f"{ut}/{m}/{nr:03d}.npz", b=B[i], t=t.astype(np.int16), v=v.astype(np.int16))
            print(f"Del {nr + 1} av {len(deler)}: {len(funn)} store feil i {len(j)} stillinger, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(x) for x in sys.argv[4:5]))
