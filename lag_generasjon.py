"""Lager stillinger til neste generasjon: nettet spiller mot Stockfish 19, og Stockfish 16 setter fasit.

Bruk: python lag_generasjon.py NETT.pt MAPPE MINUTTER [NODER]
Nettet spiller uten søk, så det gjør flere feil enn i en kamp. Da får neste generasjon se stillingene
som oppstår etter dens egne feil. Fasit og filformat er som i lag_data.py. Partiene starter med
tilfeldige trekk, og bruker ikke åpningene fra aapninger.txt, som er satt av til testing.
"""
import os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

from nett import kod_brett, kod_trekk, lag_nett
from uci import STOCKFISH_16, STOCKFISH_19, Motor

SAMTIDIG = 128      # partier som spilles side om side, slik at nettet kan vurdere mange stillinger på én gang
TEMPERATUR = 0.5    # lavere betyr at nettet oftere velger trekket det liker best
egen = threading.local()


def motor(navn, sti):
    if not hasattr(egen, navn):
        setattr(egen, navn, Motor(sti))
    return getattr(egen, navn)


def nytt_parti(rng):
    while True:
        b = chess.Board()
        for _ in range(rng.integers(2, 12)):
            if b.is_game_over():
                break
            lovlige = list(b.legal_moves)
            b.push(lovlige[rng.integers(len(lovlige))])
        if not b.is_game_over():
            return b, bool(rng.integers(2))  # brettet, og om nettet har hvit


def main(nettfil, mappe, minutter, noder=400, motnoder=100):
    d = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.load(nettfil, map_location=d)
    nett = lag_nett(**q["form"]).to(d)
    nett.load_state_dict(q["vekter"])
    nett.eval()
    rng = np.random.default_rng([2027, int(time.time())])
    partier, B, T, V = [nytt_parti(rng) for _ in range(SAMTIDIG)], [], [], []
    slutt = time.time() + minutter * 60
    with ThreadPoolExecutor(os.cpu_count()) as ex, torch.inference_mode():
        while time.time() < slutt:
            fasit = list(ex.map(lambda p: motor("dommer", STOCKFISH_16).sok("fen " + p[0].fen(), noder)[:2], partier))
            koder = np.stack([kod_brett(b) for b, _ in partier])
            for (b, _), (t, cp), k in zip(partier, fasit, koder):
                B.append(k); T.append(kod_trekk(chess.Move.from_uci(t), b.turn)); V.append(np.clip(cp, -3000, 3000))
            vi = [i for i, (b, hvit) in enumerate(partier) if b.turn == hvit]
            sf = [i for i in range(SAMTIDIG) if i not in set(vi)]
            trekk = dict(zip(sf, ex.map(lambda i: chess.Move.from_uci(motor("mot", STOCKFISH_19).sok("fen " + partier[i][0].fen(), motnoder)[0]), sf)))
            if vi:
                p = nett(torch.from_numpy(koder[vi]).to(d))[0].float().cpu().numpy()
                for i, x in zip(vi, p):
                    b = partier[i][0]
                    lovlige = [t for t in b.legal_moves if t.promotion in (None, chess.QUEEN)]
                    l = np.array([x[kod_trekk(t, b.turn)] for t in lovlige], float) / TEMPERATUR
                    s = np.exp(l - l.max())
                    trekk[i] = lovlige[rng.choice(len(lovlige), p=s / s.sum())]
            for i, (b, _) in enumerate(partier):
                b.push(trekk[i])
                ferdig = b.is_game_over() or b.can_claim_draw() or b.ply() >= 220
                if ferdig or (abs(fasit[i][1]) > 1500 and rng.random() < 0.2):
                    partier[i] = nytt_parti(rng)
    Path(mappe).mkdir(parents=True, exist_ok=True)
    # Stillinger fra samme parti skal ligge samlet, så de siste 2 % som brukes til kontroll nesten ikke deler partier med resten
    r = np.arange(len(B)).reshape(-1, SAMTIDIG).T.ravel()
    np.savez_compressed(Path(mappe) / f"{int(time.time())}.npz", b=np.array(B, np.uint8)[r], t=np.array(T, np.int16)[r], v=np.array(V, np.int16)[r])
    print(len(B), "stillinger", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), *(int(x) for x in sys.argv[4:5]))
    os._exit(0)  # motorene i trådene lukkes sammen med programmet
