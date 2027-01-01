"""Lager treningsstillinger: Stockfish 16 spiller mot seg selv og setter fasit på hver stilling.

Bruk: python lag_data.py MAPPE MINUTTER [NODER]
Partiene starter med tilfeldige trekk, og av og til spilles et tilfeldig trekk, slik at nettet
også ser stillinger der noen har gjort feil. Fasiten er alltid trekket Stockfish ville valgt.
"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

from nett import kod_brett, kod_trekk
from uci import STOCKFISH_16, Motor


def arbeid(oppgave):
    mappe, nr, minutter, noder = oppgave
    rng, motor = np.random.default_rng([2026, nr, int(time.time())]), Motor(STOCKFISH_16)
    slutt, B, T, V = time.time() + minutter * 60, [], [], []
    while time.time() < slutt:
        brett = chess.Board()
        for _ in range(rng.integers(2, 12)):
            lovlige = list(brett.legal_moves)
            if not lovlige:
                break
            brett.push(lovlige[rng.integers(len(lovlige))])
        while not brett.is_game_over() and not brett.can_claim_draw() and brett.ply() < 220:
            trekk, cp, _ = motor.sok("fen " + brett.fen(), noder)
            t = chess.Move.from_uci(trekk)
            B.append(kod_brett(brett)); T.append(kod_trekk(t, brett.turn)); V.append(np.clip(cp, -3000, 3000))
            if abs(cp) > 1500 and rng.random() < 0.2:  # avgjorte partier trenger ikke spilles helt ut
                break
            if rng.random() < 0.12:
                lovlige = list(brett.legal_moves)
                t = lovlige[rng.integers(len(lovlige))]
            brett.push(t)
    motor.stopp()
    np.savez_compressed(Path(mappe) / f"{int(time.time())}_{nr}.npz", b=np.array(B, np.uint8), t=np.array(T, np.int16), v=np.array(V, np.int16))
    return len(B)


if __name__ == "__main__":
    mappe, minutter, noder = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 400
    Path(mappe).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        print(sum(ex.map(arbeid, [(mappe, i, minutter, noder) for i in range(4)])), "stillinger")
