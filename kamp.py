"""Spiller en kamp der begge får undersøke like mange stillinger per trekk.

Bruk: python kamp.py NETT.pt PARTIER NODER [--mot 19|16] [--motnoder N] [--ut FIL.pgn] [--aapninger FIL] [--fra NR]
Hver åpning spilles to ganger, én gang med hver farge. --fra hopper over de første partiene, så en lang kamp kan deles opp. Ingen partier avbrytes på vurdering:
de spilles til matt, patt, tre like stillinger, 50 trekk eller for lite materiell.
"""
import argparse, json, math, os
from concurrent.futures import ProcessPoolExecutor

import chess, chess.pgn
import numpy as np

from uci import STOCKFISH_16, STOCKFISH_19, Motor

APNINGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aapninger.txt")


def lag_aapninger(antall, fro=1):
    """Åtte halvtrekk, trukket blant Stockfish 19 sine fem beste, og jevne etter grundig søk."""
    rng, m, ut = np.random.default_rng(fro), Motor(STOCKFISH_19, MultiPV=5), []
    while len(ut) < antall:
        b = chess.Board()
        for _ in range(8):
            m.send(f"position fen {b.fen()}\ngo nodes 5000")
            best = {}
            for q in m.til("bestmove"):
                o = q.split()
                if " pv " in q and " cp " in q and "bound" not in q:
                    best[int(o[o.index("multipv") + 1])] = (o[o.index("pv") + 1], int(o[o.index("cp") + 1]))
            topp = max(v for _, v in best.values())
            valg = [t for t, v in best.values() if topp - v <= 50]
            b.push_uci(valg[rng.integers(len(valg))])
        m.send("setoption name MultiPV value 1")
        cp = m.sok("fen " + b.fen(), 50000)[1]
        m.send("setoption name MultiPV value 5")
        l = " ".join(t.uci() for t in b.move_stack)
        if abs(cp) <= 40 and l not in ut:
            ut.append(l)
    m.stopp()
    return ut


def parti(oppgave):
    nettfil, nr, aapning, hvit, noder, mot, motnoder = oppgave
    from sok import Spiller
    try:
        import onnxruntime
        from rask import last_vurdering
    except ImportError:
        from sok import last_vurdering
    global SPILLER
    if "SPILLER" not in globals():
        SPILLER = Spiller(last_vurdering(nettfil)) if nettfil else None
    if SPILLER:
        SPILLER.nytt_parti()
    m = Motor({"19": STOCKFISH_19, "16": STOCKFISH_16}[mot])
    b, brukt = chess.Board(), {"vi": [], "sf": []}
    for t in aapning.split():
        b.push_uci(t)
    while not b.is_game_over(claim_draw=False) and not b.is_repetition(3) and b.halfmove_clock < 100:
        if (b.turn == chess.WHITE) == hvit:
            t, _, n = SPILLER.velg(b, noder)
            brukt["vi"].append(n)
        else:
            u, _, n = m.sok("startpos moves " + " ".join(q.uci() for q in b.move_stack), motnoder)
            t = chess.Move.from_uci(u)
            brukt["sf"].append(n)
        if t not in b.legal_moves:
            raise RuntimeError(f"Ulovlig trekk {t} i {b.fen()}")
        b.push(t)
    navn = m.navn
    m.stopp()
    res = b.result(claim_draw=False)
    res = "1/2-1/2" if res == "*" else res
    g = chess.pgn.Game.from_board(b)
    a = [f"Eget nett ({noder} stillinger)", f"{navn} ({motnoder} stillinger)"]
    g.headers.update(Event="Like mange stillinger", Round=str(nr + 1), White=a[0 if hvit else 1], Black=a[1 if hvit else 0], Result=res)
    poeng = 0.5 if res == "1/2-1/2" else float((res == "1-0") == hvit)
    return poeng, str(g), {k: (float(np.mean(v)), max(v)) if v else (0, 0) for k, v in brukt.items()}


def elo(p):
    return 400 * math.log10(p / (1 - p)) if 0 < p < 1 else math.copysign(math.inf, p - 0.5)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("nett"); a.add_argument("partier", type=int); a.add_argument("noder", type=int)
    a.add_argument("--mot", default="19"); a.add_argument("--motnoder", type=int); a.add_argument("--ut", default="kamp.pgn")
    a.add_argument("--aapninger", default=APNINGER); a.add_argument("--fra", type=int, default=0)
    a = a.parse_args()
    if a.aapninger == APNINGER and not os.path.exists(APNINGER):
        with ProcessPoolExecutor(4) as ex:
            l = sorted({q for d in ex.map(lag_aapninger, [30] * 4, range(1, 5)) for q in d})
        np.random.default_rng(0).shuffle(l)
        open(APNINGER, "w").write("\n".join(l[:100]))
    aap = open(a.aapninger).read().split("\n")
    motn = a.motnoder or a.noder
    oppg = [(a.nett, i, aap[(i // 2) % len(aap)], i % 2 == 0, a.noder, a.mot, motn) for i in range(a.fra, a.fra + a.partier)]
    with ProcessPoolExecutor(4) as ex:
        r = []
        with open(a.ut, "w") as f:
            for q in ex.map(parti, oppg):
                r.append(q)
                f.write(q[1] + "\n\n")
                f.flush()
                if len(r) % 20 == 0:
                    print(len(r), "partier,", sum(x[0] for x in r), "poeng", flush=True)
    p = np.array([q[0] for q in r])
    # Usikkerhet: de to partiene fra samme åpning regnes som ett par
    par = p[: len(p) // 2 * 2].reshape(-1, 2).mean(1)
    f = 1.96 * par.std(ddof=1) / math.sqrt(len(par)) if len(par) > 1 else 0.5
    S = p.mean()
    s = dict(mot=a.mot, noder=a.noder, motnoder=motn, partier=len(p), seier=int((p == 1).sum()), remis=int((p == 0.5).sum()), tap=int((p == 0).sum()),
             poeng=round(float(S), 3), elo=[round(elo(x)) if 0 < x < 1 else None for x in (S, S - f, S + f)],
             stillinger_per_trekk={k: [round(float(np.mean([q[2][k][0] for q in r])), 1), int(max(q[2][k][1] for q in r))] for k in ("vi", "sf")})
    print(json.dumps(s, ensure_ascii=False))
    json.dump(s, open(a.ut.replace(".pgn", ".json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
