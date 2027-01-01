"""Spiller testen av en generasjon mot kontrollen, i korte økter. Kjør til alle 1 000 er spilt med hvert nett.

Bruk: python spill_plan.py SEKUNDER NETT KONTROLL     (for eksempel 500 gen2 kontroll2)
Partiene havner i mappen NETTtest, og åpningene hentes fra aapninger_NETT.txt.
Partiene spilles i fast rekkefølge. Når tiden er ute, startes ingen nye partier, men de som er i gang
spilles ferdig og lagres. Hvert nett får sin egen gruppe med prosesser, så de aldri blandes.
"""
import glob, os, re, sys, time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from kamp import parti

RUNDER = [r for i in range(5) for f in (i * 100, 500 + i * 100) for r in range(f, f + 100)]


def spilte(mappe, navn):
    t = "\n".join(open(f).read() for f in glob.glob(f"{mappe}/{navn}_*.pgn"))
    # Et parti teller bare hvis resultatet også står til slutt, altså at hele partiet er skrevet
    return {int(r) - 1 for r, res in re.findall(r'\[Round "(\d+)"\].*?\[Result "([^"]+)"\]\n(?:\[[^\n]*\n)*\n.*?\2\s*(?=\n\[Event|\Z)', t, re.S)}


if __name__ == "__main__":
    sekunder, nett = float(sys.argv[1]), sys.argv[2:4]
    mappe = f"{nett[0]}test"
    os.makedirs(mappe, exist_ok=True)
    aap = open(f"aapninger_{nett[0]}.txt").read().split("\n")
    for navn in nett:
        slutt = time.time() + sekunder / 2
        ferdige = spilte(mappe, navn)
        igjen = iter([r for r in RUNDER if r not in ferdige])
        n, mest = 0, 0
        with ProcessPoolExecutor(4) as ex, open(f"{mappe}/{navn}_rest.pgn", "a") as f:
            ny = lambda r: ex.submit(parti, (f"{navn}.pt", r, aap[r // 2], r % 2 == 0, 100, "19", 100 if r < 500 else 500))
            gaar = {ny(r) for _, r in zip(range(4), igjen)}
            while gaar:
                ferdig, gaar = wait(gaar, return_when=FIRST_COMPLETED)
                for q in ferdig:
                    _, pgn, brukt = q.result()
                    f.write(pgn + "\n\n"); f.flush()
                    n, mest = n + 1, max(mest, brukt["vi"][1])
                    if time.time() < slutt and (r := next(igjen, None)) is not None:
                        gaar.add(ny(r))
        print(navn, "spilte", n, "nye, totalt", len(spilte(mappe, navn)), "av 1000, vi brukte høyst", mest, "stillinger", flush=True)
