"""Snakker med Stockfish. `noder` er hvor mange stillinger motoren får undersøke per trekk."""
import os, re, shutil, subprocess

STOCKFISH_19 = os.environ.get("SF19", "/tmp/sf/package/bin/stockfish-19-single.js")
STOCKFISH_16 = os.environ.get("SF16", shutil.which("stockfish") or "/usr/games/stockfish")


class Motor:
    def __init__(self, sti, **valg):
        self.p = subprocess.Popen(["node", sti] if sti.endswith(".js") else [sti], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.navn = [l for l in self.til("uciok") if l.startswith("id name")][0][8:]
        for k, v in {"Threads": 1, "Hash": 16, **valg}.items():
            self.send(f"setoption name {k} value {v}")
        self.nytt_parti()

    def send(self, linje):
        self.p.stdin.write(linje + "\n")
        self.p.stdin.flush()

    def til(self, slutt):
        ut = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("Motoren stoppet")
            ut.append(l.strip())
            if l.startswith(slutt):
                return ut

    def nytt_parti(self):
        self.send("ucinewgame\nisready")
        self.til("readyok")

    def sok(self, stilling, noder):
        """stilling: «fen ...» eller «startpos moves ...». Gir trekk, vurdering i centibonde og brukte noder."""
        self.send(f"position {stilling}\ngo nodes {noder}")
        l = self.til("bestmove")
        cp, brukt = 0, 0
        for q in reversed(l):
            m = re.search(r"score (cp|mate) (-?\d+)", q)
            if m and "bound" not in q:
                cp = int(m[2]) if m[1] == "cp" else (32000 - abs(int(m[2]))) * (1 if int(m[2]) > 0 else -1)
                break
        for q in l:
            m = re.search(r" nodes (\d+)", q)
            brukt = max(brukt, int(m[1])) if m else brukt
        return l[-1].split()[1], cp, brukt

    def stopp(self):
        self.p.kill()
        self.p.wait()
