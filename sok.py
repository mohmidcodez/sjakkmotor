"""Trevalgsøk (PUCT, som i AlphaZero): bruker nettets forslag til å velge hvilke trekk som undersøkes.

Hvert søk vurderer høyst `noder` stillinger, telt likt som hos Stockfish: én stilling, én node.
"""
import math

import chess
import numpy as np

from nett import kod_brett, kod_trekk


class Node:
    __slots__ = ("trekk", "P", "N", "W", "barn", "verdi")

    def __init__(self, verdi, trekk=(), P=()):
        self.verdi, self.trekk, self.P = verdi, trekk, np.asarray(P, float)
        self.N, self.W, self.barn = np.zeros(len(trekk)), np.zeros(len(trekk)), [None] * len(trekk)


class Spiller:
    """vurder: tar (n, 66) brett og gir trekkpoeng (n, 4096) og logit for forventet poeng (n,)."""

    def __init__(self, vurder, c=1.6, fpu=0.25, temperatur=1.3):
        self.vurder, self.c, self.fpu, self.temperatur = vurder, c, fpu, temperatur
        self.brukt = 0
        self.forrige = None  # treet fra forrige trekk. Stockfish husker også tidligere søk i samme parti.

    def nytt_parti(self):
        self.forrige = None

    def gjenbruk(self, brett):
        """Finner stillingen i forrige tre, hvis motstanderens trekk var med der."""
        if self.forrige is None or len(brett.move_stack) < 2:
            return None
        node, lengde = self.forrige
        if len(brett.move_stack) != lengde + 2:
            return None
        for t in brett.move_stack[-2:]:
            if node is None or t not in node.trekk:
                return None
            node = node.barn[node.trekk.index(t)]
        return node if node is not None and len(node.trekk) else None

    def ny(self, brett, rot=False):
        """Verdien er fra spilleren som skal trekke, fra -1 (tap) til 1 (seier). Slutt på partiet koster ingen vurdering."""
        if brett.is_checkmate():
            return Node(-1.0)
        if not rot and (brett.is_stalemate() or brett.is_insufficient_material() or brett.halfmove_clock >= 100 or brett.is_repetition(2)):
            return Node(0.0)
        p, v = self.vurder(kod_brett(brett)[None])
        self.brukt += 1
        trekk = [t for t in brett.legal_moves if t.promotion in (None, chess.QUEEN, chess.KNIGHT)]
        l = np.array([p[0][kod_trekk(t, brett.turn)] - (4 if t.promotion == chess.KNIGHT else 0) for t in trekk], float) / self.temperatur
        P = np.exp(l - l.max())
        return Node(2 / (1 + math.exp(-float(v[0]))) - 1, trekk, P / P.sum())

    def ned(self, node, brett):
        if not len(node.trekk):
            return node.verdi
        n = node.N.sum()
        q0 = node.W.sum() / n if n else node.verdi
        besokt = node.N > 0
        q = np.where(besokt, node.W / np.maximum(node.N, 1), q0 - self.fpu * math.sqrt(node.P[besokt].sum()))
        i = int(np.argmax(q + self.c * node.P * math.sqrt(n + 1) / (1 + node.N)))
        brett.push(node.trekk[i])
        if node.barn[i] is None:
            node.barn[i] = self.ny(brett)
            v = -node.barn[i].verdi
        else:
            v = -self.ned(node.barn[i], brett)
        brett.pop()
        node.N[i] += 1
        node.W[i] += v
        return v

    def velg(self, brett, noder):
        """Gir trekk, forventet verdi og hvor mange stillinger som ble vurdert."""
        self.brukt = 0
        rot, runder = self.gjenbruk(brett) or self.ny(brett, rot=True), 0
        self.forrige = (rot, len(brett.move_stack))
        if len(rot.trekk) == 1:
            return rot.trekk[0], rot.verdi, self.brukt
        while self.brukt < noder and runder < 4 * noder:  # sluttstillinger er gratis, men det finnes en grense
            self.ned(rot, brett)
            runder += 1
        if not runder:
            return rot.trekk[int(rot.P.argmax())], rot.verdi, self.brukt
        q = rot.W / np.maximum(rot.N, 1)
        i = int(np.lexsort((q, rot.N))[-1])
        return rot.trekk[i], float(q[i]), self.brukt


def last_vurdering(fil):
    """Laster nettet fra fil. Kjører på én kjerne, slik at flere partier kan gå samtidig."""
    import torch
    from nett import lag_nett
    torch.set_num_threads(1)
    d = torch.load(fil, map_location="cpu")
    nett = lag_nett(**d["form"])
    nett.load_state_dict(d["vekter"])
    nett.eval()

    @torch.inference_mode()
    def vurder(b):
        p, v = nett(torch.from_numpy(b))
        return p.numpy(), v.numpy()
    return vurder
