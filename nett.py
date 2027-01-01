"""Det nevrale nettet: ser på brettet og gir et forslag til trekk og en vurdering av stillingen.

Brettet vises alltid fra spilleren som skal trekke, så nettet slipper å lære alt to ganger.
"""
import chess
import numpy as np

# 0 tom, 1-6 egne brikker, 7-12 motstanderens. Felt 64: rokadebits, 65: en passant-linje + 1.
def kod_brett(brett):
    ut = np.zeros(66, np.uint8)
    hvit = brett.turn
    for felt, b in brett.piece_map().items():
        ut[felt if hvit else felt ^ 56] = b.piece_type + (0 if b.color == hvit else 6)
    r = [brett.has_kingside_castling_rights(hvit), brett.has_queenside_castling_rights(hvit),
         brett.has_kingside_castling_rights(not hvit), brett.has_queenside_castling_rights(not hvit)]
    ut[64] = sum(int(q) << i for i, q in enumerate(r))
    ut[65] = 0 if brett.ep_square is None else chess.square_file(brett.ep_square) + 1
    return ut


def kod_trekk(t, hvit):
    """Fra-felt * 64 + til-felt. Forvandling til dronning er underforstått."""
    f, g = (t.from_square, t.to_square) if hvit else (t.from_square ^ 56, t.to_square ^ 56)
    return f * 64 + g


def lag_nett(bredde=64, blokker=6):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Blokk(nn.Module):
        def __init__(self, k):
            super().__init__()
            self.a, self.b = nn.Conv2d(k, k, 3, padding=1, bias=False), nn.Conv2d(k, k, 3, padding=1, bias=False)
            self.na, self.nb = nn.BatchNorm2d(k), nn.BatchNorm2d(k)
            self.se = nn.Sequential(nn.Linear(k, k // 4), nn.ReLU(), nn.Linear(k // 4, k), nn.Sigmoid())

        def forward(self, x):
            y = self.nb(self.b(F.relu(self.na(self.a(x)))))
            return F.relu(x + y * self.se(y.mean((2, 3)))[:, :, None, None])

    class Nett(nn.Module):
        def __init__(self):
            super().__init__()
            self.inn = nn.Sequential(nn.Conv2d(18, bredde, 3, padding=1, bias=False), nn.BatchNorm2d(bredde), nn.ReLU())
            self.kropp = nn.Sequential(*[Blokk(bredde) for _ in range(blokker)])
            self.fra, self.til = nn.Conv2d(bredde, 64, 1), nn.Conv2d(bredde, 64, 1)
            self.v = nn.Sequential(nn.Conv2d(bredde, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 1))

        def forward(self, b):
            """b: (n, 66) heltall. Gir trekkpoeng (n, 4096) og forventet poeng (logit, 0-1)."""
            n = len(b)
            x = F.one_hot(b[:, :64].long(), 13)[:, :, 1:].float().transpose(1, 2).reshape(n, 12, 8, 8)
            r = torch.stack([(b[:, 64] >> i) & 1 for i in range(4)], 1).float()[:, :, None, None].expand(n, 4, 8, 8)
            ep = F.one_hot(b[:, 65].long(), 9)[:, 1:].float()[:, None, None, :].expand(n, 1, 8, 8)
            x = self.kropp(self.inn(torch.cat([x, r, ep, torch.ones(n, 1, 8, 8, device=b.device)], 1)))
            p = torch.einsum("bcf,bct->bft", self.fra(x).flatten(2), self.til(x).flatten(2)) / 8
            return p.flatten(1), self.v(x)[:, 0]

    return Nett()
