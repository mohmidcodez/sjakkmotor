"""Trener nettet på stillingene fra lag_data.py. Bruker GPU hvis det finnes.

Bruk: python tren.py DATAMAPPE NETT.pt MINUTTER [--bredde 64 --blokker 6]
Med --nye MAPPE kommer halvparten av hver bunt fra den mappen, eller en annen andel med --andel. Med --steg stopper treningen etter et fast
antall steg i stedet for tid, slik at to nett kan sammenlignes rettferdig. Med --okt SEKUNDER kan en slik
trening deles opp: tilstanden lagres i NETT.pt.tilstand, og neste kjøring fortsetter akkurat der den slapp.
De siste 2 % av hver fil holdes utenfor treningen og brukes til kontroll. Partier ligger etter
hverandre i filene, så nesten ingen partier havner i begge deler.
"""
import argparse, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nett import lag_nett


def les(mappe):
    T, K = [], []
    for f in sorted(Path(mappe).glob("*.npz")):
        q = np.load(f)
        t = [q["b"], q["t"].astype(np.int64), 1 / (1 + np.exp(-q["v"].astype(np.float32) / 200))]
        n = int(len(t[0]) * 0.98)
        T.append([x[:n] for x in t]); K.append([x[n:] for x in t])
    return [[torch.from_numpy(np.concatenate(x)) for x in zip(*q)] for q in (T, K)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data"); a.add_argument("ut"); a.add_argument("minutter", type=float)
    a.add_argument("--bredde", type=int, default=64); a.add_argument("--blokker", type=int, default=6)
    a.add_argument("--bunt", type=int, default=1024); a.add_argument("--rate", type=float, default=2e-3)
    a.add_argument("--fra"); a.add_argument("--nye"); a.add_argument("--maks", type=int); a.add_argument("--andel", type=float, default=0.5); a.add_argument("--steg", type=int)
    a.add_argument("--okt", type=float)
    a = a.parse_args()
    d = "cuda" if torch.cuda.is_available() else "cpu"
    T, K = les(a.data)
    N = les(a.nye)[0] if a.nye else None
    if N and a.maks:
        j = torch.from_numpy(np.random.default_rng(0).permutation(len(N[0]))[:a.maks])
        N = [x[j] for x in N]
    K = [x[:20000].to(d) for x in K]
    form = dict(bredde=a.bredde, blokker=a.blokker)
    nett = lag_nett(**form).to(d).to(memory_format=torch.channels_last)
    if a.fra:
        nett.load_state_dict(torch.load(a.fra, map_location=d)["vekter"])
    print(len(T[0]), "stillinger,", f"{len(N[0])} nye," if N else "", sum(p.numel() for p in nett.parameters()), "vekter,", d, flush=True)
    opt = torch.optim.AdamW(nett.parameters(), lr=a.rate, weight_decay=1e-4)
    # Eldre GPU-er (som T4 i Colab) mangler bfloat16. Da brukes float16 med skalering.
    # På CPU brukes bfloat16 bare når prosessoren har egne instruksjoner for det, ellers full presisjon.
    bf16 = d == "cpu" or torch.cuda.is_bf16_supported(including_emulation=False)
    info = Path("/proc/cpuinfo")
    blandet = d == "cuda" or info.exists() and "avx512_bf16" in info.read_text()
    skala = torch.amp.GradScaler(d, enabled=not bf16)
    snitt = {k: v.clone() for k, v in nett.state_dict().items()}  # glidende snitt av vektene spiller jevnere
    start, i, vist = time.time(), 0, 0.0
    ordning, pos = torch.randperm(len(T[0])), 0
    lager = a.ut + ".tilstand"
    if a.okt and os.path.exists(lager):
        z = torch.load(lager, map_location=d)
        nett.load_state_dict(z["nett"]); opt.load_state_dict(z["opt"]); skala.load_state_dict(z["skala"])
        snitt, i, ordning, pos = z["snitt"], z["i"], z["ordning"].cpu().long(), z["pos"]
        torch.set_rng_state(z["tilfeldig"].cpu())
        print("Fortsetter fra steg", i, flush=True)

    def lagre():
        torch.save(dict(nett=nett.state_dict(), opt=opt.state_dict(), skala=skala.state_dict(), snitt=snitt, i=i,
                        ordning=ordning.int(), pos=pos, tilfeldig=torch.get_rng_state()), lager + ".ny")
        os.replace(lager + ".ny", lager)
    while (del_ := i / a.steg if a.steg else (time.time() - start) / (a.minutter * 60)) < 1:
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (i + 1) / 300) * (0.02 + 0.98 * (1 + math.cos(math.pi * del_)) / 2)
        if pos + a.bunt > len(ordning):
            ordning, pos = torch.randperm(len(T[0])), 0
        j = ordning[pos:pos + a.bunt]; pos += a.bunt
        if N:
            n = int(a.bunt * a.andel)
            j, h = j[n:], torch.randint(len(N[0]), (n,))
            b, t, v = (torch.cat([x[j], y[h]]).to(d) for x, y in zip(T, N))
        else:
            b, t, v = (x[j].to(d) for x in T)
        with torch.autocast(d, torch.bfloat16 if bf16 else torch.float16, enabled=blandet):
            p, w = nett(b)
        tap = F.cross_entropy(p.float(), t) + F.binary_cross_entropy_with_logits(w.float(), v)
        opt.zero_grad(); skala.scale(tap).backward()
        skala.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(nett.parameters(), 1.0)
        skala.step(opt); skala.update(); i += 1
        with torch.no_grad():
            m = min(0.999, i / (i + 10))
            for k, x in nett.state_dict().items():
                snitt[k].lerp_(x, 1 - m) if x.is_floating_point() else snitt[k].copy_(x)
        if a.okt and time.time() - start > a.okt and i < a.steg:
            lagre()
            print("Pause etter steg", i, flush=True)
            return
        if time.time() - vist > (60 if d == "cuda" else 600) or (i >= a.steg if a.steg else (time.time() - start) > a.minutter * 60):
            vist = time.time()
            with torch.random.fork_rng():  # kontrollen skal ikke påvirke hvilke stillinger som trekkes
                prov = lag_nett(**form).to(d)
            prov.load_state_dict(snitt); prov.eval()
            with torch.inference_mode():
                r = [prov(K[0][q:q + 1000]) for q in range(0, len(K[0]), 1000)]
            p, w = torch.cat([x[0] for x in r]), torch.cat([x[1] for x in r])
            print(f"{(time.time() - start) / 60:.1f} min, {i * a.bunt / 1e6:.2f} M sett, tap {tap.item():.3f}, "
                  f"samme trekk {(p.argmax(1) == K[1]).float().mean():.3f}, blant tre {(p.topk(3).indices == K[1][:, None]).any(1).float().mean():.3f}, "
                  f"feil i vurdering {(w.sigmoid() - K[2]).abs().mean():.3f}", flush=True)
            torch.save(dict(form=form, vekter={k: x.cpu() for k, x in snitt.items()}), a.ut)
            if a.okt:
                lagre()


if __name__ == "__main__":
    main()
