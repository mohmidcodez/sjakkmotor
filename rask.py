"""Kjører nettet med ONNX Runtime, som er raskere enn PyTorch for én stilling om gangen på CPU.

Brettet gjøres om til plan i numpy, akkurat som i nett.py. Resten av nettet er uendret.
"""
import os
import numpy as np


def plan(b):
    """(n, 66) heltall til (n, 18, 8, 8). Samme rekkefølge som i Nett.forward."""
    n = len(b)
    x = np.zeros((n, 18, 8, 8), np.float32)
    for i in range(12):
        x[:, i] = (b[:, :64] == i + 1).reshape(n, 8, 8)
    for i in range(4):
        x[:, 12 + i] = ((b[:, 64] >> i) & 1)[:, None, None]
    x[:, 16] = np.eye(9, dtype=np.float32)[b[:, 65]][:, None, 1:]
    x[:, 17] = 1
    return x


def eksporter(fil, ut):
    import torch
    from nett import lag_nett
    d = torch.load(fil, map_location="cpu")
    nett = lag_nett(**d["form"])
    nett.load_state_dict(d["vekter"])

    class Kjerne(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.nett = nett

        def forward(self, x):
            x = nett.kropp(nett.inn(x))
            p = torch.matmul(nett.fra(x).flatten(2).transpose(1, 2), nett.til(x).flatten(2)) / 8
            return p.flatten(1), nett.v(x)[:, 0]

    torch.onnx.export(Kjerne().eval(), (torch.zeros(2, 18, 8, 8),), ut, input_names=["x"], output_names=["p", "v"],
                      dynamic_axes={k: {0: "n"} for k in "xpv"}, dynamo=False, opset_version=17)


def last_vurdering(fil):
    import onnxruntime as o
    ut = fil + ".onnx"
    if not os.path.exists(ut) or os.path.getmtime(ut) < os.path.getmtime(fil):
        eksporter(fil, f"{ut}.{os.getpid()}")
        os.replace(f"{ut}.{os.getpid()}", ut)
    valg = o.SessionOptions()
    valg.intra_op_num_threads = 1
    s = o.InferenceSession(ut, valg, providers=["CPUExecutionProvider"])
    return lambda b: s.run(None, {"x": plan(b)})
