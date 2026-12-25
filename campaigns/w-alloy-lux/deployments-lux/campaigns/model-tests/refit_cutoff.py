"""Carry the pretrained PaiNN model over to another cutoff and number of radial functions.

  python refit_cutoff.py <foundation model dir> <out dir> --cutoff 6 --num-radial 16 --hydragnn <checkout>

Only PaiNN's distance filter (W phi(d) + b) fc(d) depends on the cutoff. It is refitted by least squares to the pretrained
filter (zero beyond the old cutoff), so fine-tuning starts from the pretrained function. Use <out dir> as FT_INIT.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def design(d, n, rc):
    k = np.arange(1, n + 1)
    fc = np.where(d < rc, 0.5 * (np.cos(np.pi * d / rc) + 1), 0.0)
    return np.c_[np.sin(d[:, None] * k * np.pi / rc) / d[:, None], np.ones(len(d))] * fc[:, None]


def refit(old, n_old, rc_old, n, rc):
    """Coefficients [n + 1, channels] of the new filter; old is [channels, n_old + 1], bias last."""
    if rc == rc_old and n >= n_old:
        C = np.zeros((n + 1, len(old)))
        C[:n_old], C[-1] = old[:, :n_old].T, old[:, -1]
        return C, 0.0
    d = np.linspace(0.7, rc, 4000)
    X, Y = design(d, n, rc), design(d, n_old, rc_old) @ old.T
    C = np.linalg.solve(X.T @ X + 1e-6 * len(d) * np.eye(n + 1), X.T @ Y)
    return C, float(np.sqrt(((X @ C - Y) ** 2).mean() / (Y**2).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cutoff", type=float, required=True)
    ap.add_argument("--num-radial", type=int, required=True)
    ap.add_argument("--hydragnn", type=Path, required=True, help="HydraGNN checkout the model will be trained with")
    args = ap.parse_args()
    cfg = json.loads((args.model / "config.json").read_text())
    arch = cfg["NeuralNetwork"]["Architecture"]
    if arch["mpnn_type"] != "PAINN":
        raise SystemExit("only PaiNN models have this filter")
    state = torch.load(next(args.model.glob("*.pk")), map_location="cpu", weights_only=False)["model_state_dict"]
    for f in [k.removesuffix(".weight") for k in state if k.endswith("filter_layer.weight")]:
        old = np.c_[state[f + ".weight"].numpy(), state[f + ".bias"].numpy()]
        C, err = refit(old, arch["num_radial"], arch["radius"], args.num_radial, args.cutoff)
        print(f"{f}: fit error {err:.1e} of the filter")
        state[f + ".weight"], state[f + ".bias"] = torch.from_numpy(C[:-1].T.copy()), torch.from_numpy(C[-1].copy())
    arch.update(radius=int(args.cutoff) if args.cutoff.is_integer() else args.cutoff, num_radial=args.num_radial)
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.save({"model_state_dict": state}, args.out / f"{args.out.name}_epoch_0.pk")
    commit = subprocess.run(["git", "-C", str(args.hydragnn), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    (args.out / "hydragnn-source.json").write_text(json.dumps({"commit": commit, "checkout": args.hydragnn.resolve().name}) + "\n")


if __name__ == "__main__":
    main()
