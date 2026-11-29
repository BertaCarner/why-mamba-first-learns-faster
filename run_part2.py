"""Part 2 — Why does the Mamba-first hybrid learn induction ~6× sooner?

Hypothesis (from Part 1): what sets the speed is how readable the previous
token is, at initialisation, at the input of the layer that becomes the
induction head. In MAMA the untrained Mamba convolution already provides it.

Two interventions, each against its own baseline with identical initial
weights and data:

    MAMA          baseline (reproduces Part 1)
    MAMA_noconv0  MAMA whose L0 convolution only sees the current token
                  → is the convolution NEEDED for the speed?
    AAAA          baseline (reproduces Part 1)
    AAAA_shift    AAAA given the previous token from step 1 (fixed shift)
                  → is the previous token ENOUGH for the speed?

Experiment 3, dose–response: AAAA_shift_0.03 / _0.1 / _0.3 add the same
shift at a fraction of its strength (AAAA_shift is strength 1). A linear
probe reads the previous token at the embedding equally well at every
strength, so this separates "the information is there" from "the signal is
strong".

Phases (each skips work already on disk; --force redoes it):
    train    train every variant, with formation checkpoints
    pieces   each piece of the circuit over training (pieces.py)
    check    recall with each layer skipped + attention patterns (circuit_check.py)
    figures  figures and results/summary.json

    python run_part2.py --phase all --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

import torch

VOCAB_SIZE = 64
SEQ_LEN = 64
N_STEPS = 20_000
BATCH_SIZE = 64
PATCH_DIST = SEQ_LEN - 16      # fixed A₁…A₂ distance used by the measures (48)
CKPT_EVERY = 250
CKPT_DENSE_EVERY = 25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# name → (layer pattern, interventions)
VARIANTS = {
    "MAMA":         ("MAMA", {}),
    "MAMA_noconv0": ("MAMA", {"no_conv_layers": (0,)}),
    "AAAA":         ("AAAA", {}),
    "AAAA_shift":   ("AAAA", {"prev_token_shift": 1.0}),
    # Experiment 3: the same shift at lower strength
    "AAAA_shift_0.3":  ("AAAA", {"prev_token_shift": 0.3}),
    "AAAA_shift_0.1":  ("AAAA", {"prev_token_shift": 0.1}),
    "AAAA_shift_0.03": ("AAAA", {"prev_token_shift": 0.03}),
}

RESULTS = Path("results")
FIGURES = Path("figures")
CKPTS = RESULTS / "checkpoints"
FORCE = False


def variant_config(name: str):
    from train import default_hybrid_config
    pattern, changes = VARIANTS[name]
    cfg = default_hybrid_config(vocab_size=VOCAB_SIZE, layer_pattern=pattern)
    return dataclasses.replace(cfg, **changes) if changes else cfg


def _run(name: str, seed: int) -> str:
    return f"{name}_s{seed}"


def _final(name: str, seed: int) -> Path:
    return CKPTS / f"{_run(name, seed)}_final.pt"


def _fresh(name: str, seed: int, out: Path) -> bool:
    """`out` exists and was computed from the final checkpoint on disk now."""
    ck = _final(name, seed)
    done = (not FORCE and ck.exists() and out.exists()
            and out.stat().st_mtime >= ck.stat().st_mtime)
    if done:
        print(f"{_run(name, seed)}: {out.name} already computed — skipping")
    return done


def _formation_checkpoints(run: str) -> list[tuple[int, Path]]:
    pat = re.compile(rf"^{re.escape(run)}_step(\d+)\.pt$")
    fdir = CKPTS / "formation"
    found = [(int(m.group(1)), p) for p in fdir.iterdir()
             if (m := pat.match(p.name))] if fdir.exists() else []
    return sorted(s for s in found if s[0] <= N_STEPS)


# ── Phases ──────────────────────────────────────────────────────────────────

def phase_train(seed: int, names: list[str]) -> None:
    from model import HybridLM
    from train import train
    for name in names:
        run = _run(name, seed)
        print("=" * 60)
        print(f"TRAIN {run} | {DEVICE}")
        print("=" * 60)
        log = RESULTS / f"{run}_train_log.json"
        if (not FORCE and _final(name, seed).exists() and log.exists()
                and json.loads(log.read_text()).get("n_steps") == N_STEPS):
            print(f"{run}: already trained — skipping\n")
            continue
        cfg = variant_config(name)
        torch.manual_seed(seed)            # same initial weights as Part 1
        model = HybridLM(cfg)
        train(model, vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN, n_steps=N_STEPS,
              batch_size=BATCH_SIZE, seed=seed, device=DEVICE,
              results_dir=str(RESULTS), figures_dir=str(FIGURES / f"s{seed}"),
              run_name=run, ckpt_every=CKPT_EVERY,
              ckpt_dense_every=CKPT_DENSE_EVERY, loss_mode="dense", n_pairs=4)
        print()


def phase_pieces(seed: int, names: list[str]) -> None:
    from pieces import run_circuit_pieces, thin_steps
    rdir = RESULTS / f"s{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        run = _run(name, seed)
        out = rdir / f"pieces_{name}.json"
        print("=" * 60)
        print(f"PIECES {run}")
        print("=" * 60)
        if _fresh(name, seed, out):
            continue
        log = json.loads((RESULTS / f"{run}_train_log.json").read_text())
        ckpts = _formation_checkpoints(run)
        keep = set(thin_steps([s for s, _ in ckpts], log.get("formation_dense_window")))
        run_circuit_pieces(
            variant_config(name), torch.load(_final(name, seed), map_location="cpu"),
            [(s, (lambda p=p: torch.load(p, map_location="cpu")))
             for s, p in ckpts if s in keep],
            run, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, patch_dist=PATCH_DIST,
            device=DEVICE, out_path=out)


def phase_check(seed: int, names: list[str]) -> None:
    from circuit_check import circuit_evidence
    rdir = RESULTS / f"s{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    for name in names:
        out = rdir / f"circuit_{name}.json"
        if _fresh(name, seed, out):
            continue
        ev = circuit_evidence(variant_config(name),
                              torch.load(_final(name, seed), map_location="cpu"),
                              patch={}, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE,
                              patch_dist=PATCH_DIST)
        out.write_text(json.dumps(ev, indent=2))
        print(f"{_run(name, seed)}: recall with each layer skipped "
              f"{[round(a, 2) for a in ev['skip_accuracy']]}")


def phase_figures(seed: int, names: list[str]) -> None:
    from figures import make_figures
    make_figures(RESULTS, FIGURES)


PHASES = {"train": phase_train, "pieces": phase_pieces,
          "check": phase_check, "figures": phase_figures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=[*PHASES, "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=list(VARIANTS))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--n_steps", type=int, default=N_STEPS,
                        help="training steps (only change it for quick tests)")
    args = parser.parse_args()
    FORCE = args.force
    N_STEPS = args.n_steps
    if DEVICE == "cpu" and args.phase in ("train", "all"):
        print("WARNING: no GPU found. Training on a CPU takes many hours.",
              file=sys.stderr)
    for d in (RESULTS, FIGURES, CKPTS):
        d.mkdir(parents=True, exist_ok=True)
    phases = list(PHASES) if args.phase == "all" else [args.phase]
    for ph in phases:
        seeds = args.seeds[:1] if ph == "figures" else args.seeds
        for seed in seeds:
            PHASES[ph](seed, args.variants)
