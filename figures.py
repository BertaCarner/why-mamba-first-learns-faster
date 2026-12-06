"""Figures for Part 2 (same style as Part 1).

    figure_speed.png           step at which recall reaches 50%, per variant and seed
    figure_training.png        recall accuracy over training, one line per seed
    figure_init_vs_speed.png   previous token readable at initialisation vs speed
    figure_pieces.png          each piece of the circuit over training (pieces.py)
    figure_dose.png            experiment 3: shift strength vs speed

results/summary.json collects the numbers behind them.

Colour follows the architecture (blue MAMA, yellow AAAA, orange AMAM, as in
Part 1); the intervened variant of each uses the same colour with a dashed
line and hollow markers, so each pair reads together.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker

# ── Style (from Part 1) ─────────────────────────────────────────────────────
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.fontsize": 8.5, "legend.frameon": False, "figure.dpi": 150,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2.0, "lines.markersize": 5,
})

MAIN_VARIANTS = ["MAMA", "MAMA_noconv0", "AAAA", "AAAA_shift"]
SHIFT_STRENGTH = {"AAAA_shift_0.03": 0.03, "AAAA_shift_0.1": 0.1,
                  "AAAA_shift_0.3": 0.3, "AAAA_shift": 1.0}
VARIANT_ORDER = ["MAMA", "MAMA_noconv0", "AAAA",
                 "AAAA_shift_0.03", "AAAA_shift_0.1", "AAAA_shift_0.3", "AAAA_shift"]
LABEL = {
    "MAMA": "MAMA",
    "MAMA_noconv0": "MAMA, L0 conv sees only the current token",
    "AAAA": "AAAA",
    "AAAA_shift": "AAAA + previous token, strength 1",
    "AAAA_shift_0.3": "AAAA + previous token, strength 0.3",
    "AAAA_shift_0.1": "AAAA + previous token, strength 0.1",
    "AAAA_shift_0.03": "AAAA + previous token, strength 0.03",
    "AMAM": "AMAM (Part 1)",
}
COLOR = {"MAMA": SLOTS[0], "MAMA_noconv0": SLOTS[0], "AAAA": SLOTS[3],
         "AMAM": SLOTS[1], **{v: SLOTS[3] for v in SHIFT_STRENGTH}}
MARKER = {"MAMA": "o", "MAMA_noconv0": "o", "AAAA": "D", "AMAM": "s",
          **{v: "D" for v in SHIFT_STRENGTH}}
INTERVENED = {"MAMA_noconv0", *SHIFT_STRENGTH}

PIECE_ORDER = ["prev_token", "matching", "copying", "behaviour"]
PIECE_COLOR = {"prev_token": SLOTS[1], "matching": SLOTS[0],
               "copying": SLOTS[4], "behaviour": INK}
PIECE_STYLE = {"prev_token": "--", "matching": "-", "copying": "-.", "behaviour": "-"}
PIECE_LABEL = {
    "prev_token": "previous token: A₁ readable where the head looks",
    "matching": "matching: head's attention on that position",
    "copying": "copying: answer is B when the head is made to look there",
    "behaviour": "behaviour: recall accuracy",
}


def _style(v: str) -> dict:
    hollow = v in INTERVENED
    return dict(color=COLOR[v], marker=MARKER[v], ls="--" if hollow else "-",
                mfc=SURFACE if hollow else COLOR[v], mec=COLOR[v])


def _save(fig: plt.Figure, path: Optional[str]) -> None:
    if path:
        fig.savefig(path, bbox_inches="tight")


def step_reaching(steps: list[float], values: list[float], level: float) -> Optional[float]:
    """First step where `values` reaches `level`, linearly interpolated."""
    for i in range(1, len(steps)):
        if values[i] >= level > values[i - 1]:
            f = (level - values[i - 1]) / (values[i] - values[i - 1])
            return steps[i - 1] + f * (steps[i] - steps[i - 1])
    return float(steps[0]) if values and values[0] >= level else None


# ── Loading ─────────────────────────────────────────────────────────────────

def load_runs(results: Path) -> dict[str, dict[int, dict]]:
    """variant → seed → {'log', 'pieces', 'circuit'} for every trained run,
    plus 'AMAM' from results/from_part1/ if present."""
    runs: dict[str, dict[int, dict]] = {}

    def add(variant: str, seed: int, log_path: Path, rdir: Path, tag: str) -> None:
        if not log_path.exists():
            return
        run = {"log": json.loads(log_path.read_text())["log"]}
        for kind in ("pieces", "circuit"):
            p = rdir / f"s{seed}" / f"{kind}_{tag}.json"
            if p.exists():
                run[kind] = json.loads(p.read_text())
        runs.setdefault(variant, {})[seed] = run

    # Match the whole name: a glob like "AAAA_s*" would also pick up
    # "AAAA_shift_s42_train_log.json".
    pattern = re.compile(r"^(?P<name>.+)_s(?P<seed>\d+)_train_log$")
    for p in sorted(results.glob("*_train_log.json")):
        m = pattern.match(p.stem)
        if m and m["name"] in VARIANT_ORDER:
            add(m["name"], int(m["seed"]), p, results, m["name"])
    p1 = results / "from_part1"
    for p in sorted(p1.glob("*_train_log.json")):
        m = pattern.match(p.stem)
        if m and m["name"] == "hybrid_am":
            add("AMAM", int(m["seed"]), p, p1, "hybrid_am")
    return runs


def summarise(runs: dict[str, dict[int, dict]]) -> dict:
    out: dict = {}
    for v, seeds in runs.items():
        for seed, run in sorted(seeds.items()):
            log = run["log"]
            steps = [e["step"] for e in log]
            acc = [e["val_acc"] for e in log]
            row = {f"step_{int(l * 100)}": step_reaching(steps, acc, l) for l in (0.05, 0.5, 0.95)}
            row["final_acc"] = acc[-1]
            if "pieces" in run:
                pc = run["pieces"]
                row["head"] = pc["head"]
                row["init"] = {k: pc["records"][0][k] for k in PIECE_ORDER}
                recs = pc["records"]
                ps = [r["step"] for r in recs]
                t50 = step_reaching(ps, [r["behaviour"] for r in recs], 0.5)
                row["halfway_vs_50pct"] = {}
                for k in PIECE_ORDER:
                    vals = [r[k] for r in recs]
                    t = step_reaching(ps, vals, (vals[0] + vals[-1]) / 2)
                    row["halfway_vs_50pct"][k] = None if t is None or t50 is None else t - t50
            if "circuit" in run:
                row["skip_accuracy"] = run["circuit"]["skip_accuracy"]
            out.setdefault(v, {})[str(seed)] = row
    return out


# ── Figures ─────────────────────────────────────────────────────────────────

def plot_speed(summary: dict, save_path: Optional[str] = None) -> plt.Figure:
    variants = [v for v in VARIANT_ORDER if v in summary]
    fig, ax = plt.subplots(figsize=(8.6, 0.75 * len(variants) + 1.4),
                           constrained_layout=True)
    for i, v in enumerate(variants):
        y = len(variants) - 1 - i
        xs = [r["step_50"] for r in summary[v].values() if r["step_50"] is not None]
        missing = sum(r["step_50"] is None for r in summary[v].values())
        st = _style(v)
        ax.plot(xs, [y] * len(xs), ls="", marker=st["marker"], ms=9, mfc=st["mfc"],
                mec=st["mec"], mew=1.8)
        if xs:
            m = float(np.mean(xs))
            ax.plot([m, m], [y - 0.28, y + 0.28], color=INK_2, lw=1.4)
        note = f"mean {np.mean(xs):,.0f}" if xs else ""
        if missing:
            note += f"  ({missing} seed{'s' if missing > 1 else ''} never reach 50%)"
        ax.text(max(xs) * 1.12 if xs else 120, y, note.strip(), va="center",
                fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels([LABEL[v] for v in reversed(variants)])
    ax.set_xscale("log")
    ax.set_xlim(100, 40_000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlabel("Training step at which recall reaches 50% (log scale; one marker per seed)")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(variants) - 0.4)
    ax.set_title("How fast does each variant learn induction?")
    _save(fig, save_path)
    return fig


def plot_training(runs: dict, save_path: Optional[str] = None) -> plt.Figure:
    variants = [v for v in MAIN_VARIANTS if v in runs]
    fig, ax = plt.subplots(figsize=(8.6, 4.0), constrained_layout=True)
    for v in variants:
        st = _style(v)
        for k, (seed, run) in enumerate(sorted(runs[v].items())):
            log = run["log"]
            ax.plot([e["step"] for e in log], [e["val_acc"] for e in log],
                    color=st["color"], ls=st["ls"], lw=1.5, alpha=0.9,
                    marker=st["marker"], mfc=st["mfc"], mec=st["mec"], ms=4,
                    markevery=max(len(log) // 10, 1),
                    label=f"{LABEL[v]} — {len(runs[v])} seeds" if k == 0 else None)
    ax.set_xscale("log")
    ax.set_xlabel("Training step (log scale)")
    ax.set_ylabel("Recall accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2)
    ax.set_title("Recall over training, one line per seed")
    _save(fig, save_path)
    return fig


def plot_init_vs_speed(summary: dict, save_path: Optional[str] = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    shift_labelled = False
    for v in [*VARIANT_ORDER, "AMAM"]:
        rows = [r for r in summary.get(v, {}).values()
                if "init" in r and r["step_50"] is not None]
        if not rows:
            continue
        st = _style(v)
        label = LABEL[v]
        if v in SHIFT_STRENGTH:          # one legend entry for every strength
            label = None if shift_labelled else "AAAA + previous token (any strength)"
            shift_labelled = True
        ax.plot([r["init"]["prev_token"] for r in rows], [r["step_50"] for r in rows],
                ls="", marker=st["marker"], ms=9, mfc=st["mfc"], mec=st["mec"],
                mew=1.8, label=label)
    ax.axvline(1 / 64, color=AXIS, lw=1)
    ax.text(1 / 64, 1.0, " chance", transform=ax.get_xaxis_transform(),
            fontsize=8, color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.008, 1.3)
    ax.set_ylim(100, 40_000)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda x, _: f"{x:.0%}" if x < 1.5 else f"{x:,.0f}"))
    ax.set_xlabel("A₁ readable at B's position, at the induction head's input,\n"
                  "with the initial weights (probe accuracy, log scale)")
    ax.set_ylabel("Step at which recall reaches 50% (log scale)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title("Does a readable previous token at initialisation predict speed?")
    _save(fig, save_path)
    return fig


def plot_pieces(runs: dict, window: tuple[int, int] = (-1200, 900),
                save_path: Optional[str] = None) -> plt.Figure:
    variants = [v for v in MAIN_VARIANTS
                if any("pieces" in r for r in runs.get(v, {}).values())]
    ncol = 2
    nrow = (len(variants) + 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.5, 3.8 * nrow), sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, v in zip(axes.flat, variants):
        heads = set()
        for seed, run in sorted(runs[v].items()):
            if "pieces" not in run:
                continue
            recs = run["pieces"]["records"]
            heads.add(f"L{run['pieces']['head']['layer']}")
            steps = [r["step"] for r in recs]
            t50 = step_reaching(steps, [r["behaviour"] for r in recs], 0.5)
            if t50 is None:
                continue
            for key in PIECE_ORDER:
                ax.plot([s - t50 for s in steps], [r[key] for r in recs],
                        color=PIECE_COLOR[key], ls=PIECE_STYLE[key],
                        lw=2.2 if key == "behaviour" else 1.6, alpha=0.9)
        ax.axvline(0, color=AXIS, lw=1)
        ax.text(0, 1.06, " recall reaches 50%", fontsize=8, color=MUTED,
                ha="left", va="bottom")
        ax.set_xlim(*window)
        ax.set_ylim(-0.03, 1.12)
        ax.set_xlabel("Training steps relative to 50% recall")
        ax.set_title(f"{LABEL[v]}\ninduction head in {'/'.join(sorted(heads))} attention",
                     fontsize=10)
    for ax in axes.flat[len(variants):]:
        ax.axis("off")
    for row in axes:
        row[0].set_ylabel("Fraction (0 = absent, 1 = fully formed)")
    handles = [plt.Line2D([], [], color=PIECE_COLOR[k], ls=PIECE_STYLE[k],
                          lw=2.2 if k == "behaviour" else 1.6, label=PIECE_LABEL[k])
               for k in PIECE_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Each piece of the circuit over training, one line per seed",
                 fontweight="bold", x=0.01, ha="left")
    _save(fig, save_path)
    return fig


def plot_dose(summary: dict, save_path: Optional[str] = None) -> plt.Figure:
    """Experiment 3: step to 50% recall against the strength of the added
    previous token, with plain AAAA and MAMA as reference bands."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    for ref, text in (("AAAA", "AAAA, nothing added"), ("MAMA", "MAMA")):
        ys = [r["step_50"] for r in summary.get(ref, {}).values() if r["step_50"]]
        if ys:
            ax.axhspan(min(ys), max(ys), color=COLOR[ref], alpha=0.15, lw=0)
            ax.text(1.45, float(np.mean(ys)), f"{text} (range over seeds)",
                    ha="right", va="center", fontsize=8.5, color=INK_2)
    xs_mean, ys_mean = [], []
    for v, strength in sorted(SHIFT_STRENGTH.items(), key=lambda kv: kv[1]):
        ys = [r["step_50"] for r in summary.get(v, {}).values() if r["step_50"]]
        if not ys:
            continue
        ax.plot([strength] * len(ys), ys, ls="", marker="D", ms=8, mfc=SURFACE,
                mec=COLOR[v], mew=1.8)
        xs_mean.append(strength)
        ys_mean.append(float(np.exp(np.mean(np.log(ys)))))
    if xs_mean:
        ax.plot(xs_mean, ys_mean, color=COLOR["AAAA_shift"], ls="--", lw=1.6,
                label="AAAA + previous token (line: geometric mean over seeds)")
        ax.legend(loc="lower left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 1.5)
    ax.set_ylim(200, 20_000)
    ax.set_xticks(sorted(SHIFT_STRENGTH.values()))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlabel("Strength of the added previous token\n"
                  "(size relative to the current token's embedding, log scale)")
    ax.set_ylabel("Step at which recall reaches 50% (log scale)")
    ax.set_title("Experiment 3: does a stronger previous-token signal mean faster learning?")
    _save(fig, save_path)
    return fig


def make_figures(results: Path, figures: Path) -> dict:
    figures.mkdir(parents=True, exist_ok=True)
    runs = load_runs(results)
    summary = summarise(runs)
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, fig in [("figure_speed.png", plot_speed(summary)),
                      ("figure_training.png", plot_training(runs)),
                      ("figure_init_vs_speed.png", plot_init_vs_speed(summary)),
                      ("figure_pieces.png", plot_pieces(runs)),
                      ("figure_dose.png", plot_dose(summary))]:
        _save(fig, str(figures / name))
        plt.close(fig)
        print(f"Saved {name}")
    return summary


if __name__ == "__main__":
    make_figures(Path("results"), Path("figures"))
