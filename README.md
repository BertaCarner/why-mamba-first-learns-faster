# Why Does the Mamba-First Hybrid Learn Induction Sooner?

**Part 2 of [Division of Labour in Hybrid Mamba–Transformer In-Context
Recall](https://github.com/BertaCarner/interpretability-hybrid-model).**
Part 1 found *how* small hybrid models solve in-context recall, and that the
hybrid with a Mamba layer first learns it about 6× sooner than every other
architecture. This part asks *why*. It is the same project, split in two
only because the question is different: it reuses Part 1's code (model,
data, training and circuit measurements) and builds on its results.

## Where Part 1 left off

The task: a sequence contains a bigram `A B` once and ends with `A` again;
the model must predict `B`. Four 4-layer models were trained on it with three
seeds each. Step at which recall reaches 50%:

| Model | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| MAMA (hybrid, Mamba first) | 750 | 800 | 750 |
| AMAM (hybrid, attention first) | 5,200 | 4,700 | 4,550 |
| AAAA (pure attention) | 5,950 | 5,950 | 7,200 |
| MMMM (pure Mamba) | 7,450 | 7,900 | 6,800 |

The hybrids solve the task with a two-step circuit:

1. **Previous token**: a Mamba convolution writes "the token before me was
   `A`" at the position of `B` (in pure attention, an attention head does
   this).
2. **Induction**: an attention head at the final `A` looks up the position
   marked "after `A`" and copies `B`.

Measured piece by piece over training, one difference stood out. Before any
training, `A₁` can already be read at `B`'s position, at the input of the
layer that becomes the induction head, 13–15% of the time in MAMA, against
3–6% in AMAM and AAAA (chance is 1.6%). The untrained Mamba convolution
already mixes in the previous token.

Having a convolution below the induction head is not enough to explain the
speed: AMAM has one and is still slow. In AMAM an untrained attention layer
comes first and blurs the signal before the convolution passes it on.

## Hypothesis

**What sets the speed is how readable the previous token is, with the
initial weights, at the input of the layer that becomes the induction head.**
In MAMA the untrained convolution provides it, so the model only has to
learn the lookup and the copy.

## Experiments

Two interventions, each compared with its own baseline. Each pair has the
same seed, the same training data and the same initial weights; only the
intervention differs.

| Variant | Change | Question | If the hypothesis holds |
|---|---|---|---|
| `MAMA` | none (repeats Part 1) | baseline | ~750 steps |
| `MAMA_noconv0` | the L0 convolution only ever sees the current token | is the convolution **needed**? | much slower, closer to AAAA |
| `AAAA` | none (repeats Part 1) | baseline | ~6,000 steps |
| `AAAA_shift` | every position also gets the previous token's embedding, through a fixed random rotation that is never trained | is a readable previous token **enough**? | much faster, closer to MAMA |

Notes on the design:

- `MAMA_noconv0` keeps the rest of the Mamba layer, including its recurrent
  state. The model can still learn a previous-token step another way; what
  it loses is the head start from initialisation.
- In `AAAA_shift` the previous token is rotated before it is added, so that
  "`A` then `B`" and "`B` then `A`" do not look the same. The rotation is
  fixed and random, so the model is given the information but not told how
  to use it.
- Both baselines are retrained, which also checks that Part 1's numbers
  reproduce.

Measures, for every variant and seed:

- **Speed**: the step at which recall reaches 50%.
- **Each piece of the circuit over training** ([`pieces.py`](pieces.py),
  from Part 1): whether `A₁` is readable where the induction head looks
  (its value at step 1 checks that the intervention worked), the head's
  attention on that position, and whether the answer is `B` when the head is
  made to look there.
- **Where the circuit ends up** ([`circuit_check.py`](circuit_check.py),
  from Part 1): recall with each layer skipped, and attention patterns.

## Results

Pending: the run is in progress.

## Run

```bash
pip install -r requirements.txt
python run_part2.py --phase all --seeds 42 43 44
```

Phases, in order: `train → pieces → check → figures`. `--variants` restricts
the run to some variants. Work already on disk is skipped, so the same
command continues an interrupted run; `--force` redoes it.

### On Kaggle

In the notebook settings choose *Accelerator → GPU* and turn *Internet* on:

```python
!git clone https://github.com/BertaCarner/why-mamba-first-learns-faster.git
%cd why-mamba-first-learns-faster
!python run_part2.py --phase all --seeds 42 43 44
!zip -qr /kaggle/working/outputs.zip results figures -x "results/checkpoints/formation/*"
```

Training takes about 15 minutes per MAMA variant and 6 per AAAA variant on
a Kaggle GPU, so the whole run should fit in one session.

## Files

From Part 1 ([commit 33fe3f0](https://github.com/BertaCarner/interpretability-hybrid-model/tree/33fe3f0)):

- `model.py`: the hybrid model, plus the two interventions (`no_conv_layers`,
  `prev_token_shift` in `HybridConfig`). Both are off by default, and a
  default model has exactly Part 1's weights for the same seed.
- `data.py`, `train.py`: the induction task and training loop, unchanged.
- `pieces.py`: each piece of the circuit over training. One change: the
  first checkpoint is always measured, even for a run that never learns.
- `circuit_check.py`: recall with each layer skipped, attention patterns.
- `results/from_part1/`: Part 1's AMAM results, used as an extra point in
  one figure.

New in Part 2:

- `run_part2.py`: the experiment.
- `figures.py`: the figures, in Part 1's style.

## License

Apache 2.0, as Part 1.
