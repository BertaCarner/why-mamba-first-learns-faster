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

A third experiment was added after the first results: the same shift at
strengths 0.03, 0.1 and 0.3, to tell apart having the previous token from
having a strong signal of it (see
[Experiment 3](#experiment-3-is-it-the-information-or-the-strength-of-the-signal)).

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

Three seeds per variant (42, 43, 44). The numbers behind every figure are in
[`results/summary.json`](results/summary.json).

### In short

- **The Mamba convolution is needed for most of MAMA's head start.** With
  its first-layer convolution limited to the current token, MAMA learns 4×
  more slowly.
- **Handing pure attention the previous token is enough.** Given it from
  the first step, pure attention learns up to 14× sooner, faster than MAMA,
  and solves the task with a single layer.
- **What matters is how strong that signal is, not whether it can be read.**
  A faint but fully readable previous token is ignored; from there on, the
  stronger it is, the sooner the model learns. The hypothesis, stated in
  terms of readability, was the right idea measured the wrong way.
- **So the answer to "why":** the untrained Mamba convolution already writes
  a usable "previous token" signal into every position. The attention layer
  above it can become an induction head straight away, without first
  learning a previous-token head, which is the slow step in pure attention.
- **Not fully explained:** without its convolution MAMA is still about twice
  as fast as pure attention.

### Experiments 1 and 2: needed, and enough?

![Step at which recall reaches 50%, per variant and seed](figures/figure_speed.png)

Step at which recall reaches 50%:

| Variant | seed 42 | seed 43 | seed 44 | Speed-up over AAAA |
|---|---|---|---|---|
| MAMA | 724 | 752 | 702 | 8.7× |
| MAMA, L0 conv sees only the current token | 2,967 | 2,861 | 3,116 | 2.1× |
| AAAA | 5,933 | 5,912 | 7,176 | 1× |
| AAAA + previous token from step 1 | 455 | 470 | 472 | 13.6× |

Both baselines reproduce Part 1. (Part 1's table gives the first logged step
above 50%, e.g. 750 / 800 / 750 for MAMA; here the step is interpolated
between log points.)

**Is a readable previous token enough? Yes, more than enough.** Given the
previous token from the first step, pure attention learns the task almost 14×
sooner than without it, and sooner than MAMA. Its circuit also shrinks to a
single layer. With the previous token already in every position, no
attention head has to learn the previous-token step, so the heads of L0
become the induction head directly; recall stays at 89–100% with L1, L2 or
L3 skipped.

**Is the convolution needed? For most of MAMA's advantage, yes.** With its
L0 convolution limited to the current token, MAMA learns 4× more slowly,
and its previous token is no more readable at initialisation than in AAAA
(3–6%, against 13–15% with the convolution). It rebuilds the
previous-token step another way:

- in seeds 42 and 44, L1 attention becomes a previous-token head (from `B`
  it attends to `A₁`) and L3 attention becomes the induction head: the same
  circuit as pure attention, two layers up;
- in seed 43, L0's recurrent state takes over the convolution's job (with
  that state switched off, recall falls to 1%) and L1 stays the induction
  head.

**What the hypothesis does not explain.** Even without its convolution,
MAMA learns about twice as fast as AAAA (and 1.6× faster than AMAM, from
Part 1), although its previous token is no more readable at
initialisation. So how readable the previous token is at the start accounts
for most of the speed, but not all of it.

### Does a readable previous token at initialisation predict speed?

![Previous token readable at initialisation against speed](figures/figure_init_vs_speed.png)

Each marker is one training run. The x-axis is the probe from
[`pieces.py`](pieces.py) at step 1: how often `A₁` can be read at `B`'s
position, at the input of the layer that ends up as the induction head. The
y-axis is the step at which recall reaches 50%.

Two things break the idea that readability alone sets the speed:

- MAMA without its convolution (hollow blue) sits well below AAAA and AMAM
  at the same readability.
- AAAA + previous token at strengths 0.1, 0.3 and 1 (hollow yellow at 100%)
  are all fully readable, but take about 1,900, 580 and 465 steps.
  Experiment 3 below shows why: what matters is how strong the signal is,
  not whether a probe can find it. (At strength 0.03 the model ignores the
  shift and builds its induction head in L1, where the previous token is
  only 3–5% readable, so those runs sit with plain AAAA.)

### What forms when

![Each piece of the circuit over training, four variants](figures/figure_pieces.png)

The four measures from Part 1, aligned on the step where recall reaches 50%
in each seed (one line per seed).

- **The attention head learning *where to look* is still the last piece in
  every run** (blue line, halfway 13 to 171 steps after recall reaches
  50%), as in Part 1.
- **Given the previous token, nothing else has to wait for it.** In AAAA +
  previous token, the orange line is at 1 from the first step, and copying
  and recall jump together within about 100 steps.
- **Without the convolution, MAMA has to build the previous-token step
  first** (orange line, halfway about 70 to 125 steps before recall reaches 50%),
  like pure attention does.

### Experiment 3: is it the information, or the strength of the signal?

A detail found while preparing this experiment changes how experiment 2
should be read. At the embedding, a linear probe reads the previous token
almost perfectly whatever the strength of the shift, even at 3% of full
strength: the previous token's embedding is added cleanly, so any trace of
it is enough to decode it. "Readable" cannot tell a strong signal from a
faint one.

So experiment 3 repeats AAAA + previous token at strengths 0.03, 0.1 and
0.3 (experiment 2 used 1), three seeds each. If the model only needs the
information to be there, every strength should learn as fast as strength 1;
if it needs a strong signal, weaker strengths should learn more slowly.

![Strength of the added previous token against speed](figures/figure_dose.png)

| Strength | seed 42 | seed 43 | seed 44 | Induction head |
|---|---|---|---|---|
| 0 (plain AAAA) | 5,933 | 5,912 | 7,176 | L1 |
| 0.03 | 6,380 | 6,881 | 7,324 | L1 |
| 0.1 | 1,870 | 1,873 | 1,894 | L0 |
| 0.3 | 578 | 564 | 587 | L0 |
| 1 | 455 | 470 | 472 | L0 |

**It is the strength.** At 0.03 the previous token is fully readable at the
embedding, yet the model ignores it: it learns as slowly as plain AAAA and
builds the same two-layer circuit, with its own previous-token head in L0
and the induction head in L1. (In two seeds both work one position later,
at `B+1`, a variant plain AAAA also uses in one seed.) From 0.1 upwards it uses the signal (the
induction head moves into L0, as at full strength), and the stronger the
signal, the sooner it learns. The three seeds agree closely at every
strength.

MAMA's speed (about 725 steps) falls between strengths 0.1 and 0.3: in this
sense, the untrained Mamba convolution hands the attention layer above it a
previous-token signal comparable to a shift of roughly a fifth to a third
of a token's own size. That is a comparison of speeds, not a measurement of
the convolution's output.

## Related work

- **Olsson et al. (2022), [In-context Learning and Induction
  Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html),
  Argument 2.** Their "smeared key" models give each attention head a
  trainable mix of the current and the previous token's key. With it,
  in-context learning forms in one-layer models, which cannot do it
  otherwise, and forms earlier in deeper ones. Experiment 2 finds the same
  with a fixed shift that is never trained and is added to the residual
  stream rather than to the keys. Part 2 adds that a Mamba convolution plays
  this role in a hybrid, even untrained.
- **Fu et al. (2023), [Hungry Hungry Hippos
  (H3)](https://arxiv.org/abs/2212.14052).** H3 builds a shift SSM, which
  keeps the previous token in its state, into each layer so that a state
  space model can do associative recall and induction.
- **So et al. (2021), [Primer](https://arxiv.org/abs/2109.08668).** An
  architecture search for faster-training transformers found, among its two
  main changes, a depthwise convolution after each query, key and value
  projection.
- **Arora et al. (2023), [Zoology](https://arxiv.org/abs/2312.04927).**
  Measures how much worse gated-convolution models are than attention at
  associative recall, and shows that convolution–attention hybrids close
  most of the gap.

The idea that a short shift or convolution helps induction is therefore not
new. What Part 2 adds is a causal test of it inside a hybrid: removing the
convolution, and handing pure attention the same signal, with identical
initial weights and data, across three seeds.

## Limitations

- **Small and synthetic.** One synthetic task (repeated bigrams, a
  vocabulary of 64, sequences of 64 tokens), 4-layer models with `d_model`
  128, three seeds per variant. Nothing here is tested on a larger or pretrained
  hybrid.
- **The interventions are artificial, and models route around them.**
  Each pair has identical initial weights and data, so the intervention is
  the only difference. But a model can rebuild what was taken away: MAMA
  without its convolution builds a previous-token head in L1, or uses L0's
  recurrent state. "4× slower" is what losing the convolution costs this
  model, not the convolution's contribution in isolation.
- **MAMA's "equivalent strength" is a comparison of speeds.** Saying the
  untrained convolution acts like a shift of strength 0.1 to 0.3 places
  MAMA's speed on the experiment 3 curve. The size of the convolution's
  previous-token signal was not measured directly.
- **Readability is a linear probe.** It is fitted on 2,400 examples and
  tested on 600 others, at the input of the induction head, which is
  located in the trained model. It
  shows whether the previous token can be decoded, not how strongly it
  shows; experiment 3 is why that difference matters. "Initialisation"
  means the step-1 checkpoint, after one training step.
- **Speed is read from validation every 50 steps.** The step at which recall
  reaches 50% is interpolated between those points.
- **Not explained:** without its convolution, MAMA still learns about twice
  as fast as AAAA, and 1.6× faster than AMAM, although its previous token is
  no more readable at the start. This part does not test why.

## Run

```bash
pip install -r requirements.txt
python run_part2.py --phase all --seeds 42 43 44
```

This trains all seven variants (the four of experiments 1 and 2 and the
three strengths of experiment 3) and measures them. Phases, in order:
`train → pieces → check → figures`. `--variants` restricts the run to some
variants, for example experiment 3 alone:

```bash
python run_part2.py --phase all --seeds 42 43 44 --variants AAAA_shift_0.03 AAAA_shift_0.1 AAAA_shift_0.3
```

Work already on disk is skipped, so the same command continues an
interrupted run; `--force` redoes it.

The results of all three experiments are in `results/` (without the
checkpoints), so the figures can be rebuilt without a GPU:

```bash
python figures.py
```

### On Kaggle

In the notebook settings choose *Accelerator → GPU* and turn *Internet* on:

```python
!git clone https://github.com/BertaCarner/why-mamba-first-learns-faster.git
%cd why-mamba-first-learns-faster
!python run_part2.py --phase all --seeds 42 43 44
!zip -qr /kaggle/working/outputs.zip results figures -x "results/checkpoints/formation/*"
```

On a Kaggle GPU, training takes about 14 minutes per MAMA model and 6 per
AAAA model, so all seven variants with three seeds take about 3 hours
and fit in one session.

Check the first lines of the log before leaving it running: each `TRAIN`
line must end in `| cuda`. On a CPU (`| cpu`) a single AAAA model takes over
an hour, and the run will not finish within Kaggle's 12-hour limit. A
version saved with *Save & Run All* uses the accelerator chosen when it was
saved.

When it finishes, download only `outputs.zip` from the version's *Output*
tab; the working folder also holds the formation checkpoints (several GB).

## Files

From Part 1 ([commit 33fe3f0](https://github.com/BertaCarner/interpretability-hybrid-model/tree/33fe3f0)):

- `model.py`: the hybrid model, plus the two interventions in
  `HybridConfig`: `no_conv_layers`, and `prev_token_shift`, the strength of
  the added previous token (0 = off, 1 = full). Both are off by default, and
  a default model has exactly Part 1's weights for the same seed.
- `data.py`, `train.py`: the induction task and training loop, unchanged.
- `pieces.py`: each piece of the circuit over training. One change: the
  first checkpoint is always measured, even for a run that never learns.
- `circuit_check.py`: recall with each layer skipped, attention patterns.
- `results/from_part1/`: Part 1's AMAM results, used as an extra point in
  one figure.

New in Part 2:

- `run_part2.py`: the experiments; the seven variants are listed in
  `VARIANTS`.
- `figures.py`: the figures, in Part 1's style, and `results/summary.json`:
  - `figure_speed.png`: step at which recall reaches 50%, every variant;
  - `figure_training.png`: recall over training, experiments 1 and 2;
  - `figure_init_vs_speed.png`: previous token readable at the start
    against speed;
  - `figure_pieces.png`: each piece of the circuit over training,
    experiments 1 and 2;
  - `figure_dose.png`: experiment 3, strength against speed.
- `results/`: training logs, circuit pieces (`pieces_*.json`), recall with
  each layer skipped and attention patterns (`circuit_*.json`) for every
  variant and seed, and `summary.json`. Checkpoints are not included.
- `figures/<seed>/`: the training curve of every run.

## License

Apache 2.0, as Part 1.
