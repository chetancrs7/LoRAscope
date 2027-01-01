# Probes

`lorascope.probes` compares the frozen encoder with its LoRA-adapted version and measures what the
adapter changed. All probes are diagnostics: they never influence the training.

```bash
make probe CONDITION=eeg_rest_pd        # the newest registered adapter of a condition
make probe CONDITION=eeg_rest_pd ADAPTER=outputs/checkpoints/eeg_rest_pd/<time>/adapter
make probe CONDITION=eeg_rest_pd ARGS="probes.layer_ablation.enabled=true"
```

During training, the same probes run every 200 steps and after the last step.

| File | Contents |
|---|---|
| `cka.py`, `procrustes.py` | similarity of two representations |
| `attention_divergence.py` | change of the attention maps |
| `linear_probe.py` | how well labels can be read from each layer |
| `weight_delta.py` | size and structure of the weight changes |
| `layer_ablation.py` | effect of switching off the adapter in one block |
| `activations.py` | collects activations in portions that fit on the GPU |
| `config.py` | the settings |
| `runner.py` | `ProbeRunner`, which runs the probes and writes the results |
| `run.py` | the command |

## The six probes

**CKA** (centered kernel alignment) asks whether two layers arrange the same tokens in the same way.
It is 1 if they differ only by a rotation, a scale or an offset, and close to 0 if they are unrelated.
Use it to see in which layers the adapter changes the geometry of the representation.

**Procrustes distance** rotates the base representation as close as possible to the adapted one and
measures what is left. It is a distance, so 0 means no change, and it also notices a change of
scale, which CKA ignores. `procrustes_relative` divides it by the spread of the base layer, which
makes layers comparable: 0.3 means that a token moved by about 30% of its usual distance from the
mean.

**Attention divergence** compares where each token attends. For every row of the attention maps it
computes the Jensen-Shannon divergence between both encoders, and averages over windows and tokens.
It is 0 for equal maps and ln 2 ≈ 0.693 for maps that never overlap. It separates changes in the
routing of information from changes in its content.

**Linear probes** ask how well the label of a window, such as the medication state, can be read from
each layer. A logistic regression is cross-validated on the mean token of each window, once for the
adapted encoder and once for the frozen one. Only the difference between the two says something
about the adapter.

**Weight delta** describes the update `ΔW` of every adapted layer without any data: its Frobenius
norm, which is its size, and its singular values, which show how many independent directions it
uses. It tells where the training put the change, but not whether that change matters for the
output.

**Layer ablation** is the only probe that intervenes. It sets B to zero in one block, runs the encoder
again, and measures how much of the change disappears. B gets its exact values back afterwards, even
after an error. It is off by default, because it needs another pass for every block.

## Reading the results

### CKA matrix

`cka_matrix.npy` has one row per layer of the frozen encoder and one column per layer of the adapted
one, in the order of `layer_order.json`.

- **The diagonal** compares each layer with itself. Its values are the metrics `cka/<layer>`.
- **A diagonal value well below its neighbours** marks a layer that the adapter changes strongly.
- **High values away from the diagonal** mean that two different layers are alike. Neighbouring layers
  often are, also without an adapter.
- **If an entry in row i is largest at a column j > i,** the adapted encoder reaches the
  representation of layer i later than the frozen one.
- **The matrix is not symmetric,** because rows and columns belong to different encoders.

### Attention heatmap

`jsd_heatmap.npz` has the array `jsd` with one row per block and one column per attention head, and
the names of the rows in `blocks`. A single bright cell is a head that the adapter redirects. A bright
row means that the whole block attends differently, often because its input already changed in
earlier blocks.

### Weight deltas

- `weight_delta/frobenius/block_<i>` is the sum of the norms of the block's four attention
  projections. `input` is the patch projection, a single matrix, so its sum is smaller for that
  reason alone.
- `delta_spectra.npz` has the singular values of each module, largest first. There are as many as the
  rank. If the first one dominates, the adapter mostly uses a single direction there, and a
  smaller rank may be enough.
- A large norm does not imply a large effect, and the reverse. Compare it with CKA and ablation.

`delta_similarity_across_adapters(adapters)` gives the cosine similarity between the changes of
several adapters, overall and per module. Patch projections of different modalities have different
shapes and are left out.

### Ablation: which block is responsible?

If block 4 looks different after adaptation, its own adapter can be the cause, or it only passes on
what earlier blocks changed. CKA cannot tell these apart, but ablation can:

- `ablation/cka_delta_<block>` is the CKA with this block's adapter switched off, minus the CKA with
  the whole adapter, averaged over the compared layers. A positive value means that the
  representation returns towards the frozen encoder, so this block drives part of the change.
- **A negative value** means that the block compensates for changes made elsewhere.
- `ablation/output_cka_delta_<block>` is the same for the final output only. Use it to compare
  blocks with each other: a late block cannot change earlier layers, so its mean is always small.
- `ablation/probe_delta_<block>` is the change of the linear probe's accuracy.

For an example, see the [results below](#results-on-the-trained-adapters): block 5 changes most, but
it is not the block that matters most for the output.

## Results on the trained adapters

The five adapters of [training.md](training.md#results), on 8 validation windows:

| Condition | CKA of the output | Lowest CKA | Relative Procrustes distance of the output | Largest attention divergence | Largest weight delta |
|---|--:|---|--:|---|---|
| `eeg_rest_pd` | 0.92 | 0.84 (block 5, attention) | 0.31 | 0.087 (block 5) | 4.9 (block 5) |
| `eeg_oddball` | 0.93 | 0.80 (block 5, MLP) | 0.34 | 0.068 (block 5) | 6.1 (block 0) |
| `fnirs_walking` | 0.96 | 0.86 (block 5, MLP) | 0.27 | 0.019 (block 5) | 3.6 (block 5) |
| `ieeg_visual` | 0.93 | 0.51 (block 4, attention) | 0.36 | 0.054 (block 5) | 3.4 (block 5) |
| `meg_motor_skill` | 0.97 | 0.93 (block 5, MLP) | 0.25 | 0.057 (block 5) | 4.9 (block 5) |

Ablation, on 4 windows: how much the CKA of the output rises when one block's adapter is switched off.

| Condition | Input | Block 0 | Block 1 | Block 2 | Block 3 | Block 4 | Block 5 |
|---|--:|--:|--:|--:|--:|--:|--:|
| `eeg_rest_pd` | 0.003 | 0.013 | 0.035 | **0.040** | 0.022 | 0.004 | 0.012 |
| `eeg_oddball` | 0.005 | 0.005 | **0.012** | 0.010 | **0.012** | 0.011 | 0.010 |
| `fnirs_walking` | 0.009 | 0.011 | **0.012** | 0.005 | 0.007 | **0.012** | 0.003 |
| `ieeg_visual` | -0.003 | 0.012 | **0.017** | 0.015 | 0.011 | 0.016 | 0.006 |
| `meg_motor_skill` | 0.002 | 0.004 | **0.009** | 0.004 | 0.008 | 0.005 | 0.002 |

- **The adapters keep most of the representation.** The output's CKA stays above 0.9, and the layers
  that change most are in blocks 4 and 5.
- **The largest change is not the most important one.** In four of five adapters, block 5 has the largest
  weight delta, and its attention changes most in all five. Yet in all five, switching off block 5
  restores less of the output than switching off block 1, most clearly in `eeg_rest_pd`.
- **The labels do not become easier to read.** Averaged over all layers, the accuracy of the linear
  probes changes by -0.018 to +0.007. The training used no labels, so this is no surprise.
- **The updates use few directions.** In an average module, the first of 8 singular values holds 84% to
  92% of the squared norm.
- **Most adapters change different directions.** The cosine similarity of their weight deltas is at most
  0.09 for eight of the ten pairs, and random updates give about 0.01. The exceptions are
  `eeg_rest_pd` with `eeg_oddball` (0.26) and with `meg_motor_skill` (0.24). The two EEG adapters
  started from the same A matrices, which can explain a part of their similarity. The EEG and the
  MEG adapter did not.

These numbers describe one adapter per condition and a few windows of one subject. The differences
between blocks in the last four rows are small, and no test shows that they would hold for other
windows or another seed.

## Settings

The section `probes` in `configs/train/base.yaml`, checked by `lorascope.probes.config`. Change them
with names such as `probes.batch_size=16`.

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `true` | probe during training |
| `every_n_steps` | 200 | how often. The last step is always probed |
| `batch_size` | 8 | validation windows for all probes but the linear one and ablation |
| `max_tokens` | 4,096 | tokens of these windows that CKA and Procrustes compare |
| `layer_names` | `null` | layers to compare. `null` is every attention and MLP output, and the final output |
| `output_dir` | `outputs/probes` | where the files are written |
| `cka.kernel` | `linear` | or `rbf` |
| `cka.sigma` | 1.0 | width of the `rbf` kernel, as a multiple of the median distance |
| `procrustes.enabled` | `true` | |
| `attention_divergence.enabled` | `true` | |
| `attention_divergence.reduce` | `mean` | or `per_head`, for one metric per head |
| `linear_probe.enabled` | `true` | |
| `linear_probe.C` | 1.0 | smaller values regularize more |
| `linear_probe.cv_folds` | 3 | |
| `linear_probe.pooling` | `mean` | or `last`, for the last time patch of every channel |
| `linear_probe.max_windows` | 256 | windows to classify. 8 would be far too few |
| `weight_delta.enabled` | `true` | |
| `weight_delta.aggregate` | `sum` | or `mean`, over the modules of a block |
| `layer_ablation.enabled` | `false` | |
| `layer_ablation.layer_indices` | `all` | or a list such as `[0,5]`. -1 is the patch projection |
| `layer_ablation.batch_size` | 4 | |

The probes always use the same windows, evenly spaced over the validation set, so that steps and runs
can be compared. Tokens of padded channels are left out. The settings are logged with the run's
parameters. They are not part of `config_hash`, because they do not change the adapter.

## Metrics

All metrics are on the run of the training, at the step of the training, and start with `probe/`.
Slashes in layer names become underscores.

| Metric | One for every |
|---|---|
| `probe/cka/<layer>` | layer, such as `block_0_attention` |
| `probe/procrustes/<layer>`, `probe/procrustes_relative/<layer>` | layer |
| `probe/jsd/<block>_attention` | block, or head with `_head_<i>` |
| `probe/linear_probe/accuracy_<layer>`, `.../base_accuracy_<layer>` | layer |
| `probe/linear_probe/chance` | run: the share of the most frequent label |
| `probe/weight_delta/frobenius/<block>` | block, and `input` |
| `probe/ablation/cka_delta_<block>`, `.../output_cka_delta_<block>`, `.../probe_delta_<block>` | ablated block |

The files are artifacts under `probes/step_<step>/`, about 100 KB per step. The newest ones are also in
`outputs/probes/<run ID>/`.

| File | Contents |
|---|---|
| `cka_matrix.npy`, `layer_order.json` | the matrix, and the names of its rows and columns |
| `jsd_heatmap.npz` | divergence per block and head |
| `linear_probes.pkl` | a fitted scikit-learn model per layer, with the pooling and the version of scikit-learn |
| `delta_spectra.npz` | singular values per module |
| `ablation.json` | the effects on every layer, if ablation is on |
| `summary.json` | settings, number of windows and tokens, and all metrics |

Activations, attention maps and recordings are never logged. `linear_probes.pkl` is a pickle, which can
run code when it is opened: only open files from your own runs.

## Standalone use

`python -m lorascope.probes.run --adapter <address> --condition <name>` prints the metrics as JSON and
writes the files to `outputs/probes/<adapter name>/`. It logs nothing to MLflow.

- `--adapter` is a folder, or an MLflow address such as `models:/lorascope-eeg_rest_pd@newest`.
- `--condition` chooses the recordings. It can differ from the condition the adapter was trained on, as
  long as the modality is the same.
- `--split train` uses the training windows, and `--cpu` allows running without a GPU.

From Python:

```python
from lorascope.probes.config import ProbeConfig
from lorascope.probes.runner import ProbeRunner

runner = ProbeRunner(ProbeConfig(), encoder, adapter)
result = runner.run(windows, step=0)  # windows: a dictionary with x, channel_positions and label
result["metrics"]["cka/output"]
```

## Limitations

- **Linear probes are diagnostic, not causal.** A label that can be read from a layer need not be used
  by the encoder, and one that cannot be read may still be there in a nonlinear form.
- **Some labels coincide with recordings.** In `eeg_rest_pd` and `fnirs_walking`, each validation
  label comes from a single recording of one subject. The probe may recognise the recording, by its
  noise or electrode contact, and not the state. Accuracies near 1 there are not evidence for the
  state.
- **Accuracy can be below chance.** `chance` is the share of the most frequent label, which a probe
  only reaches if it ignores the data. Labels are unbalanced in `eeg_oddball` and `ieeg_visual`.
- **CKA depends on the windows.** Other windows or another `batch_size` give other values. Compare
  only results with the same settings. Tokens of one window are also related to each other, so
  4,096 tokens hold less information than 4,096 independent examples.
- **CKA is not exactly 0 for unrelated layers** but about d / (n + d), for n tokens and d = 128
  dimensions. That is 0.03 for 4,096 tokens, and 0.13 for the 832 tokens of `ieeg_visual`.
- **Ablation is local.** It removes one block's adapter while the others stay. Blocks that do the same
  thing can each seem unimportant, and the effects do not add up to the whole change.
- **One subject, one seed.** All numbers come from one validation subject per condition and one trained
  adapter. They describe this adapter, not the condition in general.
