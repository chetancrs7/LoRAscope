# Data

LoRAscope adapts the encoder to several **conditions**. A condition is one public dataset
with one kind of recording and one task. In Phase 5 each condition gets its own LoRA adapter.
Phase 7 then compares the adapters with each other. That comparison only means something if
the conditions really differ, so they are deliberately not drawn from one distribution: they
differ in modality, task, population and recording site.

The pipeline turns each condition into tensors that the encoder reads without changes. The
data itself is not in Git. DVC records its hashes in `dvc.lock`.

## Conditions

| Condition | Dataset | Modality | Task | People | Labels |
|---|---|---|---|---|---|
| `eeg_oddball` | [ds003061](https://openneuro.org/datasets/ds003061/versions/1.1.2) 1.1.2 | EEG, 64 channels | Listening for rare sounds, eyes closed | 5 healthy adults | standard, oddball, distractor |
| `eeg_rest_pd` | [ds002778](https://openneuro.org/datasets/ds002778/versions/1.0.5) 1.0.5 | EEG, 32 channels | Rest | 5 adults with Parkinson's disease | on or off medication |
| `fnirs_walking` | [ds008544](https://openneuro.org/datasets/ds008544/versions/1.0.0) 1.0.0 | fNIRS, 190 pairs | A cognitive task while sitting or walking | 5 adults | sitting, walking |
| `ieeg_visual` | [ds004194](https://openneuro.org/datasets/ds004194/versions/3.0.0) 3.0.0 | iEEG (ECoG), 52–171 channels | Viewing grayscale patterns | 5 adults with epilepsy | circular, contrast, grating, plaid, sparsity |
| `meg_motor_skill` | [ds006502](https://openneuro.org/datasets/ds006502/versions/1.0.0) 1.0.0 | MEG, 272 sensors | A practised finger sequence | 5 healthy adults | rest, typing, break |

| Condition | Input shape | Window | Train | Validation | Test | Raw | Processed |
|---|---|--:|--:|--:|--:|--:|--:|
| `eeg_oddball` | (64, 200) | 1 s | 6,689 | 2,230 | 2,218 | 948 MB | 526 MB |
| `eeg_rest_pd` | (32, 1600) | 8 s | 149 | 46 | 46 | 124 MB | 46 MB |
| `fnirs_walking` | (380, 80) | 16 s | 300 | 98 | 98 | 425 MB | 56 MB |
| `ieeg_visual` | (171, 500) | 1 s | 432 | 72 | 144 | 424 MB | 121 MB |
| `meg_motor_skill` | (272, 1600) | 8 s | 224 | 75 | 75 | 2,241 MB | 604 MB |

## Running it

```bash
make data-all     # everything that is out of date, including the 4 GB download
make data-check   # validates data/manifest.json and the hash of every tensor file
dvc status        # what is out of date
```

| Stage | Reads | Writes |
|---|---|---|
| `download` | OpenNeuro | `data/raw/<condition>/` |
| `preprocess` | raw recordings | `data/interim/<condition>/`: continuous signals and window positions |
| `split` | the list of recordings | `data/splits/<condition>.json` |
| `tensorize` | signals and splits | `data/processed/<condition>/<modality>_<dataset>_<split>.npz` |
| `manifest` | everything above | `data/manifest.json` |

All stages except `manifest` exist once per condition, for example `preprocess@eeg_oddball`.
`make data-preprocess` and its siblings run one stage and whatever it needs. After the
download, a full run takes about 5 minutes.

### Tensor files

A file holds one split of one condition. `lorascope.data.WindowSet` documents its arrays.

| Array | Shape | Contents |
|---|---|---|
| `inputs` | (windows, channels, samples), float32 | the encoder's `x` |
| `channel_positions` | (windows, channels, 3, 6 or 8), float32 | the encoder's `channel_positions` |
| `labels`, `label_names` | (windows,), (labels,) | `label_names[labels]` gives the text |
| `subject_ids`, `recording_ids`, `window_ids`, `start_seconds` | (windows,) | where a window comes from |
| `metadata` | JSON text | condition, split, modality, sampling rate, window length |

Windows are in the order of the recordings and are not shuffled. The files are `.npz` and not
TFRecord: NumPy reads them without parsing code, and the same arrays give the same bytes.

```python
import numpy as np
from lorascope.encoder import Encoder

with np.load("data/processed/eeg_rest_pd/eeg_ds002778_val.npz") as file:
    batch = {"x": file["inputs"][:8], "channel_positions": file["channel_positions"][:8]}
tokens = Encoder("/path/to/encoder.npz", modality="eeg")(batch)  # (8, 512, 128)
```

## Preprocessing

All parameters are in `configs/data/`. The steps follow the encoder's own pretraining:

| Modality | Steps, in order |
|---|---|
| EEG | average reference, notch 50 and 60 Hz with harmonics, 0.1–75 Hz, 200 Hz, robust scaling, clip at ±20 |
| MEG | third-order gradient compensation, then as EEG but without the reference |
| iEEG | bad channels dropped, average reference, notch, 0.1–200 Hz, 500 Hz, robust scaling, clip at ±20 |
| fNIRS | short pairs dropped, optical density, motion correction (TDDR), haemoglobin, 0.01–0.5 Hz, 5 Hz, robust scaling, clip at ±5 |

Filters are zero-phase FIR. Robust scaling subtracts each channel's median and divides by its
interquartile range, both over the whole recording.

With matching settings the result equals that of the reference's own processor. One recording
per modality was compared on 2026-12-31, and no value of the signals differed.

### Differences from the reference and from common practice

| Choice | Reason |
|---|---|
| EEG and iEEG use an average reference. The encoder's pretraining used none. | It removes noise that all electrodes share. Set `reference: null` to match the pretraining. |
| The EEG band is 0.1–75 Hz, not the usual 1–40 Hz. | The encoder was pretrained on this band. |
| iEEG channels that the dataset marks as bad are dropped. The reference keeps them. | The dataset's authors judged them unusable. |
| fNIRS pairs up to 20 mm are dropped, not only up to 15 mm. | The short pairs of this device are about 16 mm long, and mostly measure the scalp. |
| fNIRS positions are aligned by the nose and ear landmarks in each file. | The files use another frame than MNE expects. Without this step the sensors would lie 30 mm off the scalp. |
| EEG electrodes get standard positions. | ds002778 has none, and ds003061 gives everyone the same standard ones. |
| iEEG positions stay in each person's own space (ACPC). | The dataset gives no others. The reference uses stored iEEG positions as they are, too. |
| The windows of `eeg_oddball` and `ieeg_visual` last 1 s, not 8 s. | Sounds and pictures follow each other about every second. |
| There is no artefact rejection and no ICA. | The pretraining had none. |

Of the MEG channels only the 272 primary sensors are kept, as in the pretraining. The 28
reference sensors measure the surroundings.

## Splits

Whole people are assigned to a split, never single windows. With five people the shares of
70/15/15 become three, one and one. Of 1,000 divisions drawn with seed 42, the pipeline takes
the one whose label shares differ least between the splits. It fails if they differ by more
than 0.1. `data/splits/<condition>.json` and the manifest both record the result.

## Determinism

The same configuration, dataset version and software give byte-identical tensors. All five
conditions were built twice on 2026-12-31 with equal hashes, and
`tests/integration/test_determinism.py` repeats this for the smallest one.

Two limits:

- **The manifest** records when it was made, so its own hash changes with every run.
- **Other versions or processors** may round differently. The manifest records the versions
  of MNE, NumPy and SciPy.

## How to

### Add a condition

1. Check that the dataset's licence is open and that the encoder supports its modality.
2. Write `configs/data/<name>.yaml`. The file name must equal `name`. `config.py` documents
   every setting, and unknown or missing ones are errors.
3. Add the name to `conditions` in `dvc.yaml`.
4. Run `make data-all`, then `make test-all`.

Give at least three people. A new modality also needs a function in `preprocess.py`.

### Reproduce an old experiment

```bash
git checkout <commit>
dvc pull     # fetches the tensors of that commit from ~/refs/dvc-remote
dvc repro    # rebuilds whatever could not be fetched
```

The DVC remote is a folder on this machine and has no copy elsewhere. On another machine
`dvc repro` downloads the datasets again, in the versions that the configurations name.

### Inspect the manifest

```bash
python -m json.tool data/manifest.json | less
```

```python
from lorascope.data import load_manifest

for condition in load_manifest("data/manifest.json").conditions:
    print(condition.name, condition.encoder_input_shape, condition.splits["train"].label_counts)
```

`CorpusManifest` in `manifest.py` describes every field. It rejects a manifest in which a
person is in two splits, a split is empty or a window is missing.

## Limitations

- **Few people.** Each condition has five, to keep the raw data below 5 GB. Validation and
  test sets are one person each. Their scores describe that person and not the population.
- **Sessions and labels coincide.** In `eeg_rest_pd` and `fnirs_walking`, and for `rest` in
  `meg_motor_skill`, each label has its own recording. A model can tell the recordings apart
  by electrode contact, noise or scaling, without any brain signal. The labels of
  `eeg_oddball` and `ieeg_visual`, and typing against break, vary within a recording.
- **Overlapping windows.** A third of the sounds in `eeg_oddball` follow the previous one within
  less than 1 s (at least 0.69 s), so their windows overlap. The two windows of each 10 s
  block in `meg_motor_skill` share 6 s. Overlapping windows are always in the same split.
- **Uneven labels.** 70% of the sounds in `eeg_oddball` are standards, and circles,
  gratings and plaids are only 8% each of the pictures in `ieeg_visual`.
- **Uneven sizes.** `eeg_oddball` has 86% of all windows, and `eeg_rest_pd` 2%.
- **Padding.** The iEEG recordings have 52 to 171 channels and are padded to 171. The encoder
  ignores the padding.
- **Approximate positions.** Standard EEG positions can be a centimetre or more off. iEEG
  positions are not comparable between people.
- **fMRI is missing**, although the encoder supports it. MNE cannot read it, and the encoder
  needs data on a cortical surface grid that few public datasets provide.

### Known biases

| Condition | Who and where |
|---|---|
| `eeg_oddball` | 4 women and 1 man, 28–49 years, recorded in Rishikesh, India. The air conditioning was on for two of them. |
| `eeg_rest_pd` | 4 women and 1 man, 52–74 years, right-handed, one site in San Diego. There is no healthy control group. |
| `fnirs_walking` | 5 men, 20–42 years. The dataset does not state their health. |
| `ieeg_visual` | 4 women and 1 man, 18–47 years, two hospitals (Utrecht and New York). All have epilepsy, and surgeons chose where the electrodes are. |
| `meg_motor_skill` | 3 women and 2 men, 24–39 years, right-handed, recorded one day after training. |

**Overlap with pretraining.** The released encoder's configuration names none of the five
datasets. ds004194 is in the list of all studies in the reference repository, so other
checkpoints of that model may have seen it. The other four are in neither list.

**Replaced participant.** `eeg_rest_pd` leaves out pd6. The dataset's notes say that this
person's recording on medication was filtered before publication, and its spectrum confirms
it. The label could have been read from the filter.

## Licences

The field `License` in each `dataset_description.json`, verbatim:

| Condition | Dataset | `License` | DOI |
|---|---|---|---|
| `eeg_oddball` | ds003061 | `CC0` | 10.18112/openneuro.ds003061.v1.1.2 |
| `eeg_rest_pd` | ds002778 | `CC0` | 10.18112/openneuro.ds002778.v1.0.5 |
| `fnirs_walking` | ds008544 | `CC0` | 10.18112/openneuro.ds008544.v1.0.0 |
| `ieeg_visual` | ds004194 | `CC0` | 10.18112/openneuro.ds004194.v3.0.0 |
| `meg_motor_skill` | ds006502 | `CC0` | 10.18112/openneuro.ds006502.v1.0.0 |

CC0 sets no conditions, but the authors ask for two things:

- **ds002778:** an email to them before you submit a manuscript that uses the data. Its README
  has the address, and the papers to cite.
- **ds004194:** a citation of Groen et al. (2022) for the task used here.
