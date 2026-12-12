# HealthFormer

HealthFormer is a decoder-only transformer for generative modeling of multimodal,
longitudinal health trajectories. This repository contains the research training
recipe associated with [*Simulating clinical interventions with a generative
multimodal model of human physiology*](https://arxiv.org/abs/2604.27899).

The implementation is organized as a readable recipe: configuration, data,
modeling, training, evaluation, and checkpointing are kept in focused modules so
that researchers can inspect and adapt each part of the workflow. A small MEDS
adapter can also build a memory-mapped ragged training artifact from standard
MEDS Parquet data, reusing the HealthFormer architecture with explicit input,
target-selection, and runtime adaptations.

Start with the [MEDS quick start using public MIMIC-IV Demo](docs/meds-quickstart.md),
then follow [the dataset-extension guide](docs/dataset-extension.md) for your own
MEDS source. [Clinical probe reproduction](docs/clinical-probes.md) covers the
included frozen HealthFormer probes. Peer-model integrations and the patient
viewer remain development tools outside the GA scope.

> [!IMPORTANT]
> This release does not include the Human Phenotype Project (HPP) data,
> its preprocessing or tokenizer-training code, a trained tokenizer, model
> checkpoints, or its correlation mask. You must provide an existing compatible
> artifact or prepare one from MEDS before training. Remaining dataset-specific
> features are documented below.
>
> MIMIC data, fitted artifacts, and checkpoints are also not distributed. The
> quick start uses your local copy of the openly accessible, ODbL-licensed Demo
> from PhysioNet. Full MIMIC-IV requires your own authorized
> access; the same MEDS preparation and clinical-probe code can be reused.

## Original recipe and later extensions

The author-derived HealthFormer architecture, conditional prediction mechanism,
augmentations, and longitudinal analysis code come from the original recipe.
The modular trainer also contains release engineering; it is not a verbatim
snapshot of the authors' research checkout.

The MEDS adapter, MIMIC-IV Demo workflow, dataset-extension interface, MIMIC ICU
clinical-probe protocol are later extensions, not experiments reported in the
linked paper. Mean-pooled
representations themselves were already described in the paper. See the
[file-level provenance guide](docs/code-provenance.md) for the baseline commit,
mixed modules, behavior changes, and limits on reproduction claims.

## What this recipe demonstrates

- Training HealthFormer over token, modality, continuous-value, and calendar-time
  representations.
- Single- and multi-GPU execution with PyTorch Lightning Fabric and BF16
  precision.
- Participant-level train/test splitting, data augmentation, evaluation, and
  longitudinal analyses from the original research pipeline.
- Exact training-cursor capture in saved checkpoints. Random-number state is
  saved from rank 0 only, so multi-GPU resumes are not bit-for-bit reproducible.

This is a standalone PyTorch research recipe, prepared for contribution to
MONAI's `research-contributions` repository. The MEDS interface is designed so
researchers can inspect the workflow and adapt it to their datasets.

## Quick start

After [setting up the Python 3.12 environment](docs/meds-quickstart.md#1-install-the-environments),
Provide the directory where you have stored MIMIC-IV Demo 2.2 (containing
`hosp/` and `icu/`). Install the pinned converter separately as described in the
quick start, then run:

```bash
export MIMIC_IV_MEDS_BIN=/path/to/MIMIC_IV_MEDS/.venv/bin/meds-extract-run
./scripts/run_mimic_demo.sh --demo-dir /path/to/mimic-iv-demo/2.2
```

For an already-converted local MEDS directory, use
`./scripts/run_mimic_demo.sh --meds-dir /path/to/demo-meds` instead.
The [helper script](scripts/run_mimic_demo.sh) reads your local data; it does not
download datasets or converter code. Each invocation writes generated outputs
to a fresh `data/mimic-demo.*` directory. Pass `--prepare-only` for CPU data
preparation. Training requires a CUDA GPU with BF16 support. This run exercises
the MEDS workflow; reproducing the paper's HPP results requires the original HPP
data and fitted artifacts.

### 1. Check the prerequisites

You will need:

- a CUDA-capable NVIDIA GPU with BF16 support;
- a Python environment with a CUDA-enabled PyTorch build;
- the tokenized HealthFormer training artifact described under
  [Input artifact contract](#input-artifact-contract).

The recipe initializes Lightning Fabric with `accelerator="cuda"` and the
configured `precision="bf16"`; CPU-only execution is not currently supported.
No minimum GPU memory, reference throughput, or validated hardware configuration
has been published for this release.

### 2. Create an environment

Use Python 3.12. The [direct requirements](requirements.txt) cover the runtime
and clinical probes. For the isolated conversion/task environments, follow the
[MEDS quick start](docs/meds-quickstart.md); it uses
[uv](https://docs.astral.sh/uv/getting-started/installation/), so install uv
first. Install a CUDA-enabled PyTorch build
matching the pinned version for your platform, then install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate

# Install the correct CUDA-enabled PyTorch build for your platform first.
python -m pip install -r requirements.txt
```

The requirements pin directly used libraries to versions from the tested
Python 3.12 environment. They are not a complete environment lockfile: installers
resolve transitive dependencies and CUDA runtime packages. Record the resolved
environment for your experiments. Verify that Python can see your GPU before
continuing:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

To run the included tests, install the [test requirements](requirements/test.txt):

```bash
python -m pip install -r requirements/test.txt
python -m pytest
```

Clinical label extraction has its own [direct requirements](requirements/labels.txt)
and runs in a separate environment, as described in the clinical guide.

### 3. Prepare MEDS data (optional)

If you already have a compatible tokenized artifact, skip this step. Otherwise,
inspect the mapping and projected dense size before building the artifact:

```bash
python -m healthformer_meds inspect \
  --meds /path/to/meds \
  --adapter docs/examples/meds_mapping.json

python -m healthformer_meds prepare \
  --meds /path/to/meds \
  --adapter docs/examples/meds_mapping.json \
  --output data/healthformer_tokenized.pt
```

All three preparation commands fail if one patient's mapped events contain an
adjacent gap over 200 years. This catches gross timestamp errors without
rewriting dates; see [the MEDS reference](docs/meds-reference.md) before using the explicit
synthetic/non-human-data override.

To freeze and reuse the learned vocabulary, numeric preprocessing, and bins,
optionally fit a tokenizer manifest. The mapping and ragged artifact contracts
are documented in [the MEDS reference](docs/meds-reference.md).

### 4. Add the training artifact

The default configuration expects this layout:

```text
data/
└── healthformer_tokenized.pt
```

This file is not distributed in the repository. The original HPP configuration
also uses `data/correlation_mask.pt`; MEDS users without a compatible mask can
set `correlation_mask_path=null`, as shown below.

Only load artifacts and checkpoints that you trust. The training artifact and
full checkpoints are deserialized with `torch.load(..., weights_only=False)`.

### 5. Review the configuration

The defaults live in [`config.py`](config.py). At minimum, review these settings
before your first run:

| Setting | Default | Why it matters |
| --- | --- | --- |
| `dataset_version` | `v1` | Stable identifier used for caches, baselines, and checkpoint compatibility. |
| `data_path` | `data/healthformer_tokenized.pt` | Tokenized training artifact to load. |
| `correlation_mask_path` | `data/correlation_mask.pt` | Boolean modality-correlation mask; use `null` to disable it. |
| `evaluation_split` | `tuning` | MEDS split used during model development; select `held_out` only for final evaluation. |
| `visit_modality` | `None` | Optional modality name used by visit-based features. |
| `stats_dir` | `.` | Location for generated statistics caches. |
| `num_gpus` | `1` | Number of GPUs passed to Lightning Fabric. |
| `precision` | `bf16` | Precision used by Fabric and explicit autocast regions. |
| `batch_per_gpu` | `2` | Per-GPU batch size. Reduce this first if memory is tight. |
| `max_seq_length` | `25_000` | Model context limit; MEDS subjects retain their earliest events up to this length. |
| `max_samples` | `2000` | Local-run sample cap; use `None` for the complete artifact. |
| `max_eval_batches` | `2` | Local-run evaluation cap; use `None` for the complete loader. |
| `epochs` | `200` | The single training epoch limit. |
| `data_stats_only` | `False` | Reports full-artifact statistics and exits before training. |
| `evaluate` | `False` | Enables the expensive evaluation and longitudinal workflows. |
| `metrics_dir` | `logs` | Local rank-zero `metrics.jsonl` output directory. |

Command-line values merge into these defaults, so a first MEDS run does not
require editing `config.py`.

### 6. Start training

For an artifact prepared from MEDS, run from the `healthformer/` directory:

```bash
python train.py \
  data_path=data/healthformer_tokenized.pt \
  correlation_mask_path=null \
  dataset_version=my_dataset_v1
```

An original HPP setup with the default files can still run `python train.py`.

On startup, the recipe will:

1. initialize Lightning Fabric and local JSONL metric logging;
2. load and validate the training artifact;
3. use the artifact's train and configured evaluation splits, or the original
   participant-ID split when no split vector is present;
4. load or compute modality and continuous-value statistics;
5. validate the configured correlation mask, or skip correlation masking when
   it is explicitly disabled; and
6. build the model and enter the training loop.

The default `max_samples=2000` and `max_eval_batches=2` settings preserve the
original local-run caps. For a bounded real-data example, use the
[MIMIC-IV Demo quick start](docs/meds-quickstart.md); no synthetic dataset is
bundled. That example uses its own small configuration and local output folder.
Because `max_samples` takes a prefix of subjects, set it to `null` if that prefix
does not contain the configured evaluation split. Give each dataset or mapping a
distinct `dataset_version` so statistics caches are not reused across artifacts.

## Input artifact contract

The training artifact must be a mapping containing the following fields:

| Field | Expected value |
| --- | --- |
| `tokens` | Integer tensor `[subjects, sequence]` for original dense artifacts or `[events]` for MEDS ragged artifacts, with values in `[0, vocab_size)`. |
| `continuous_tokens` | Tensor with the same leading shape as `tokens`. |
| `modalities` | Integer tensor aligned with `tokens`; real modality IDs are below `number_of_modalities`, which is also the padding ID. |
| `time_expanded` | Integer-valued tensor `[subjects, sequence, 7]` for dense artifacts or `[events, 7]` for ragged artifacts. |
| `index` | One integer participant ID per subject. |
| `base_value_per_modality` | Per-modality token metadata used by the existing model logic. |
| `cum_base_value_per_modality` | Per-modality vocabulary offsets. |
| `modality_name_to_number` | Mapping from modality name to modality ID. |
| `number_to_modality_name` | Inverse modality mapping. |
| `vals_per_modality` | Valid values for each modality. |
| `vocab_size` | Positive integer global vocabulary size. |
| `temporal_vocab_size` | Seven positive integer vocabulary sizes. |
| `time_dim_order` | Exactly `day_of_week`, `hour`, `minute`, `month`, `year`, `day_of_month`, `sleep`, in that order. |
| `number_of_modalities` | Non-negative modality count and padding modality ID. |
| `cat_cols` | Names of categorical modalities. |
| `bins` | Bin edges for continuous modalities. |

Artifacts prepared from MEDS also contain:

| Field | Expected value |
| --- | --- |
| `artifact_schema` | `healthformer_meds.ragged.v1`. |
| `sequence_starts` | One flat event offset per subject. |
| `sequence_lengths` | One retained event count per subject. |
| `split` | One canonical `train`, `tuning`, or `held_out` label per subject. |
| `calendar_year_origin` | Calendar year represented by encoded year zero. |
| `event_time_us` | Exact signed microseconds from `calendar_year_origin`, aligned with the flat event tensors; `-1` marks static events. This field supports strict clinical prediction-time cutoffs and is otherwise ignored by training. |

The trainer uses `train` for fitting and `evaluation_split=tuning` during model
development. Select `held_out` only for a separate final evaluation run. Freeze
the analysis before inspecting held-out identities, coverage, outcomes, or scores;
preprocessing QC can itself constitute development exposure. This release makes
no claim about numerical results or an untouched historical test cohort.
An original artifact without `split` retains the participant-ID/`percent_test`
behavior. A configured correlation mask must be a raw `torch.bool` tensor with
shape `[number_of_modalities + 1, number_of_modalities + 1]`; setting its path to
`null` disables correlation masking without requiring another artifact.

For runnable frozen HealthFormer probes, see
[clinical probe reproduction](docs/clinical-probes.md). The as-of dataset view keeps
all static events, the timed birth anchor when present, and the most recent timed
events at or before the clinical prediction time when a history exceeds the
model context; this intentionally differs from the current trainer's
earliest-prefix rule.

The minimal clinical-evaluation flow is: generate a standard MEDS label table
with ACES/MEDS-DEV, load the prepared artifact, read labels with
`load_boolean_labels`, create a `LabeledAsOfDataset`, export frozen
representations, fit a small probe, and write probabilities with
`write_binary_predictions` for MEDS-Evaluation. Keep cohorting, tabular
baselines, probe fitting, and metrics in the existing MEDS tools. Only genuinely
time-invariant information known at prediction time may use a MEDS null
timestamp: static events are always retained and cannot be removed by an as-of
cutoff. Representation files include labels for keyed evaluation; probe code
must use only the `representation` column as model input.

Current scope includes the label reader, as-of view, representation exporter,
prediction writer, and the reviewed frozen logistic-probe fitter. The public
`scripts/meds_workflow.py` entry point runs task extraction from external ACES
definitions, local example training, representation export, and probe fitting.
Researchers generate their own inputs and checkpoints. The Demo is a workflow
example, not a published-results benchmark. Peer-model comparisons and the
patient viewer are outside GA.

### Dataset-specific optional features

Core pretraining accepts arbitrary mapped modality names; it no longer requires
HPP's RNA, microbiome, or DEXA modalities. When `split` or
`calendar_year_origin` metadata is absent, the trainer preserves the original
HPP splitting and calendar defaults.

Set `visit_modality` when the source data has a meaningful visit marker. If it
is unset, HPP artifacts retain the historical `_DEXALoader` inference; otherwise
visit-dependent ELIS and multi-visit subsets stay inactive. A multi-visit subject
must contain the marker in at least two distinct encoded years.

Several optional paths retain HPP-specific semantics:

| Feature | Preserved schema assumption |
| --- | --- |
| Random modality subsets | HPP glucose/sleep/diet preferences activate only when those names exist; other datasets use the existing abundance-weighted or uniform branches. |
| Diet handling | Diet modalities use a fixed nutrient list and optional `_DietLoging` suffix. |
| Time-series removal | Recognizes HPP glucose, sleep, diet, and historical suffixes; unmatched modalities are left unchanged. |
| Time-block mixing and synthetic interpolation | Select HPP loader suffixes and safely become no-ops when none match. |
| ELIS augmentation | Requires a configured or inferred visit marker and retains an HPP-specific modality allowlist. |
| Age/gender positional encoding | Uses `birth_event` and `gender` or `gender_at_birth`; the MEDS adapter reserves these names and gender values `0` and `1`. |
| Evaluation and longitudinal analysis | The full `evaluate=True` workflow still selects HPP targets such as BMI, blood pressure, DEXA VAT mass, glucose, and AHI. |

Core next-token pretraining is the supported generic MEDS path. Keep
`evaluate=False` for a first dataset port, then validate any optional feature
against the configured semantic modalities before enabling it.

## Outputs and caches

- Rank-zero metrics are appended to `metrics_dir/metrics.jsonl` (`logs/` by default). Non-finite metric values are recorded as JSON `null`.
- Modality statistics are cached under `<stats_dir>/modality_stats/`.
- Continuous min/max statistics are cached under `<stats_dir>/min_max_stats/`.
- The default `evaluate=False` path does not save a model checkpoint. The
  longitudinal evaluation path saves full checkpoints into the local `checkpoint_dir`
  directory (`checkpoints/` by default).

The current GA formats compare exact adapter contents and dataset ordering.
Refit older tokenizer manifests before preparing new artifacts. Older
mid-training cursor checkpoints cannot resume under the new identity format.
Full resume checkpoints include ordered participant identifiers and can be
larger; keep them with the dataset-derived artifacts rather than distributing
them as model-only weights.

Optional features may also expect:

- `llm_embeddings_path` when `use_LLM_mod_text_embd=True`; and
- files beneath `baseline_results_dir` for longitudinal baseline comparisons.

## Common adjustments

### Use the complete dataset

Set both caps to `None` after validating a smaller run:

```python
max_samples=None,
max_eval_batches=None,
```

### Inspect artifact statistics without training

Set `data_stats_only=True` to load and validate the complete artifact, print its
dataset statistics, and exit before model construction or training. MEDS ragged
artifacts are memory-mapped and shared by train/evaluation views; original dense
artifacts retain their historical loading and copy behavior.

### Run on multiple GPUs

Set `num_gpus` to the number of local devices. Fabric launches the DDP workers;
the entry point remains `python train.py`.

With the default ELIS augmentation active, distributed training requires
`find_unused_parameters=True`. Configuration validation will reject an unsafe
combination.

### Reduce GPU memory pressure

Start by lowering `batch_per_gpu`. Long sequences are also expensive, so lower
`max_seq_length` if needed. Changing the context length alters the research
configuration and should be treated as an experiment, not a transparent runtime
tweak.

### Enable evaluation

Set `evaluate=True` only after training starts successfully. This enables the
preserved evaluation and longitudinal analysis flow, which may require optional
baseline artifacts and substantially more runtime.

## Troubleshooting

**`FileNotFoundError` for the training artifact or configured correlation mask**

Check `data_path` and `correlation_mask_path`. Both paths are resolved from the
working directory, so run the command from the `healthformer/` directory unless you use
absolute paths. Set `correlation_mask_path=null` when no compatible mask is
available.

**CUDA is unavailable or BF16 initialization fails**

Confirm that the NVIDIA driver, CUDA-enabled PyTorch build, and GPU are mutually
compatible. This recipe does not have a CPU fallback.

**The first run appears to pause while scanning data**

When statistics caches do not exist, rank 0 scans the training split and writes
them beneath `stats_dir`. Later runs reuse those files.

**The process runs out of GPU memory**

Lower `batch_per_gpu` first. If that is insufficient, shorten the configured
context while keeping the clipping settings internally consistent.

**Metrics and progress output**

Metrics are stored locally; no tracking account or API key is required. This
source recipe does not include graphical plots or animated progress bars. Numerical
evaluation results, text diagnostics, and local checkpoint saving remain available.
Lightning still installs a progress utility transitively; the direct removal does
not claim that every dependency is absent from the installed environment.

## Repository guide

| File | Responsibility |
| --- | --- |
| `train.py` | Entry point; initializes seeds, Fabric, local metrics, and `Trainer`. |
| `config.py` | Data paths, runtime settings, and experiment defaults. |
| `trainer.py` | Composes trainer mixins and validates the configuration. |
| `trainer_data.py` | Artifact validation, splits, statistics, and data loaders. |
| `trainer_training.py` | Optimizer, losses, metrics, and training loop. |
| `trainer_evaluation.py` | Evaluation loop and top-k metrics. |
| `trainer_longitudinal.py` | Longitudinal prompts, trajectories, and analyses. |
| `trainer_checkpointing.py` | Checkpoint save/load and exact batch-cursor restoration. |
| `model.py` | HealthFormer model and attention implementation. |
| `dataset.py` | Tokenized dataset and augmentations. |
| `samplers.py` | Distributed, evaluation, and resumable batch samplers. |
| `healthformer_meds/` | Small adapter, preparation command, and clinical as-of boundary for standard MEDS data. |
| `docs/meds-reference.md` | MEDS mapping contract, preparation behavior, and limits. |
| `temporal.py` | Calendar-feature encoding and decoding helpers. |
| `runtime.py` | Rank-aware output and shared runtime helpers. |

`Trainer` uses mixins to organize the original research implementation. Each
trainer method has one owner; method bodies are not duplicated across modules.

`trainer_longitudinal.py` contains inherited longitudinal prediction and analysis
methods: visit-based prompts, future-value/trajectory queries, second-visit
prediction, and comparisons with linear baselines. These are optional HPP-oriented
research analyses, separate from the optimizer loop in `trainer_training.py` and
next-value metrics in `trainer_evaluation.py`. The MEDS quick start keeps
`evaluate=false` and runs native metrics explicitly; its clinical probes use
`scripts/meds_workflow.py` and `experiments/clinical_probe.py`. Setting
`evaluate=true` in the original trainer also enters its inherited longitudinal
path, which needs compatible visit/modality metadata and supporting inputs.
The longitudinal mixin is still imported by `Trainer`, so removing the file
would require changing that composition even when its analyses are disabled.

## Release scope

This release preserves the model architecture, token/modality/time semantics,
augmentations, participant split, losses, optimizer behavior, evaluation logic,
longitudinal analyses, and checkpoint format from the research pipeline.

The following are not yet included:

- raw HPP data or other training data;
- HPP raw-data preprocessing or tokenizer-training code;
- a trained HPP tokenizer, model checkpoint, or correlation mask;
- a public, credentialed-MIMIC-reproducible clinical benchmark bundle; local
  development results and their limitations are documented separately.

## Third-party source and licensing

Parts of the transformer scaffold and learning-rate schedule were adapted from
nanoGPT, whose retained material is MIT-licensed. The source revision, local
symbol map, and retained license are recorded
in [`third_party/nanogpt/README.md`](third_party/nanogpt/README.md) and
[`third_party/nanogpt/LICENSE`](third_party/nanogpt/LICENSE).

The MIMIC_IV_MEDS conversion patch retains MIT-licensed upstream context; its
license is in [`third_party/mimic_iv_meds/LICENSE`](third_party/mimic_iv_meds/LICENSE).

The full direct-dependency inventory, license identifiers, adapted-source
revisions, and notices are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). This repository is licensed
under the [Apache License 2.0](LICENSE).

## References

- [HealthFormer paper](https://arxiv.org/abs/2604.27899)
