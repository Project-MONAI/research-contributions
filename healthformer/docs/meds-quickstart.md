# MEDS quick start with MIMIC-IV Demo

This is a later MEDS/MIMIC integration workflow, not a paper experiment. See
[code provenance](code-provenance.md) for the original recipe and extension boundary.

Prepare real MEDS events, train a small HealthFormer model, and evaluate its
conditional next-value predictions using your own local download of the
[MIMIC-IV Clinical Database Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/).
The Demo contains 100 patients and is openly accessible under the **Open Data
Commons Open Database License 1.0 (ODbL)**. It is a real patient-data subset, not
synthetic data. Follow PhysioNet's citation and license instructions. The code
in this repository is Apache-2.0; that does not relicense the dataset.

No dataset, fitted tokenizer, checkpoint, or patient-level output is bundled
here. Supply your existing local Demo data; generated files below live under
Git-ignored `data/`. No HealthFormer script downloads the dataset or converter.
The same preparation and clinical-probe code works with authorized full
MIMIC-IV inputs; see [Full MIMIC-IV](#full-mimic-iv).

## 1. Install the environments

Run commands in Bash from the `healthformer/` directory, which is this recipe's
root inside research-contributions and becomes `HF_REPO` below. Use Python 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). For GPU training
and representation export, use a CUDA-capable NVIDIA GPU with BF16 support and
a compatible driver. MEDS preparation and logistic-probe fitting run on CPU.
The small model below is a workflow example, not the full-data MIMIC extension configuration.

```bash
HF_REPO="$PWD"
HF_DEMO="$HF_REPO/data/mimic-iv-demo-2.2"
HF_DEMO_INPUT="/absolute/path/to/mimic-iv-demo/2.2"
HF_CONVERTER="/absolute/path/to/MIMIC_IV_MEDS"
mkdir -p "$HF_DEMO" "$HF_REPO/data/tools"

uv venv --python 3.12 .venv
# Install a CUDA-enabled PyTorch build matching requirements.txt for your platform first.
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The [requirements file](../requirements.txt) lists direct runtime and
clinical-probe dependencies, pinned to versions from the tested Python 3.12
environment. It is not a complete environment lockfile. Install a CUDA-enabled
PyTorch build matching its version and compatible with your driver; record any
version changes and the resolved transitive dependencies. Neither the converter
nor clinical task extraction needs the GPU environment; keep their dependencies
separate.

## 2. Convert your local Demo data

Obtain Demo 2.2 yourself from the linked PhysioNet page and extract it before
running this recipe. Set `HF_DEMO_INPUT` above to the existing directory
containing `hosp/` and `icu/`; the input stays in that location.

Use a separately obtained local checkout of the pinned
[MIMIC_IV_MEDS converter](https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS/tree/7a2b35c608a4671d06e4c3fdf5f656feeaa41a9e)
and its lockfile. Set `HF_CONVERTER` to that checkout. Confirm its revision and
install its environment as a separate setup step:

```bash
git -C "$HF_CONVERTER" rev-parse HEAD
# Expected: 7a2b35c608a4671d06e4c3fdf5f656feeaa41a9e
(
  cd "$HF_CONVERTER"
  uv sync --locked --no-dev --python 3.12
)
```

Convert only the local tables; `do_download=false` is required. That setting
also skips the ten [mimic-code](https://github.com/MIT-LCP/mimic-code) concept-map
CSVs the converter joins against, and the Demo download does not include them.
Fetch them once into the Demo directory with the converter's downloader.
`key=common` selects only the SHA-256-pinned concept maps, so the dataset
tables already in the directory are left alone:

```bash
"$HF_CONVERTER/.venv/bin/meds-extract-download" \
  spec=MIMIC-IV key=common output_dir="$HF_DEMO_INPUT"
```

Then convert. The converter starts its pipeline stages by command name, so put
its environment on `PATH` for this command:

```bash
PATH="$HF_CONVERTER/.venv/bin:$PATH" "$HF_CONVERTER/.venv/bin/meds-extract-run" \
  spec=MIMIC-IV dataset_key=demo do_download=false \
  "input_dir=\"$HF_DEMO_INPUT\"" "output_dir=\"$HF_DEMO/meds\""
```

Keep the dataset's license and citation information. Check that conversion
produced `meds/data/**/*.parquet` and `meds/metadata/subject_splits.parquet`.
The converter owns source-table conversion and patient splits; HealthFormer
does not recreate them from paths. If you already have converted MEDS data,
point the commands below at that local MEDS directory and skip conversion.

For the combined preparation/training helper, use either local input form:

```bash
MIMIC_IV_MEDS_BIN="$HF_CONVERTER/.venv/bin/meds-extract-run" \
  ./scripts/run_mimic_demo.sh --demo-dir "$HF_DEMO_INPUT" --prepare-only
# Or reuse converted data without invoking the converter:
./scripts/run_mimic_demo.sh --meds-dir "$HF_DEMO/meds" --prepare-only
```

Omit `--prepare-only` to train and evaluate the small model on a BF16-capable
CUDA GPU. The helper requires a local input and never fetches a dataset,
converter archive, or Python environment.

## 3. Inspect, fit, and prepare

Use the included Demo mapping for this first run. It selects demographics,
admissions, coded events, medication starts, and numeric physiology. Keep the
mapping and fitted vocabulary fixed when comparing runs.

```bash
python -m healthformer_meds inspect \
  --meds "$HF_DEMO/meds" --adapter docs/examples/mimic_iv_demo_mapping.json

python -m healthformer_meds tokenizer-fit \
  --meds "$HF_DEMO/meds" --adapter docs/examples/mimic_iv_demo_mapping.json \
  --output "$HF_DEMO/tokenizer.json"

python -m healthformer_meds prepare \
  --meds "$HF_DEMO/meds" --adapter docs/examples/mimic_iv_demo_mapping.json \
  --tokenizer "$HF_DEMO/tokenizer.json" --output "$HF_DEMO/artifact.pt"

python -m healthformer_meds numeric-bin-audit \
  --artifact "$HF_DEMO/artifact.pt" --output "$HF_DEMO/numeric-bin-audit.json"
```

Vocabulary, numeric cleaning, and bins fit on training patients only. The
prepared artifact retains canonical split labels, and the default evaluation
uses `tuning`. Keep `held_out` out of development/model selection. The Demo
should retain nonempty train and tuning splits; review the printed counts and
skipped-event diagnostics before training. Numerical counts can change if the
converter, mapping, or preprocessing code changes. See [the MEDS reference](meds-reference.md)
for exact schema, numeric transforms, timestamp checks, and validation rules.

Commands refuse to overwrite prepared outputs. Use a fresh directory when
changing the mapping or dataset; do not reuse a tokenizer from a different fit.

## 4. Train and evaluate a small model

```bash
python scripts/meds_workflow.py train \
  --config configs/meds_demo.json --artifact "$HF_DEMO/artifact.pt" \
  --output "$HF_DEMO/run-small"
```

This trains one epoch of a 2-layer, 128-wide model on 256-event prefixes, with
augmentation disabled and local metric logging enabled, then runs native tuning evaluation.
It saves `config.json`, the actual `initial.pt`, final `weights.pt`, train-only
statistics in `stats/`, and run metadata in `run.json`. These weight files
are for local inference/probes; they are not optimizer/RNG/cursor checkpoints
for exact training resume.

Inspect finite losses and the per-modality evaluation output. This tiny run
checks the data-to-model workflow; it neither reproduces paper scores nor
establishes clinical quality. HealthFormer receives the target modality and
timestamp and predicts its value. It does not autonomously predict the next
event's type or timing.

Birth, recorded gender, and admission markers remain in context but are excluded
from the example's prediction targets. Preserve the target policy belonging
to each checkpoint when evaluating or resuming training.

## 5. Run the clinical probes

Follow [Clinical probe reproduction](clinical-probes.md) to generate the pinned
mortality and hypotension labels, export both saved model arms, and fit the
included frozen logistic-probe protocol. The probe
code is part of GA; peer models and the patient viewer are outside GA.

The Demo is sufficient to exercise data preparation and training. Its small
clinical cohorts may lack a class or produce an empty eligibility/inner split.
In that case the probe must stop; use the full dataset rather than inventing
labels, changing eligibility, or reporting a degenerate AUROC/AP as a benchmark.

## Full MIMIC-IV

Obtain [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) through your own
authorized PhysioNet access. The Demo's open access/license does not apply to
the full dataset. The pinned converter targets full 3.1 rather than Demo 2.2;
this is the same workflow on a different release and population, not a promise
of identical records or metrics.

Before conversion, apply the checked-in pharmacy timestamp fix to a clean
checkout of the same converter commit:

```bash
git -C "$HF_CONVERTER" apply --check \
  "$HF_REPO/docs/examples/mimic_iv_3_1_pharmacy_time_fix.patch"
git -C "$HF_CONVERTER" apply \
  "$HF_REPO/docs/examples/mimic_iv_3_1_pharmacy_time_fix.patch"

HF_FULL="$HF_REPO/data/mimic-iv-full-3.1"
(
  cd "$HF_CONVERTER"
  PATH="$HF_CONVERTER/.venv/bin:$PATH" "$HF_CONVERTER/.venv/bin/meds-extract-run" \
    spec=MIMIC-IV do_download=false \
    input_dir=/absolute/path/to/authorized/mimiciv/3.1 \
    output_dir="$HF_FULL/meds"
)
```

As with the Demo, the input directory also needs the mimic-code concept maps.
Fetch them with the same `key=common` command from
[section 2](#2-convert-your-local-demo-data), pointing `output_dir` at the full
input directory. Do not use `key=demo` there: it selects the Demo tables and
would replace full-data files whose checksums differ.

Repeat steps 3–5 with `HF_DEMO="$HF_FULL"`, fresh tokenizer/artifact/output paths,
and a distinct `dataset_version` in your training config. Keep the mapping
fixed if comparing Demo/full behavior. Keep timestamp validation enabled; see
[the source-QC rationale](meds-reference.md#chronology-and-source-qc).
Resource needs grow substantially; inspection reports artifact/scratch estimates.

All full-data artifacts and checkpoints remain in your authorized workspace.

To adapt another source, continue with [Extend to your dataset](dataset-extension.md).
