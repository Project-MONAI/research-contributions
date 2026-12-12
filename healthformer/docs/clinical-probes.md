# Clinical probe reproduction

The MIMIC ICU mortality/hypotension tasks and frozen-probe protocol below are
later extensions, not results reported in the HealthFormer paper. The paper
already described mean-pooled representations and downstream clinical analyses;
see [code provenance](code-provenance.md) for the distinction.

Clinical probes are included in the GA scope alongside the native MEDS training
workflow. They evaluate frozen HealthFormer representations with train-fitted
logistic regression and compare pretrained, actual random-initialization, and
training-prevalence arms. Peer models and the patient viewer are separate from
this workflow and are outside GA.

Start with [the MIMIC-IV Demo quick start](meds-quickstart.md). All labels,
embeddings, predictions, assignments, statistics, and weights below are generated
locally from your own data; none are included in the source distribution.

## 1. Fetch the task definitions and install ACES

Keep the converter environment, ACES environment, and HealthFormer training
environment separate. From the `healthformer/` directory, with `HF_REPO` and
`HF_DEMO` set as in the quick start:

```bash
git clone https://github.com/Medical-Event-Data-Standard/MEDS-DEV.git \
  "$HF_REPO/data/tools/MEDS-DEV"
git -C "$HF_REPO/data/tools/MEDS-DEV" checkout \
  60b678c4b19c5075c6f134dee28ec4d4896ce703

uv venv --python 3.12 "$HF_REPO/data/aces-env"
uv pip install --python "$HF_REPO/data/aces-env/bin/python" \
  -r "$HF_REPO/requirements/labels.txt"

HF_TASKS="$HF_REPO/data/tools/MEDS-DEV/src/MEDS_DEV"
```

The [label requirements](../requirements/labels.txt) list the direct imports
used by the labels workflow: ACES, OmegaConf, and PyArrow.

The pinned definitions are external upstream code, retained in their own
checkout with their attribution. See the pinned
[ICU mortality task](https://github.com/Medical-Event-Data-Standard/MEDS-DEV/blob/60b678c4b19c5075c6f134dee28ec4d4896ce703/src/MEDS_DEV/tasks/mortality/in_icu/first_24h.yaml),
[hypotension task](https://github.com/Medical-Event-Data-Standard/MEDS-DEV/blob/60b678c4b19c5075c6f134dee28ec4d4896ce703/src/MEDS_DEV/tasks/abnormal_lab/vital/hypotension/first_24h.yaml),
and [MIMIC predicates](https://github.com/Medical-Event-Data-Standard/MEDS-DEV/blob/60b678c4b19c5075c6f134dee28ec4d4896ce703/src/MEDS_DEV/datasets/MIMIC-IV/predicates.yaml).

| Task identifier | Prediction and eligibility |
| --- | --- |
| `mortality/in_icu/first_24h` | Inputs through ICU hour 24; excludes death/discharge through hour 48; predicts subsequent death within that ICU stay. This is not hospital or 30-day mortality. |
| `abnormal_lab/vital/hypotension/first_24h` | Inputs through hospital hour 24, no earlier low MAP, age/48-hour stay eligibility, and a MAP observation in hours 24–48; predicts MAP <65 in that interval. |

Both are retrospective tasks whose eligibility uses future information. They
are research benchmarks, not deployable alert definitions. The exact upstream
YAML is authoritative; do not substitute similarly named outcomes.

## 2. Build labels from the unfiltered MEDS source

```bash
"$HF_REPO/data/aces-env/bin/python" scripts/meds_workflow.py labels \
  --meds "$HF_DEMO/meds" \
  --task-config "$HF_TASKS/tasks/mortality/in_icu/first_24h.yaml" \
  --predicates "$HF_TASKS/datasets/MIMIC-IV/predicates.yaml" \
  --output "$HF_DEMO/labels-mortality"

"$HF_REPO/data/aces-env/bin/python" scripts/meds_workflow.py labels \
  --meds "$HF_DEMO/meds" \
  --task-config "$HF_TASKS/tasks/abnormal_lab/vital/hypotension/first_24h.yaml" \
  --predicates "$HF_TASKS/datasets/MIMIC-IV/predicates.yaml" \
  --output "$HF_DEMO/labels-hypotension"
```

The wrapper uses the canonical patient split metadata, filters to train/tuning
before querying ACES, and writes per-split Parquet labels and a provenance
receipt. Each patient must occupy one complete event shard. Task extraction
needs the full converter vocabulary, including discharge/death/ICU events that
the model's mapping may not select. Do not derive labels from the tokenized
artifact or from a model's predictions.

You can also supply externally generated label directories containing
`train/*.parquet` and `tuning/*.parquet`, with these non-null fields:

| Field | Arrow type |
| --- | --- |
| `subject_id` | `int64` |
| `prediction_time` | `timestamp[us]`, no timezone |
| `boolean_value` | `bool` |

Keys `(subject_id, prediction_time)` must be unique. Every patient must exist
in the prepared artifact and agree with its split. Multiple labeled stays for
one patient are allowed and must remain together in every inner split.

## 3. Export both frozen model arms

Use the training environment from the quick start:

```bash
python scripts/meds_workflow.py export \
  --config "$HF_DEMO/run-small/config.json" \
  --artifact "$HF_DEMO/artifact.pt" --stats "$HF_DEMO/run-small/stats" \
  --labels "$HF_DEMO/labels-mortality" \
  --initial-weights "$HF_DEMO/run-small/initial.pt" \
  --weights "$HF_DEMO/run-small/weights.pt" \
  --task mortality/in_icu/first_24h \
  --output "$HF_DEMO/probe-mortality"
```

Repeat with `--labels "$HF_DEMO/labels-hypotension"`, task
`abnormal_lab/vital/hypotension/first_24h`, and output
`"$HF_DEMO/probe-hypotension"`.

Export uses CUDA BF16, batch 2 by default, no dropout/augmentation, the resolved
model configuration, and the training normalization statistics. It loads plain
state dictionaries strictly. For your own previously trained weights, provide the
resolved JSON config, matching artifact,
stats, and actual initial weights. A trainer `.m` checkpoint is not a plain
state dictionary; extract its `model_state_dict` in your trusted local workspace
first. Never load untrusted PyTorch artifacts.

Verify the config/artifact/tokenizer/statistics/checkpoint identities against
your training receipt before export. Matching tensor shapes alone does not
prove vocabulary or normalization compatibility. The wrapper records supplied
input paths and configuration provenance; it cannot authenticate an arbitrary
model's provenance from weight tensors alone. Export also saves independent,
private reference copies of both representation files in `references/`. These
copies require additional local disk equal to the two representation files.
Keep them with the export: fitting compares complete Arrow table contents and
metadata against these references, then uses those same validated in-memory
tables throughout fitting. The references contain the same patient-level
material as the exports and need the same restricted local handling.

The shared `LabeledAsOfDataset` applies an inclusive `event_time <= prediction_time`
cutoff with exact microseconds, keeps static and birth anchors, and retains
recent timed history if context is exceeded. The representation is
`released_no_sink_shifted_prefix_mean_v1`: the final retained event supplies the
last modality/time query, its value is not an input, and hidden states are
mean-pooled over valid shifted positions. This is distinct from native
earliest-prefix next-value evaluation and from an unconditioned encoder.

## 4. Fit and score the probes

```bash
python scripts/meds_workflow.py fit --representations "$HF_DEMO/probe-mortality" \
  --assignments /path/to/mortality-train-assignments.parquet
python scripts/meds_workflow.py fit --representations "$HF_DEMO/probe-hypotension" \
  --assignments /path/to/hypotension-train-assignments.parquet
```

The wrapper calls the existing reviewed fitter in
[`experiments/clinical_probe.py`](../experiments/clinical_probe.py):

1. Select `C` independently for each arm from `0.001, 0.01, 0.1, 1, 10` by
   sklearn average precision on a shared patient-group inner-tuning split of
   canonical train; ties prefer smaller `C`.
2. Fit `StandardScaler` and logistic regression within each candidate's
   inner-training partition; refit the selected pipeline on all canonical train.
3. Evaluate canonical tuning once and write AP, AUROC, Brier score, log loss,
   probabilities, source paths, convergence checks, and version information.

`--assignments` is required. Supply exact archived `subject_id`/`inner_split`
assignments (`inner_train` or `inner_tuning`), covering every canonical-training
patient once. Both inner partitions must contain both label classes. For a new
study, prepare and freeze these assignments under your declared research
protocol before fitting. The release does not generate or substitute a split.
Reuse the same assignments for every compared checkpoint; existing archived
assignment files remain usable, so historical cohorts need not change. The
logistic fitter seed is 20261017. An existing output is not overwritten; use a
fresh export directory when changing inputs.

The current workflow writes version-2 run, representation, label and probe
receipts. Representation manifests from older workflow versions are rejected;
re-export into a new directory to create the independent references. The old
standalone expected-assignment setting is retired. Standalone probe runs
use the explicit assignment file and the same reference validation as the
wrapper. Partial export output remains local after failure; use a fresh output
directory instead of overwriting a partial export.

The Demo may not support both classes in every required partition. Empty or
single-class cohorts stop the workflow; no artificial examples, labels, or
alternative splits are inserted. A failed Demo clinical smoke does not establish
a model failure. Use full MIMIC for adequately sized clinical cohorts.

## Reproducing your training and probe run

Use the initial and final weights saved by the quick start and run the export/fit
steps above for both tasks. To compare runs, match the data release, converter
commit/patch, patient splits, mapping, fitted vocabulary/statistics, training
configuration, target policy, label definitions, context/pooling policy,
assignments, code revision, and dependency versions. Keep all generated inputs
and results in your own authorized workspace.

The Demo exercises the interfaces; its small cohorts do not establish clinical
quality or reproduce paper scores. Full MIMIC requires a new local preparation
and training run. This release supplies no historical study results or weights.
Freeze analyses before inspecting held-out data, and disclose any preprocessing
or cohort-QC exposure. Retrospective event-time cutoffs and task eligibility do
not establish prospective clinical validity.
