# MEDS adapter and artifact reference

Start with the [public Demo quick start](meds-quickstart.md), then use
[the dataset-extension guide](dataset-extension.md) for another source. This
reference describes interfaces and preprocessing; local research reports and
dataset-derived outputs are outside the code-only GA distribution.

## Source contract

A MEDS root contains event shards under `data/**/*.parquet` and
`metadata/subject_splits.parquet`. Event fields are `subject_id`, `time`, `code`,
and optional `numeric_value`; numeric rules require the last field. Each
subject occupies one contiguous block in one complete shard. Preparation rejects
a subject that reappears later. The split table, not directory names, supplies
patient-level membership. Default source split names are `train`, `tuning`, and
`held_out`; the CLI supports alternative source names.

Static mapped categorical events have null source times. Timestamped mapped
events need timezone-free timestamps. Only encode genuinely time-invariant
information known at prediction time as static: all static facts survive the
clinical as-of cutoff.

## Mapping and train-only fit

The adapter schema is `healthformer_meds.adapter.v1`. An exact `code` or a
categorical `prefix` selects an event. Exact rules win; otherwise the longest
prefix wins. Numeric rules require exact codes and a finite numeric value.
`scale` and `offset` convert units before inclusive `valid_min`/`valid_max`
checks. Multiple numeric rules may share a modality only when they describe
the same measurement in the same final units. Unmatched events and unusable
numeric measurements are omitted and counted, never imputed as zero.
`--strict-numeric-values` makes the latter a fatal QC error.

`tokenizer-fit` reads the selected training split. Categorical vocabularies,
numeric transforms, and quantile bins are fitted there and applied unchanged
to tuning/held out. Unknown categories receive a modality-specific unknown
token. Numeric modalities without finite training measurements are omitted;
subjects with fewer than two retained events are dropped. A usable training
and configured evaluation population must remain.

For each numeric modality, the current fit:

1. Computes population mean and SD on adapter-valid training measurements.
2. Removes values strictly beyond six SD; boundary values survive.
3. Clips retained values to four SD.
4. Upper-caps the clipped values at their linear/type-7 p99.
5. Fits at most 20 linear/type-7 quantile bins by default, collapsing duplicate edges.

The transformed value supplies both the numeric bin and continuous target.
Statistics are not refitted by split. Fitting spills numeric values to temporary
float64 files, with scratch size proportional to mapped training measurements;
`--scratch-dir` chooses the location. Tokenizer schema
`healthformer_meds.tokenizer.v3` stores the exact UTF-8 adapter contents and
checks them byte for byte when reused. Refit after changing any adapter bytes,
including whitespace or line endings. Older tokenizer manifests must be refitted.
The fitted manifest is a dataset-derived artifact,
not a distributable mapping template.

The reserved `birth_event` and `gender_at_birth` modalities implement the
original age/gender semantics. Review them when adapting another dataset; set
`add_age_gender_as_pe=false` if those semantics are unavailable. An encounter
marker is not automatically equivalent to an HPP study visit.

## Chronology and source QC

Inspection, fitting, and preparation reject adjacent mapped timed events over
200 calendar years apart. Fitting checks train only; inspection/preparation
check all selected splits. The check neither rewrites dates nor treats shifted
absolute years as a patient's biological age. Investigate failures in source
conversion. `--allow-large-time-gaps` is an explicit override for intentional
nonclinical timelines, not the default MIMIC workflow.

For full MIMIC-IV 3.1 and the converter commit pinned in the quick start, apply
[`mimic_iv_3_1_pharmacy_time_fix.patch`](examples/mimic_iv_3_1_pharmacy_time_fix.patch)
before conversion. It parses pharmacy start/stop times once and suppresses a
start only when its year exceeds its paired stop year by over 200. Missing
stops and valid stop events remain. This is a directional source-validity rule,
not an absolute-year cutoff or a corrected-date estimate. Use a fresh converter
output directory and keep HealthFormer's timestamp validation enabled afterward.

## Prepared artifact

`healthformer_meds.ragged.v1` stores flat aligned tensors `tokens`,
`continuous_tokens`, `modalities`, `time_expanded`, and `event_time_us`.
`sequence_starts` and `sequence_lengths` locate each subject; `index` and
`split` identify subjects and canonical split labels. Modality maps, vocabulary
offsets, bins, categorical names, temporal sizes, and calendar origin define
the encoding. `torch.load(..., mmap=True)` loads subject slices lazily; batches
pad only to their longest sequence. Load only trusted artifacts/checkpoints.

Calendar order is `[day_of_week, hour, minute, month, year, day_of_month, sleep]`.
Encoded year zero defaults to 1880; timed events must not precede that year.
For earlier data, pass `--calendar-year-origin` to `inspect` and `prepare`.
MEDS has no universal asleep-at-event field,
so sleep stays zero. Exact event times are signed microseconds from the origin;
static events use `-1`. The trainer creates its sink token at runtime.
Structural temporal vocabulary ranges may reflect all selected splits; these
ranges are distinct from train-fitted cleaning statistics and vocabulary.

Native training retains the earliest `max_seq_length` events in each subject's
view; the reusable artifact retains all mapped events. Use a distinct
`dataset_version` and statistics directory after changing mapping, artifact, or
context policy. Nonempty `remove_mods_for_now` and `synthetic_k > 0` mutate the
legacy dense backing tensor and are unsupported for ragged inputs. Select
modalities in the adapter instead.

Training cursor schema version 3 compares exact ordered dataset indices and
participant identifiers. Its lossless integer encoding increases checkpoint size
with the number of participants, and full training checkpoints contain
dataset-derived identity records. Keep them under the same access rules as the
input data. Older version-2 training cursors cannot be resumed in this version;
use the original runtime for those checkpoints.

Medication coverage audits recompute counts from the current source data. They
require the `MEDICATION//START//` rule to set `category_encoding` to
`medication_order_v1` or `medication_drug_name_v1`.
Reusable count caches are unsupported; remove the `counts_cache` argument when
calling `healthformer_meds.medication_coverage.audit`.

The numeric-bin audit fits alternative representatives on train and measures
oracle-bin reconstruction on tuning, excluding held out. It is a preprocessing
diagnostic, not a model-quality metric. Keep its generated reports local.

For clinical labels, exact as-of truncation, pooling, and probe fitting, see
[clinical probes](clinical-probes.md). Keep input versions and fitted transformations fixed when comparing runs.
