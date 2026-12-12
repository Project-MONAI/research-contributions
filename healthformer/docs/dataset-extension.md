# Extend HealthFormer to your dataset

The MEDS adapter and extension interface are later additions to the original
HealthFormer recipe; they were not reported in the paper. See
[code provenance](code-provenance.md).

The integration boundary is **MEDS events plus a JSON adapter**. Convert your
source tables to MEDS with a source-specific converter, then select clinical
measurements and units in the adapter. Keep source-specific ETL and code systems
outside the model. The [MIMIC-IV Demo quick start](meds-quickstart.md) provides
a real-data reference workflow without shipping patient records.

## 1. Produce MEDS and freeze patient splits

Your external MEDS directory needs:

```text
my-meds/
  data/                         # Parquet event shards
  metadata/subject_splits.parquet
```

| Field | Contract |
| --- | --- |
| `subject_id` | Consistent integer patient identity in events and split metadata. |
| `time` | Timezone-free event timestamp; null only for genuinely static facts. Normalize timezone conventions in the source conversion. |
| `code` | String identifying the event and, for numeric rules, its source unit. |
| `numeric_value` | Numeric measurement for codes selected as numeric; otherwise optional. |
| Split metadata | One row per patient with `subject_id` and `split`; default labels are `train`, `tuning`, `held_out`. |

Each patient's complete history must occupy one contiguous block in one shard.
Do not split a patient's rows across files. HealthFormer sorts retained events
within each subject and fails if a subject reappears. Metadata determines splits,
not shard folder names. Freeze splits before fitting any vocabulary or transform.
For alternative source names, pass `--train-split`, `--tuning-split`, and
`--held-out-split` consistently to preparation; tokenizer fitting accepts
`--train-split`. Prepared artifacts use the canonical names.

Choose splits appropriate for your scientific question. Patient isolation alone
does not create a temporal or external validation study. Retain the assignment
algorithm, seed, and source/version records locally.

## 2. Write the adapter

Copy [`docs/examples/meds_mapping.json`](examples/meds_mapping.json) to your own
configuration and replace its rules with codes from your converter's schema.
It is a schema/configuration example, not a patient-data fixture.

| Decision | How to express it |
| --- | --- |
| Select a categorical event | `code` for an exact match or `prefix` for a code family; `kind: categorical`. The default category is the source code. |
| Collapse categories deliberately | Supply a fixed `category`; document the information being discarded. |
| Select a numeric measurement | Exact `code`, `kind: numeric`, and a stable `modality` name. Numeric prefix matching is not supported. |
| Convert units | `scale` and `offset`: transformed value = source value × scale + offset. Pool rules only when clinical meaning and final units agree. |
| Reject impossible measurements | Optional inclusive `valid_min`/`valid_max`, applied after conversion. These are validity bounds, not healthy reference ranges. |
| Static information | `static: true` on a categorical rule with a null source time, only when the information is time invariant and known at prediction time. |

Exact matches win over prefixes; the longest matching prefix wins. Unmatched
events are omitted and counted. Missing/nonfinite/out-of-validity numeric values
produce no token and are counted; they are not imputed as zero. Enable
`--strict-numeric-values` to fail on those values during QC.

Review `birth_event` and `gender_at_birth` carefully: they have reserved model
semantics for age/gender encodings, with gender categories `0`/`1`. Do not reuse
those names for other concepts or invent a binary mapping for incompatible
data. If those semantics are unavailable, set `add_age_gender_as_pe=false` in
your configuration and omit those reserved rules. Other modality names can be
dataset-specific. Set `visit_modality` only when a mapped event is an appropriate
visit marker; the original HPP visit-dependent objectives need separate validation.

Do not carry MIMIC-specific validity bounds, medication encodings, or encounter
definitions into a new dataset without review. Use the ordinary categorical
rule for your medication code system unless you intentionally adopt and validate
one of the named MIMIC medication extensions.

## 3. Inspect, fit on train, then freeze

Run from the `healthformer/` directory, using your own external MEDS path:

```bash
python -m healthformer_meds inspect \
  --meds /path/to/my-meds --adapter /path/to/my-mapping.json
python -m healthformer_meds tokenizer-fit \
  --meds /path/to/my-meds --adapter /path/to/my-mapping.json \
  --output data/my-tokenizer.json
python -m healthformer_meds prepare \
  --meds /path/to/my-meds --adapter /path/to/my-mapping.json \
  --tokenizer data/my-tokenizer.json --output data/my-artifact.pt
```

Check mapping coverage, omitted events, units, chronology, train/tuning presence,
and sequence lengths. The generic preflight rejects adjacent mapped event gaps
over 200 years; investigate source errors rather than disabling it to accept
unexplained clinical timestamps. Set `--calendar-year-origin` consistently for
inspection/preparation if your timelines predate the default 1880 origin.

Vocabulary, numeric cleaning statistics, and quantile bins fit on training
patients. Frozen categories map unseen values to an unknown token. Numeric
cleaning removes >6-SD outliers, clips at 4 SD, and upper-caps at train p99
before train-fitted quantile binning. See [the exact reference](meds-reference.md).
Structural temporal vocabulary ranges can reflect the prepared artifact's
selected splits; do not describe all metadata as strictly train-fitted.

Changing any mapping bytes, including whitespace or line endings, requires a new fit.
Version the mapping, tokenizer, artifact, context policy, and configuration as
a unit. Keep fitted artifacts and learned vocabularies under the data source's
release rules; a mapping template and a fitted tokenizer are different assets.

## 4. Train and evaluate the native objective

Start from [`configs/meds_demo.json`](../configs/meds_demo.json), replace
`dataset_version` with your own identifier, and review architecture, context,
target exclusions, and batch size. Run:

```bash
python scripts/meds_workflow.py train \
  --config /path/to/my-config.json --artifact data/my-artifact.pt \
  --output data/my-run
```

This creates fresh train-only statistics, saves actual initial/final weights,
and runs tuning evaluation. Use a new output directory and cache identity for
each artifact/context. Native training uses earliest-event prefixes; the
artifact retains the complete mapped histories. A larger context can cost much
more memory. Preserve padding, global token offsets, unknown categories,
calendar fields, and the full resolved config when loading weights.

The model conditions on the next modality/time. Evaluate that conditional-value
task explicitly. Changing to event-time/type prediction, removing observations
to simulate interventions, or claiming causal effects requires a new protocol.

## 5. Define clinical tasks separately

[The clinical workflow](clinical-probes.md) accepts your own ACES task and
predicate definitions and standard Boolean labels. Keep cohort generation on
the full MEDS events, before the HealthFormer adapter removes unmodeled events.
Freeze task semantics and source availability rules, then export as-of
representations with matching model/artifact/config/statistics. Fit the probe
on train only, select regularization on a patient-group inner split of train,
and evaluate canonical tuning. Reserve held out for a separately frozen final
assessment.

Audit whether an event timestamp represents occurrence, charting, or result
availability. An inclusive occurrence-time cutoff does not establish that the
information was available prospectively. Static null-time fields always enter
context and therefore need particular scrutiny. The clinical history policy
retains static/birth anchors and recent history rather than the native
earliest prefix; it is recorded in exported metadata.

The generic workflow does not require CEHR-BERT, GenHPF, any other peer model,
or the patient viewer. Those components are outside GA. Validate this contract
on your own data and tasks before treating the MIMIC demonstration as evidence
of portability or scientific performance.
