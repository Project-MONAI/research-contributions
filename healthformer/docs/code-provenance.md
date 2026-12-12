# Original recipe and later extensions

This guide separates code lineage from claims about experiments. Shipping a
component in GA does not mean that the paper evaluated it. These labels describe
implementation provenance, not a reassignment of copyright or third-party credit.

## Sources and limits

The scientific reference is [*Simulating clinical interventions with a generative
multimodal model of human physiology*, arXiv v1](https://arxiv.org/abs/2604.27899v1).

This source combines author-derived HealthFormer methods and later integration
and release engineering. **Inherited** below describes methods carried forward
from the original recipe; it does not establish which author wrote each line,
or that every default and optional path was used in the paper. Later adaptations
are described explicitly rather than inferred from filenames.

## Inherited methods and release engineering

| Component | Original recipe functionality | Interpretation |
| --- | --- | --- |
| `model.py` | Decoder transformer, multimodal token/continuous/time representations, conditional next-value query mechanism, and original loss machinery. | Author-derived HealthFormer implementation, with the later changes listed below. The transformer scaffold retains its nanoGPT attribution. |
| `dataset.py`, `temporal.py`, `samplers.py` | Sequence loading, calendar helpers, augmentations, and sampling machinery. | Original recipe infrastructure; MEDS/ragged adaptations are later additions. |
| `trainer_longitudinal.py` | Longitudinal prompting, trajectory generation, and analysis paths. | Inherited research functionality. Inclusion does not establish validation of those paths on MEDS or MIMIC. |
| `train.py`, `trainer.py`, `trainer_*.py`, `config.py`, `runtime.py` | Training/evaluation orchestration, modular trainer organization, configuration, and checkpoint infrastructure. | Mix of author-derived training logic and release engineering. Module boundaries, exact cursor/RNG checkpointing, CLI handling, and defaults should not be presented as separate paper contributions. This release uses local JSONL metric logging. |
| Final-layer mean pooling | The paper describes participant representations obtained by averaging non-padding final-layer states, followed by downstream analyses including Cox models. | Representation extraction and clinical prediction are not new ideas introduced by the MIMIC extension. The particular ICU task and probe protocol below are new to this recipe. |

The paper's HPP preprocessing and tokenizer-training implementation were not
included in this source release. The MEDS preparation code is a later
implementation with explicit integration choices, not a recovered or
byte-identical copy of the HPP preprocessing.

## Later extensions included in GA

The following code and workflows were added after the original recipe. Their specific
MEDS/MIMIC protocols and results are **not reported in the linked paper**.

| Paths | Extension and purpose |
| --- | --- |
| `healthformer_meds/` | MEDS adapter, train-fitted vocabulary/numeric transforms, ragged memory-mapped artifacts, medication handling, QC/bin audits, shared prediction-target eligibility, and as-of clinical representation support. |
| `scripts/meds_workflow.py` | Portable training, ACES labeling, representation export, and frozen-probe fitting workflow. |
| `docs/examples/meds_mapping.json`, `docs/examples/mimic_iv_demo_mapping.json` | Example dataset mappings, including the deliberately small Demo measurement selection. These are not the original paper's feature inventory. |
| `docs/examples/mimic_iv_3_1_pharmacy_time_fix.patch` | Converter timestamp correction for the full MIMIC-IV workflow, with upstream licensing retained. |
| `configs/meds_demo.json` | Small MIMIC-IV Demo configuration for exercising the workflow, not a paper training configuration. |
| `experiments/clinical_probe.py`, `experiments/native_evaluation.py` | MIMIC evaluation/probe tooling. The ICU mortality and hypotension tasks use externally sourced ACES/MEDS-DEV definitions, frozen pretrained and actual random-initialization arms, a prevalence baseline, and train-only probe selection/refitting. |
| `tests/`, `requirements.txt`, `requirements/` | Integration regression checks and direct dependency pins. These are engineering additions, not paper experiments. |
| MEDS, clinical, dataset-extension, and provenance documentation | Later researcher-facing guidance. The README and third-party notices also contain updates relative to the baseline. |

The clinical extension's exact landmark/history policy, shifted-query pooling
implementation, patient-group inner assignments, and standardized logistic
selection/refit procedure must be identified when comparing results. They are
not interchangeable with the paper's downstream analyses merely because both
use frozen representations. ACES, MEDS, MEDS-DEV, and the MIMIC converter are
upstream projects, not methods invented by this extension; see
[third-party notices](../THIRD_PARTY_NOTICES.md).

## Inherited files with later behavior changes

These files have mixed provenance. Reusing an inherited architecture does not
mean that the GA code has identical training semantics to the original recipe.

| File | Later changes relevant to interpreting results |
| --- | --- |
| `model.py` | Embeddings-only forward fast path; configurable year vocabulary size; instance-config loss handling; explicit target eligibility and corresponding loss denominator/exclusions. The fast path is new engineering, not a claim to invent representation extraction. |
| `dataset.py` | Ragged subject slices, collation and prefix handling; guards around HPP-specific assumptions; Gaussian-noise augmentation correction so perturbations apply only to selected positions. The correction is not a new augmentation method. |
| `config.py`, `trainer.py`, `trainer_data.py` | MEDS/ragged loading and metadata validation, canonical patient splits, train-fitted statistics, optional correlation-mask handling, and explicit context-only/ignored target policy. |
| `samplers.py`, `trainer_training.py` | Ragged subject/length access and cross-rank batch padding, plus optional-feature/runtime guards. |
| `trainer_evaluation.py` | Ragged modality access and shared target eligibility during evaluation. |
| `trainer_longitudinal.py` | Subject-row lookup adapted to ragged storage; underlying longitudinal methods are inherited. |
| `trainer_checkpointing.py` | Explicit checkpoint destination and target-policy compatibility checks on resume; checkpoint infrastructure itself predates the extension. |
| `train.py` | Merge file/CLI configuration before applying configured random seeds. |

For example, the Demo excludes context-only birth/gender/admission tokens from
prediction targets and disables temporal masking explicitly. Other configurations
can use a different policy. Preserve each run's configuration,
fitted inputs, and code revision; do not compare losses or resume checkpoints
as though all versions scored the same positions.

MEDS numeric fitting also makes explicit choices about outlier handling,
quantile calculation, bin caps, and unknown values. Those choices do not
establish an exact reproduction of preprocessing not included in this source
release. See the [MEDS reference](meds-reference.md) for the
implemented behavior. Freeze the analysis before inspecting held-out data,
and disclose preprocessing or cohort-QC exposure when reporting results.

## Reproduction claims and review

Use **original HealthFormer method/author-derived core**, **release engineering**,
and **later MEDS/MIMIC extension** as separate descriptions. The Demo validates
the integration. Full MIMIC experiments exercise the extension. Neither should
be described as reproducing the paper's HPP training run or its numerical results.
No HPP/MIMIC data, fitted artifacts, or checkpoints ship in this code-only release.
Clinical probes ship; peer-model integrations and the viewer remain outside GA.

When comparing versions, retain the exact source revisions and configuration
used for each experiment. Source exports do not include development history.
Existing [nanoGPT attribution](../third_party/nanogpt/README.md) and other license
notices apply independently of this provenance classification.
