# Third-party notices

This file identifies third-party source and libraries used by the HealthFormer
recipe. It is an attribution inventory, not a license for the HealthFormer
project as a whole.

## Adapted source code

### nanoGPT

- Project: <https://github.com/karpathy/nanoGPT>
- Source revision:
  [`f08abb45bd2285627d17da16daea14dda7e7253e`](https://github.com/karpathy/nanoGPT/commit/f08abb45bd2285627d17da16daea14dda7e7253e)
- License: MIT
- Copyright: Copyright (c) 2022 Andrej Karpathy
- Retained copyright and permission notice:
  [`third_party/nanogpt/LICENSE`](third_party/nanogpt/LICENSE)
- Detailed mapping of adapted portions and HealthFormer modifications:
  [`third_party/nanogpt/README.md`](third_party/nanogpt/README.md)

The adapted portions are in `model.py` (`CausalSelfAttention`, `MLP`, `Block`,
the GPT backbone/initialization scaffold, optimizer grouping, and sampling
helpers) and `trainer_training.py` (`get_lr`). The local source files also carry
headers pointing back to this notice.

### build-nanogpt source lineage

Several patterns are a closer textual/structural match to
<https://github.com/karpathy/build-nanogpt> `train_gpt2.py` at revision
[`6104ab1b53920f6e2159749676073ff7d815c1fa`](https://github.com/karpathy/build-nanogpt/commit/6104ab1b53920f6e2159749676073ff7d815c1fa).
These include the `NANOGPT_SCALE_INIT` convention, approximate GELU scaffold,
parameter grouping/fused AdamW selection, and cosine learning-rate schedule.
That upstream revision did not include a standalone license file, but its
README declares `MIT` under its License heading. This exact-revision
declaration is recorded for OSRB review; the separate nanoGPT copyright notice
is not presented as a build-nanogpt copyright notice.

### MIMIC_IV_MEDS converter context

- Project: <https://github.com/Medical-Event-Data-Standard/MIMIC_IV_MEDS>
- Source revision: `7a2b35c608a4671d06e4c3fdf5f656feeaa41a9e` (0.2.0).
- License: MIT.
- Copyright: Copyright (c) 2024 Matthew McDermott.
- Retained upstream license: [`third_party/mimic_iv_meds/LICENSE`](third_party/mimic_iv_meds/LICENSE).
- Shipped adaptation: [`docs/examples/mimic_iv_3_1_pharmacy_time_fix.patch`](docs/examples/mimic_iv_3_1_pharmacy_time_fix.patch)
  changes `src/MIMIC_IV_MEDS/event_configs.yaml` to parse pharmacy start/stop
  timestamps once and suppress only starts failing the documented directional
  year-gap check. Original converter context is preserved in the patch. This
  is conversion source code, not a copy of patient records or fitted artifacts.

Other converter patches and experimental integrations in the development
checkout are outside the explicit GA manifest.

## Imported third-party libraries

The recipe imports the following external libraries. Their source is not
vendored here. Collect the corresponding license materials for the resolved
packages in your release environment.

This inventory covers imports in this source contribution, including conditional
imports and tests. Direct runtime and clinical-probe versions are pinned in
[`requirements.txt`](requirements.txt); direct test dependencies are listed in
[`requirements/test.txt`](requirements/test.txt), and the separate ACES labels
environment uses [`requirements/labels.txt`](requirements/labels.txt). These
files do not lock the complete transitive environment. Optional external packages are installed
by users; their wheels and transitive dependencies are not redistributed in this
source-only archive. A future container or binary distribution needs its own
resolved dependency/license inventory.

| Project/import | Use | Upstream license |
| --- | --- | --- |
| [PyTorch (`torch`)](https://github.com/pytorch/pytorch) | Tensor operations, model, optimizer, data loading | BSD-3-Clause |
| [Lightning (`lightning.fabric`)](https://github.com/Lightning-AI/pytorch-lightning) | Device/distributed runtime | Apache-2.0 |
| [OmegaConf (`omegaconf`)](https://github.com/hydra-ecosystem/omegaconf) | Hierarchical configuration and CLI parsing | BSD-3-Clause |
| [NumPy (`numpy`)](https://github.com/numpy/numpy) | Numerical utilities | BSD-3-Clause |
| [pandas (`pandas`)](https://github.com/pandas-dev/pandas) | Optional embedding-table loading | BSD-3-Clause |
| [Apache Arrow (`pyarrow`)](https://github.com/apache/arrow) | MEDS Parquet scanning | Apache-2.0 |
| [SciPy (`scipy`)](https://github.com/scipy/scipy) | Correlation metrics | BSD-3-Clause |
| [psutil (`psutil`)](https://github.com/giampaolo/psutil) | Host-memory reporting | BSD-3-Clause |
| [scikit-learn (`sklearn`)](https://github.com/scikit-learn/scikit-learn) | Frozen clinical probes, train-only standardization/regularization selection, and metrics | BSD-3-Clause |
| [ACES (`aces`, distribution `es-aces`)](https://github.com/justin13601/ACES) | Optional clinical label extraction from external task definitions; guide pins 0.7.3 | MIT |
| [pytest (`pytest`)](https://github.com/pytest-dev/pytest) | Development and release validation tests | MIT |

License-material references for the imported projects are available in their
upstream repositories:
[PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE),
[Lightning](https://github.com/Lightning-AI/pytorch-lightning/blob/master/LICENSE),
[OmegaConf](https://github.com/omry/omegaconf/blob/master/LICENSE),
[NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt),
[pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE),
[Arrow](https://github.com/apache/arrow/blob/main/LICENSE.txt),
[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt),
[psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE),
[scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING),
[ACES](https://github.com/justin13601/ACES/blob/main/LICENSE), and
[pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE).

Peer-model integrations are outside the GA runtime inventory.

The clinical quick start uses separately obtained MEDS-DEV task/predicate
definitions and the MIMIC_IV_MEDS converter in local upstream checkouts at the revisions named
in the guides. Preserve those projects' license and attribution material in
your local environments. The source release does not bundle their datasets or
generated clinical artifacts. The GA probe entry point does not require peer
models or the patient viewer.


Transitive dependency note: Lightning 2.6.6 requires tqdm (>=4.57.0,<6.0);
HealthFormer no longer imports it directly. The tested environment used tqdm
4.70.1, licensed MPL-2.0 AND MIT. Its source and binaries are not bundled in this
source export. See the [tqdm license](https://github.com/tqdm/tqdm/blob/master/LICENCE).
