#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_mimic_demo.sh (--demo-dir PATH | --meds-dir PATH) [--prepare-only]

Use your local MIMIC-IV Demo 2.2 tables (--demo-dir, containing hosp/ and icu/)
or already converted MEDS data (--meds-dir), then prepare, train and evaluate.
No dataset or converter is downloaded. --prepare-only stops before GPU training.

HEALTHFORMER_PYTHON selects the configured training Python (.venv/bin/python).
MIMIC_IV_MEDS_BIN selects an already installed meds-extract-run executable.
MIMIC_DEMO_DIR or MIMIC_DEMO_MEDS may supply the corresponding local input path.
See docs/meds-quickstart.md for prerequisites and manual data acquisition.
EOF
}

demo=${MIMIC_DEMO_DIR:-}
meds=${MIMIC_DEMO_MEDS:-}
prepare_only=false
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prepare-only) prepare_only=true; shift ;;
        --demo-dir|--meds-dir)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                usage >&2; exit 2
            fi
            if [[ "$1" == --demo-dir ]]; then demo=$2; else meds=$2; fi
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -z "$demo" && -z "$meds" ]] || [[ -n "$demo" && -n "$meds" ]]; then
    printf 'Provide exactly one local input: --demo-dir or --meds-dir.\n' >&2
    usage >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${HEALTHFORMER_PYTHON:-"$repo/.venv/bin/python"}
converter=${MIMIC_IV_MEDS_BIN:-meds-extract-run}
if [[ -n "$demo" ]]; then
    if [[ ! -d "$demo/hosp" || ! -d "$demo/icu" ]]; then
        printf 'Demo input must contain existing hosp/ and icu/ directories.\n' >&2
        exit 2
    fi
    demo=$(cd -- "$demo" && pwd)
    if ! converter=$(command -v "$converter"); then
        printf 'Install the pinned converter first; set MIMIC_IV_MEDS_BIN.\n' >&2
        exit 1
    fi
    if [[ "$converter" != /* ]]; then converter="$PWD/$converter"; fi
else
    if [[ ! -d "$meds/data" || ! -f "$meds/metadata/subject_splits.parquet" ]]; then
        printf 'MEDS input must contain data/ and metadata/subject_splits.parquet.\n' >&2
        exit 2
    fi
    meds=$(cd -- "$meds" && pwd)
fi
if ! python=$(command -v "$python"); then
    printf 'Set up the Python environment in docs/meds-quickstart.md.\n' >&2
    exit 1
fi
if [[ "$python" != /* ]]; then python="$PWD/$python"; fi
if [[ "$prepare_only" == false ]]; then
    "$python" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Training requires a CUDA GPU with BF16 support. Use --prepare-only on CPU.")
PY
fi

cd -- "$repo"
mkdir -p data
run_dir=$(mktemp -d "$repo/data/mimic-demo.XXXXXX")
printf 'Writing demo outputs to %s\n' "$run_dir"
if [[ -n "$demo" ]]; then
    meds="$run_dir/meds"
    # The converter launches its stage commands by name from its own bin directory.
    PATH="$(dirname -- "$converter"):$PATH" "$converter" spec=MIMIC-IV dataset_key=demo \
        do_download=false "input_dir=\"$demo\"" "output_dir=\"$meds\""
fi

adapter=docs/examples/mimic_iv_demo_mapping.json
"$python" -m healthformer_meds tokenizer-fit --meds "$meds" --adapter "$adapter" \
    --output "$run_dir/tokenizer.json"
"$python" -m healthformer_meds prepare --meds "$meds" --adapter "$adapter" \
    --tokenizer "$run_dir/tokenizer.json" --output "$run_dir/artifact.pt"

if [[ "$prepare_only" == false ]]; then
    "$python" scripts/meds_workflow.py train --config configs/meds_demo.json \
        --artifact "$run_dir/artifact.pt" --output "$run_dir/run-small"
fi
