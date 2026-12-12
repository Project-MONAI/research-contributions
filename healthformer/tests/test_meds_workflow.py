# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure boundaries for the public workflow; no patient dataset is bundled."""

import json
import stat
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import meds_workflow as workflow


def test_existing_output_is_never_replaced(tmp_path, monkeypatch):
    marker = tmp_path / "keep.txt"
    marker.write_text("preserve")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "meds_workflow.py",
            "train",
            "--config",
            "missing.json",
            "--artifact",
            "missing.pt",
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(FileExistsError):
        workflow.main()
    assert marker.read_text() == "preserve"


def test_export_does_not_silently_refit_missing_training_stats(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dataset_version": "test", "percent_test": 0.2}))
    args = SimpleNamespace(
        config=config,
        artifact=tmp_path / "absent.pt",
        stats=tmp_path / "absent-stats",
        output=tmp_path,
    )
    with pytest.raises(FileNotFoundError, match="refusing to refit"):
        workflow.export(args)


def test_probe_rejects_held_out_before_reading_embeddings(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"held_out_used": True}))
    with pytest.raises(ValueError, match="exclude held_out"):
        workflow.fit(SimpleNamespace(representations=tmp_path, assignments=None))


def test_empty_clinical_cohort_is_not_replaced(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"held_out_used": False}))
    pq.write_table(
        pa.table(
            {
                "subject_id": pa.array([], type=pa.int64()),
                "split": pa.array([], type=pa.string()),
                "boolean_value": pa.array([], type=pa.bool_()),
            }
        ),
        tmp_path / "random_init.parquet",
    )
    with pytest.raises(ValueError, match="exactly train and tuning"):
        workflow.fit(SimpleNamespace(representations=tmp_path, assignments=None))
    assert not (tmp_path / "assignments.parquet").exists()


def probe_inputs(root):
    """Small constructed train/tuning data, with one row per synthetic subject."""
    rows = 12
    table = pa.table({
        "subject_id": pa.array(range(rows), type=pa.int64()),
        "prediction_time": [datetime(2020, 1, 1) + timedelta(days=i) for i in range(rows)],
        "boolean_value": [bool(i % 2) for i in range(rows)],
        "split": ["train"] * 8 + ["tuning"] * 4,
        "representation": pa.FixedSizeListArray.from_arrays(
            pa.array([float(x) for i in range(rows) for x in (i % 2, i / rows)], type=pa.float32()),
            2,
        ),
    })
    for name in ("random_init", "pretrained"):
        path = root / f"{name}.parquet"
        pq.write_table(table, path)
        workflow.preserve_representation(path, root / "references")
    (root / "manifest.json").write_text(json.dumps({
        "schema": "healthformer.workflow.representations.v2",
        "task": "synthetic-task",
        "task_definition_commit": workflow.TASK_COMMIT,
        "held_out_used": False,
        "exports": {name: {"reference": f"references/{name}.parquet"}
                    for name in ("random_init", "pretrained")},
    }))
    assignments = root / "assignments.parquet"
    pq.write_table(pa.table({
        "subject_id": pa.array(range(8), type=pa.int64()),
        "inner_split": ["inner_train", "inner_train", "inner_tuning", "inner_tuning"] * 2,
    }), assignments)
    return assignments, table


def test_probe_requires_explicit_assignments_without_creating_a_split(tmp_path):
    assignments, _ = probe_inputs(tmp_path)
    assignments.unlink()
    with pytest.raises(ValueError, match="Explicit --assignments"):
        workflow.fit(SimpleNamespace(representations=tmp_path, assignments=None))
    assert not assignments.exists()


def test_supplied_assignments_are_reused_without_rewriting(tmp_path):
    assignments, _ = probe_inputs(tmp_path)
    original = assignments.read_bytes()
    workflow.fit(SimpleNamespace(representations=tmp_path, assignments=assignments))
    assert assignments.read_bytes() == original
    result = json.loads((tmp_path / "probe_results.json").read_text())
    assert result["schema_version"] == 2
    assert result["assignment"]["path"] == str(assignments.resolve())
    assert result["inner_selection"]["subjects"] == {"train": 4, "tuning": 4}


def test_probe_rejects_duplicate_supplied_assignments(tmp_path):
    assignments, _ = probe_inputs(tmp_path)
    table = pq.read_table(assignments)
    pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), assignments)
    with pytest.raises(ValueError, match="exactly once"):
        workflow.fit(SimpleNamespace(representations=tmp_path, assignments=assignments))
    assert not (tmp_path / "probe_results.json").exists()


def test_preserved_representation_is_independent_and_never_overwritten(tmp_path):
    path = tmp_path / "arm.parquet"
    path.write_bytes(b"original")
    reference = workflow.preserve_representation(path, tmp_path / "references")
    assert path.stat().st_ino != reference.stat().st_ino
    assert stat.S_IMODE(reference.stat().st_mode) == 0o400
    path.write_bytes(b"modified")
    assert reference.read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        workflow.preserve_representation(path, tmp_path / "references")
    assert reference.read_bytes() == b"original"


def test_probe_rejects_changed_representation_before_fitting(tmp_path):
    assignments, table = probe_inputs(tmp_path)
    changed = table.set_column(table.schema.get_field_index("boolean_value"),
                               "boolean_value", pa.array([False] * table.num_rows))
    pq.write_table(changed, tmp_path / "pretrained.parquet")
    with pytest.raises(RuntimeError, match="preserved reference"):
        workflow.fit(SimpleNamespace(representations=tmp_path, assignments=assignments))
    assert not (tmp_path / "probe_results.json").exists()


def test_probe_rejects_hardlinked_reference(tmp_path):
    from experiments import clinical_probe as probe
    assignments, _ = probe_inputs(tmp_path)
    reference = tmp_path / "references" / "pretrained.parquet"
    reference.unlink()
    reference.hardlink_to(tmp_path / "pretrained.parquet")
    with pytest.raises(RuntimeError, match="independent copy"):
        probe.load_inputs(tmp_path, assignments)


def test_representation_preservation_rejects_nonprivate_directory(tmp_path):
    path = tmp_path / "arm.parquet"
    path.write_bytes(b"original")
    directory = tmp_path / "references"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    with pytest.raises(ValueError, match="private ordinary directory"):
        workflow.preserve_representation(path, directory)
    assert not (directory / path.name).exists()


def test_probe_reuses_the_validated_snapshot_after_source_files_change(tmp_path, monkeypatch):
    from experiments import clinical_probe as probe
    assignments, _ = probe_inputs(tmp_path)
    inputs = probe.load_inputs(tmp_path, assignments)
    (tmp_path / "pretrained.parquet").write_bytes(b"changed after validation")
    assignments.write_bytes(b"changed after validation")
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "ASSIGNMENTS", assignments)
    monkeypatch.setattr(probe, "TASK", "synthetic-task")
    probe.main(inputs=inputs)
    result = json.loads((tmp_path / "probe_results.json").read_text())
    assert result["subjects"] == {"train": 8, "tuning": 4}
    assert result["inner_selection"]["subjects"] == {"train": 4, "tuning": 4}


def test_probe_rejects_legacy_manifest_instead_of_disabling_validation(tmp_path):
    from experiments import clinical_probe as probe
    assignments, _ = probe_inputs(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest.pop("schema")
    with pytest.raises(RuntimeError, match="re-export"):
        probe.load_inputs(tmp_path, assignments, manifest=manifest)


def test_probe_rejects_retired_assignment_setting_before_creating_outputs(tmp_path, monkeypatch):
    from experiments import clinical_probe as probe
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setenv("HEALTHFORMER_PROBE_ASSIGNMENTS_SHA256", "retired-value")
    with pytest.raises(RuntimeError, match="Legacy expected-assignment setting"):
        probe.main()
    assert not (tmp_path / "probe_results.json").exists()


def test_workflow_does_not_silently_run_distributed_config():
    with pytest.raises(ValueError, match="one GPU"):
        workflow.initialize({"num_gpus": 2, "precision": "bf16"})


@pytest.fixture
def local_demo_runner(tmp_path, monkeypatch):
    import shutil
    repo = tmp_path / 'recipe'
    (repo / 'scripts').mkdir(parents=True)
    script = repo / 'scripts/run_mimic_demo.sh'
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'scripts/run_mimic_demo.sh', script)
    calls = tmp_path / 'calls.jsonl'
    executable = tmp_path / 'local-tool'
    executable.write_text(
        '#!' + sys.executable + '\n'
        'import json, os, sys\n'
        'with open(os.environ["HF_TEST_CALLS"], "a") as f:\n'
        '    f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
    )
    executable.chmod(0o755)
    monkeypatch.setenv('HEALTHFORMER_PYTHON', str(executable))
    monkeypatch.setenv('MIMIC_IV_MEDS_BIN', str(executable))
    monkeypatch.setenv('HF_TEST_CALLS', str(calls))
    monkeypatch.delenv('MIMIC_DEMO_DIR', raising=False)
    monkeypatch.delenv('MIMIC_DEMO_MEDS', raising=False)
    return repo, script, calls


def test_demo_requires_local_input_before_creating_outputs(local_demo_runner):
    import subprocess
    repo, script, calls = local_demo_runner
    result = subprocess.run(['bash', str(script), '--prepare-only'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'Provide exactly one local input' in result.stderr
    assert not (repo / 'data').exists()
    assert not calls.exists()


def test_demo_converter_uses_local_tables_and_disables_downloads(local_demo_runner, tmp_path):
    import subprocess
    _, script, calls = local_demo_runner
    raw = tmp_path / 'demo tables with spaces'
    (raw / 'hosp').mkdir(parents=True)
    (raw / 'icu').mkdir()
    marker = raw / 'hosp/patients.csv.gz'
    marker.write_bytes(b'local input remains untouched')
    result = subprocess.run(['bash', str(script), '--demo-dir', str(raw), '--prepare-only'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(commands) == 3
    assert 'do_download=false' in commands[0]
    assert 'dataset_key=demo' in commands[0]
    assert 'input_dir="' + str(raw) + '"' in commands[0]
    assert commands[1][:3] == ['-m', 'healthformer_meds', 'tokenizer-fit']
    assert commands[2][:3] == ['-m', 'healthformer_meds', 'prepare']
    assert marker.read_bytes() == b'local input remains untouched'


def test_demo_reuses_local_meds_without_invoking_converter(local_demo_runner, tmp_path):
    import subprocess
    _, script, calls = local_demo_runner
    meds = tmp_path / 'converted demo with spaces'
    (meds / 'data').mkdir(parents=True)
    (meds / 'metadata').mkdir()
    (meds / 'metadata/subject_splits.parquet').touch()
    result = subprocess.run(['bash', str(script), '--meds-dir', str(meds), '--prepare-only'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert len(commands) == 2
    assert all(command[:2] == ['-m', 'healthformer_meds'] for command in commands)
    assert all(command[command.index('--meds') + 1] == str(meds) for command in commands)


def test_demo_rejects_missing_raw_tables_without_outputs(local_demo_runner, tmp_path):
    import subprocess
    repo, script, calls = local_demo_runner
    raw = tmp_path / 'not-a-demo'
    raw.mkdir()
    result = subprocess.run(['bash', str(script), '--demo-dir', str(raw), '--prepare-only'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'hosp/ and icu/' in result.stderr
    assert not calls.exists()
    assert not (repo / 'data').exists()
