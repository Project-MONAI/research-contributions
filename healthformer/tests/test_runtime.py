# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local metric persistence and distributed writer boundaries."""

import json
from types import SimpleNamespace

import torch
import pytest
from omegaconf import OmegaConf

import runtime
from trainer_checkpointing import TrainerCheckpointingMixin


def test_local_metrics_handle_tensors_nonfinite_values_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'fabric', None)
    monkeypatch.setattr(runtime, '_metrics_path', None)
    runtime.configure_metrics(tmp_path)
    runtime.log_metrics({'loss': torch.tensor(1.25), 'invalid': float('nan'),
                         'values': [float('inf'), 3]})
    runtime.configure_metrics(tmp_path)
    runtime.log_metrics({'epoch': 2})
    records = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert len(records) == 2
    assert records[0]['metrics'] == {'loss': 1.25, 'invalid': None, 'values': [None, 3]}
    assert records[1]['metrics'] == {'epoch': 2}


def test_nonzero_rank_never_creates_or_appends_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'fabric', SimpleNamespace(global_rank=0))
    monkeypatch.setattr(runtime, '_metrics_path', None)
    runtime.configure_metrics(tmp_path)
    runtime.log_metrics({'epoch': 1})
    initial = (tmp_path / 'metrics.jsonl').read_bytes()
    runtime.fabric.global_rank = 1
    runtime.log_metrics({'epoch': 2})
    assert (tmp_path / 'metrics.jsonl').read_bytes() == initial
    runtime.configure_metrics(tmp_path / 'rank-one')
    runtime.log_metrics({'epoch': 3})
    assert not (tmp_path / 'rank-one').exists()


@pytest.mark.parametrize('explicit_directory', [False, True])
def test_checkpoint_is_saved_locally_without_tracker_run(tmp_path, monkeypatch, explicit_directory):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [])
    directory = tmp_path / 'custom' if explicit_directory else None
    trainer = SimpleNamespace(
        config=OmegaConf.create({'compile': False, 'checkpoint_dir': str(directory) if directory else None}),
        _accumulation_checkpoint_state=lambda: {'version': 1},
        _active_train_cursor_checkpoint_state=lambda: {'batch': 2},
        model=SimpleNamespace(state_dict=lambda: {'weight': torch.tensor(2.)}),
        optimizer=SimpleNamespace(state_dict=lambda: {}),
        train_sampler=SimpleNamespace(state_dict=lambda: {'epoch': 1}),
        fabric=SimpleNamespace(save=lambda filename, state: torch.save(state, filename)),
        it=2, current_batch_index=2, epoch=1, best_val_loss=0.5,
        best_val_acc_top1=0.2, best_val_acc_top5=0.4, best_val_acc_top10=0.6,
        best_tracked_metrics={'loss': 0.5},
    )
    filename = TrainerCheckpointingMixin.save_model(trainer, data=(2, 1))
    from pathlib import Path
    assert Path(filename).resolve() == (directory or tmp_path / 'checkpoints') / 'model_last.m'
    checkpoint = torch.load(filename, weights_only=False)
    assert checkpoint['model_state_dict']['weight'].item() == 2.
    assert checkpoint['train_cursor_state'] == {'batch': 2}
