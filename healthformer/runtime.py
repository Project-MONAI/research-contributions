# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank-aware printing, local JSONL metrics, and shared runtime state."""

import builtins
import json
import math
import time
from pathlib import Path

fabric = None
_metrics_path = None
original_print = builtins.print
evaluated_last = {'0': time.time() - 3600 * 10}


def is_rank_zero():
    return fabric is None or fabric.global_rank == 0


def print_rank_zero(*args, **kwargs):
    if is_rank_zero():
        return original_print(*args, **kwargs)


def configure_metrics(directory):
    """Append this run's metrics locally; only rank zero creates the file."""
    global _metrics_path
    _metrics_path = None
    if is_rank_zero():
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        _metrics_path = path / 'metrics.jsonl'


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    # Numeric tensors/arrays are converted without importing their libraries.
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    if hasattr(value, 'tolist'):
        return _json_value(value.tolist())
    raise TypeError(f'Unsupported metric value: {type(value).__name__}')


def log_metrics(values):
    """Write a complete JSON record, replacing non-finite numbers with null."""
    if not is_rank_zero() or _metrics_path is None:
        return
    record = {'time': time.time(), 'metrics': _json_value(values)}
    data = memoryview((json.dumps(record, allow_nan=False) + '\n').encode('utf-8'))
    # Unbuffered, so a failed write can be cut back to the last complete record.
    with _metrics_path.open('ab', buffering=0) as stream:
        start = stream.tell()
        try:
            while data:
                data = data[stream.write(data):]
        except OSError:
            try:
                stream.truncate(start)
            except OSError:
                pass
            raise


print = print_rank_zero


class dotdict(dict):
    """Dictionary with attribute access."""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
