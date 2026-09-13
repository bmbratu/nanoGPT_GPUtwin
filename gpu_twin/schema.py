"""Storage: run_manifest.json + tidy tables, one directory per run_id.

Tables are written as parquet when pyarrow is available; otherwise this
falls back to newline-delimited JSON (.jsonl) with the same rows, so the
capture pipeline works without an extra dependency installed. See
gpu_twin/METRICS.md for the column definitions.
"""
import json
import os
import time
import uuid
import warnings

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _PYARROW_AVAILABLE = True
except ImportError:
    _PYARROW_AVAILABLE = False

_warned_no_pyarrow = False


def make_run_id():
    return time.strftime('%Y-%m-%dT%H-%M-%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8]


def write_run(out_dir, run_id, manifest, iterations, nvml_samples, events):
    """Writes run_manifest.json plus iterations/nvml_samples/events tables
    for one run. Returns the run's output directory."""
    run_dir = os.path.join(out_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, 'run_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    _write_table(run_dir, 'iterations', iterations)
    _write_table(run_dir, 'nvml_samples', nvml_samples)
    _write_table(run_dir, 'events', events)

    return run_dir


def _write_table(run_dir, name, rows):
    global _warned_no_pyarrow
    if not rows:
        return
    if _PYARROW_AVAILABLE:
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, os.path.join(run_dir, f'{name}.parquet'))
    else:
        if not _warned_no_pyarrow:
            warnings.warn(
                "pyarrow not installed — writing gpu_twin capture tables as "
                ".jsonl instead of .parquet. `pip install pyarrow` for the "
                "intended columnar output.",
                stacklevel=2,
            )
            _warned_no_pyarrow = True
        with open(os.path.join(run_dir, f'{name}.jsonl'), 'w') as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + '\n')
