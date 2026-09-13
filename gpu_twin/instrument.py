"""Instrumentation: NVTX-labeled phase timing + per-iteration bookkeeping.

RunCapture is the object a training/benchmark script drives directly:
  1. construct it with the static run config (model/workload/optimizer knobs)
  2. .start() before the measured loop
  3. wrap each step in .iteration(...) and each phase in .phase(...)
  4. .stop_and_write() once, at the end, to flush run_manifest.json + tables

This is Phase 1 of the capture layer (NVML + CUDA-event timing only). Kernel
-level breakdown (gpu_busy_pct, kernels table) via torch.profiler/Kineto is
documented as Phase 2 in METRICS.md and not populated here yet.
"""
import platform
import time
from contextlib import contextmanager

import torch

from . import schema
from .capture.nvml_sampler import NvmlSampler


class RunCapture:
    def __init__(self, out_dir, device, run_config, nvml_poll_hz=30):
        self.out_dir = out_dir
        self.device = device
        self.run_config = run_config
        self.run_id = schema.make_run_id()

        self._sampler = NvmlSampler(device_index=_device_index(device), poll_hz=nvml_poll_hz)
        self._iterations = []
        self._events = []
        self._current = None

    def start(self):
        self._sampler.start()

    def stop_and_write(self):
        self._sampler.stop()
        manifest = self._build_manifest()
        run_dir = schema.write_run(
            self.out_dir, self.run_id, manifest, self._iterations, self._sampler.samples, self._events
        )
        return self.run_id, run_dir

    @contextmanager
    def iteration(self, iter_num, is_warmup):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()  # so max_memory_allocated() below is this step's peak, not the run's
        self._current = {
            'iter_num': iter_num,
            'is_warmup': is_warmup,
            't_start_ns': time.monotonic_ns(),
            'phases': {},
        }
        try:
            yield self
        finally:
            rec = self._current
            rec['t_end_ns'] = time.monotonic_ns()
            self._iterations.append(self._finalize_iteration(rec))
            self._current = None

    @contextmanager
    def phase(self, name):
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(name)
        t0 = time.monotonic_ns()
        try:
            yield
        finally:
            if has_cuda:
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            t1 = time.monotonic_ns()
            if self._current is not None:
                self._current['phases'][name] = (t1 - t0) / 1e6  # ms

    def record_scalar(self, name, value):
        if self._current is not None:
            self._current[name] = value

    def event(self, event_type, iter_num=None, duration_ms=None, metadata=None):
        self._events.append({
            't_ns': time.monotonic_ns(),
            'iter_num': iter_num,
            'event_type': event_type,
            'duration_ms': duration_ms,
            'metadata': metadata,
        })

    def _finalize_iteration(self, rec):
        samples = self._sampler.samples_in_window(rec['t_start_ns'], rec['t_end_ns'])
        powers = [s['power_w'] for s in samples]
        avg_power_w = sum(powers) / len(powers) if powers else None
        max_power_w = max(powers) if powers else None
        duration_s = (rec['t_end_ns'] - rec['t_start_ns']) / 1e9
        energy_j = avg_power_w * duration_s if avg_power_w is not None else None
        peak_mem_allocated_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else None
        )

        return {
            'iter_num': rec['iter_num'],
            'is_warmup': rec['is_warmup'],
            't_start_ns': rec['t_start_ns'],
            't_end_ns': rec['t_end_ns'],
            'iter_total_ms': (rec['t_end_ns'] - rec['t_start_ns']) / 1e6,
            'data_load_ms': rec['phases'].get('data_load'),
            'forward_ms': rec['phases'].get('forward'),
            'backward_ms': rec['phases'].get('backward'),
            'optimizer_step_ms': rec['phases'].get('optimizer_step'),
            'zero_grad_ms': rec['phases'].get('zero_grad'),
            'loss': rec.get('loss'),
            'lr': rec.get('lr'),
            'peak_mem_allocated_mb': peak_mem_allocated_mb,
            'avg_power_w': avg_power_w,
            'max_power_w': max_power_w,
            'energy_j': energy_j,
        }

    def _build_manifest(self):
        hardware = {
            'gpu_name': torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else None,
            'driver_version': self._sampler.driver_version,
            'cuda_version': torch.version.cuda,
            'pytorch_version': torch.__version__,
            'cudnn_version': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            'os': platform.platform(),
            'power_limit_w': self._sampler.power_limit_w,
        }
        return {
            'run_id': self.run_id,
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'nvml_available': self._sampler.available,
            'hardware': hardware,
            **self.run_config,
        }


def _device_index(device):
    if isinstance(device, torch.device):
        device = str(device)
    if isinstance(device, str) and ':' in device:
        return int(device.split(':')[1])
    return 0
