# gpu_twin metrics

`gpu_twin` captures GPU power and step-latency data from `bench.py` runs to
train a performance/power "digital twin" — a model that predicts how the GPU
responds (time, power, energy) to changes in workload parameters (batch
size, sequence length, model size, dtype, compile on/off, ...).

Every metric below is implemented as a **Python library call that wraps a
specific native API** — never a re-implementation. This table exists so
that's always traceable: given a column in the output tables, you can find
exactly which native call produced it.

## Status

- **Implemented (POC)**: Tier 1 (NVML) + Tier 3 (CUDA Runtime/allocator), wired into `bench.py` only, single GPU.
- **Planned (Phase 2)**: Tier 2 (torch.profiler / Kineto → CUPTI Activity API) for kernel-level breakdown (`gpu_busy_pct`, `kernels` table), `train.py` instrumentation, `capture_sweep.py` orchestrator, multi-GPU.
- **Planned (Phase 3, opt-in)**: Tier 4 hardware counters via the CUPTI Profiling API (Perfworks) — gated behind elevated perf-counter permissions; not needed for the current power/latency scope.

This tool intentionally does **not** call the CUPTI C API directly. NVML and
the CUDA Runtime API are called through Python bindings; the kernel-timeline
tier (Phase 2) goes through `torch.profiler`, whose CUDA activities are
provided by Kineto linking `libcupti` and driving the CUPTI **Activity API**
— so "torch.profiler" in the provenance column always means CUPTI is doing
the work underneath, just without any custom C++ CUPTI code in this repo.

## The 12 core metrics (targets + drivers)

Two prediction targets, plus the minimum set of driver metrics needed to
explain their variance (see conversation history for the reasoning that
dropped PCIe throughput, memcpy breakdown, kernel counts, and Tier 4
occupancy/tensor-core metrics from this initial scope).

### Targets

| Metric | Column | Python call | Native API |
|---|---|---|---|
| Iteration wall-clock time (ms) | `iterations.iter_total_ms` | `time.monotonic_ns()` around the step, via `RunCapture.iteration()` | host timer, bounded by `torch.cuda.synchronize()` (CUDA Runtime `cudaDeviceSynchronize`) |
| GPU power draw (W), sampled | `nvml_samples.power_w` | `pynvml.nvmlDeviceGetPowerUsage` | NVML `nvmlDeviceGetPowerUsage` |
| Energy per iteration (J), derived | `iterations.energy_j` | computed: `avg_power_w * duration_s` | derived, not a direct native call |

### Drivers

| Metric | Column | Python call | Native API |
|---|---|---|---|
| SM utilization % | `nvml_samples.sm_util_pct` | `pynvml.nvmlDeviceGetUtilizationRates().gpu` | NVML `nvmlDeviceGetUtilizationRates` |
| SM clock (MHz) | `nvml_samples.sm_clock_mhz` | `pynvml.nvmlDeviceGetClockInfo(NVML_CLOCK_SM)` | NVML `nvmlDeviceGetClockInfo` |
| Memory clock (MHz) | `nvml_samples.mem_clock_mhz` | `pynvml.nvmlDeviceGetClockInfo(NVML_CLOCK_MEM)` | NVML `nvmlDeviceGetClockInfo` |
| GPU temperature (°C) | `nvml_samples.temperature_c` | `pynvml.nvmlDeviceGetTemperature` | NVML `nvmlDeviceGetTemperature` |
| Throttle reasons (bitmask) | `nvml_samples.throttle_reasons` | `pynvml.nvmlDeviceGetCurrentClocksThrottleReasons` | NVML `nvmlDeviceGetCurrentClocksThrottleReasons` |
| Power limit (W) | `run_manifest.hardware.power_limit_w` | `pynvml.nvmlDeviceGetEnforcedPowerLimit` | NVML `nvmlDeviceGetEnforcedPowerLimit` |
| GPU busy % per step | *(Phase 2, not yet populated)* | `torch.profiler` key averages | CUPTI Activity API (`CUPTI_ACTIVITY_KIND_KERNEL` / `CONCURRENT_KERNEL`), via Kineto |
| Peak memory allocated (MB) | `iterations.peak_mem_allocated_mb` | `torch.cuda.max_memory_allocated()` | CUDA caching allocator, backed by CUDA Runtime `cudaMalloc`/`cudaMemGetInfo` |
| Memory used / total (MB) | `nvml_samples.mem_used_mb` / `mem_total_mb` | `pynvml.nvmlDeviceGetMemoryInfo` | NVML `nvmlDeviceGetMemoryInfo` |

## Workload-side capture (the "cause" side)

Recorded so changes in these parameters can be correlated against the GPU
response above.

### `run_manifest.json` — static per-run config

| Field | Source in bench.py |
|---|---|
| `model_config.{n_layer,n_head,n_embd,block_size,dropout,vocab_size}` | `bench.py` `gptconf` |
| `workload_config.batch_size` | `bench.py:12` |
| `workload_config.dtype` | `bench.py:16` |
| `workload_config.compile` | `bench.py:17` |
| `workload_config.allow_tf32_matmul` / `allow_tf32_cudnn` | `bench.py:23-24` |
| `workload_config.real_data` | `bench.py:30` |
| `hardware.{gpu_name,driver_version,cuda_version,pytorch_version,cudnn_version,power_limit_w}` | environment, via `torch` + NVML |

### `iterations.parquet` — per-step, joins targets/drivers to workload state

| Column | Meaning |
|---|---|
| `iter_num` | step index |
| `is_warmup` | burn-in stage flag (`bench.py`'s stage 0 of `[10, 20]`) |
| `t_start_ns`, `t_end_ns` | step window, used to slice `nvml_samples` |
| `data_load_ms`, `forward_ms`, `backward_ms`, `optimizer_step_ms`, `zero_grad_ms` | phase durations, from `RunCapture.phase()` (NVTX-labeled) |
| `iter_total_ms`, `avg_power_w`, `max_power_w`, `energy_j` | targets (see above) |
| `loss`, `lr` | training-dynamics context |
| `peak_mem_allocated_mb` | driver metric |

### `nvml_samples.parquet` — own timestamped series (not interpolated to iterations)

One row per NVML poll tick (`~30 Hz` by default). Joined to `iterations` by
`t_ns BETWEEN t_start_ns AND t_end_ns` at write time — see
`RunCapture._finalize_iteration`.

### `events.parquet` — sparse regime markers

| `event_type` | Meaning | Status |
|---|---|---|
| `compile_triggered` | First forward call after `torch.compile()` wraps the model (compilation is lazy) — that step is a latency/power outlier | Implemented |
| `cuda_sync` | Explicit/implicit CPU–GPU sync points | Planned |
| `eval_pass_start` / `eval_pass_end` | `train.py`'s `estimate_loss()` | Planned (train.py not yet instrumented) |
| `checkpoint_save_start` / `checkpoint_save_end` | `train.py`'s checkpoint I/O | Planned (train.py not yet instrumented) |

## Output format

Tables are written as **parquet** (`pip install pyarrow`) when available,
falling back to newline-delimited JSON (`.jsonl`) with identical rows so the
capture pipeline works without that extra dependency. See `gpu_twin/schema.py`.

## Running it

```
$ python bench.py --capture=True
```

Writes `gpu_twin/captures/<run_id>/{run_manifest.json, iterations.parquet, nvml_samples.parquet, events.parquet}`.
Override `capture_dir` and `capture_nvml_hz` the same way (`configurator.py`
command-line overrides, same mechanism as every other `bench.py` setting).

Degrades gracefully with no NVIDIA GPU/driver present: `NvmlSampler.available`
is `False`, `nvml_samples` stays empty, and `avg_power_w`/`max_power_w`/`energy_j`
are written as `null` rather than raising.

## Known limitations of this POC

- `bench.py` only; `train.py` isn't instrumented yet.
- Single GPU only (no DDP-aware capture).
- No kernel-level breakdown yet (`gpu_busy_pct`, `kernels.parquet` are Phase 2).
- No sweep orchestrator yet — each run is a single manual invocation.
- Not runtime-tested against real hardware while building this: the
  development machine has no NVIDIA GPU. Validate on a CUDA box before
  trusting the numbers, particularly the NVML↔iteration time-window join.
