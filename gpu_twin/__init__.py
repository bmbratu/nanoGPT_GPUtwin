"""gpu_twin: GPU power/latency capture for building a performance digital twin.

See gpu_twin/METRICS.md for the full metric list and provenance (which native
API each metric actually wraps: NVML, CUPTI via torch.profiler/Kineto, or the
CUDA Runtime API via torch).
"""
