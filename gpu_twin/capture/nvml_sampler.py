"""Background NVML poller.

Wraps pynvml (NVIDIA's official NVML Python bindings) to sample device-level
telemetry on a fixed-interval background thread, independent of the training
loop's pace. Degrades to a no-op (available=False) when pynvml isn't
installed or there's no NVIDIA driver, so callers don't need a GPU present to
exercise the rest of the capture pipeline.
"""
import threading
import time

try:
    import pynvml
    _PYNVML_IMPORTABLE = True
except ImportError:
    _PYNVML_IMPORTABLE = False


class NvmlSampler:
    """Polls NVML at ~poll_hz and keeps samples as their own timestamped
    series (not interpolated to iteration boundaries — see METRICS.md)."""

    def __init__(self, device_index=0, poll_hz=30):
        self.device_index = device_index
        self.poll_interval_s = 1.0 / poll_hz
        self.samples = []
        self.available = False
        self.power_limit_w = None
        self.driver_version = None

        self._handle = None
        self._lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()

        if not _PYNVML_IMPORTABLE:
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.power_limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(self._handle) / 1000.0
            driver_version = pynvml.nvmlSystemGetDriverVersion()
            self.driver_version = (
                driver_version.decode() if isinstance(driver_version, bytes) else driver_version
            )
            self.available = True
        except pynvml.NVMLError:
            self.available = False

    def start(self):
        if not self.available:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        if not self.available or self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass

    def samples_in_window(self, t_start_ns, t_end_ns):
        with self._lock:
            snapshot = list(self.samples)
        return [s for s in snapshot if t_start_ns <= s['t_ns'] <= t_end_ns]

    def _poll_loop(self):
        while not self._stop_event.is_set():
            t_ns = time.monotonic_ns()
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                sm_clock = pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM)
                mem_clock = pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_MEM)
                temperature_c = pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU)
                throttle_reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle)
                sample = {
                    't_ns': t_ns,
                    'power_w': power_w,
                    'sm_util_pct': util.gpu,
                    'mem_util_pct': util.memory,
                    'sm_clock_mhz': sm_clock,
                    'mem_clock_mhz': mem_clock,
                    'temperature_c': temperature_c,
                    'throttle_reasons': throttle_reasons,
                    'mem_used_mb': mem.used / (1024 ** 2),
                    'mem_total_mb': mem.total / (1024 ** 2),
                }
                with self._lock:
                    self.samples.append(sample)
            except pynvml.NVMLError:
                pass
            time.sleep(self.poll_interval_s)
