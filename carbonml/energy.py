"""Energy and resource measurement.

`EnergyMeter` gives a live, cumulative energy reading (joules) that the trainer
can query cheaply between batches, so training can be stopped the moment a
budget is used up.

Backends, in order of preference:

* **GPU (NVIDIA NVML)** - uses the hardware energy counter
  (``nvmlDeviceGetTotalEnergyConsumption``, Volta and newer) when present,
  otherwise integrates sampled board power over time.
* **CPU (Intel/AMD RAPL)** - reads ``/sys/class/powercap/*/energy_uj`` package
  counters (Linux, needs read permission).
* **CPU estimate** - when RAPL is not readable (macOS, Windows, containers,
  Colab CPU), energy is estimated as ``TDP_per_core * cores_busy * time``
  from the process CPU utilisation. Results are tagged ``estimated`` so they
  are never confused with measured numbers.

A background thread samples at ``interval_s`` to integrate power and record
GPU utilisation / memory, so the training loop never blocks on NVML calls.
"""

from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import asdict, dataclass, field

import psutil

try:  # optional dependency
    import pynvml  # type: ignore

    _HAS_NVML = True
except Exception:  # pragma: no cover - depends on host
    _HAS_NVML = False


# Default grid carbon intensity (gCO2e per kWh). ~World average 2023 (Ember).
# Override per region, e.g. India ~ 700, France ~ 60, US ~ 370.
DEFAULT_CARBON_INTENSITY_G_PER_KWH = 475.0


@dataclass
class EnergySnapshot:
    total_j: float
    gpu_j: float
    cpu_j: float
    elapsed_s: float


@dataclass
class EnergyReport:
    total_j: float
    gpu_j: float
    cpu_j: float
    elapsed_s: float
    avg_power_w: float
    gpu_util_mean: float | None
    gpu_mem_peak_mb: float | None
    cpu_util_mean: float
    rss_peak_mb: float
    sources: dict = field(default_factory=dict)
    gpu_j_counter: float | None = None  # NVML energy counter total (diagnostic)
    gpu_j_power: float | None = None  # integrated NVML power sensor total (diagnostic)
    kwh: float = 0.0
    co2_g: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class _RaplReader:
    """Reads Linux powercap RAPL package energy counters (microjoules)."""

    def __init__(self) -> None:
        self.paths: list[tuple[str, int]] = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            # top-level packages only (intel-rapl:0, intel-rapl:1), skip sub-domains
            if d.count(":") != 1:
                continue
            e, m = os.path.join(d, "energy_uj"), os.path.join(d, "max_energy_range_uj")
            try:
                with open(e) as f:
                    int(f.read())
                with open(m) as f:
                    max_range = int(f.read())
                self.paths.append((e, max_range))
            except (OSError, ValueError):
                continue
        self._last = self._read_raw() if self.paths else []

    @property
    def available(self) -> bool:
        return bool(self.paths)

    def _read_raw(self) -> list[int]:
        out = []
        for p, _ in self.paths:
            with open(p) as f:
                out.append(int(f.read()))
        return out

    def delta_j(self) -> float:
        """Energy since last call, handling counter wrap-around."""
        now = self._read_raw()
        total_uj = 0
        for (_, max_range), a, b in zip(self.paths, self._last, now):
            total_uj += b - a if b >= a else (max_range - a) + b
        self._last = now
        return total_uj / 1e6


class EnergyMeter:
    """Live cumulative energy meter with GPU (NVML) and CPU (RAPL/estimate) parts.

    Usage::

        meter = EnergyMeter(device="cuda")
        meter.start()
        ...
        meter.joules()        # cumulative J so far, cheap to call
        report = meter.stop() # EnergyReport with utilisation and memory
    """

    def __init__(
        self,
        device: str = "cpu",
        gpu_index: int = 0,
        interval_s: float = 0.1,
        cpu_tdp_w: float | None = None,
        include_cpu: bool = True,
        carbon_intensity_g_per_kwh: float = DEFAULT_CARBON_INTENSITY_G_PER_KWH,
        gpu_method: str = "counter",
    ) -> None:
        if gpu_method not in ("counter", "power"):
            raise ValueError("gpu_method must be 'counter' (NVML energy counter) or 'power' (integrate power sensor)")
        self.gpu_method = gpu_method
        self.device = device
        self.interval_s = interval_s
        self.include_cpu = include_cpu
        self.carbon_intensity = carbon_intensity_g_per_kwh
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process(os.getpid())
        self._ncores = psutil.cpu_count(logical=True) or 1
        # Rough default: ~8 W per physical core at full load, capped at 125 W
        # (16-thread laptop -> 64 W). Set cpu_tdp_w to your CPU's real package power.
        self.cpu_tdp_w = cpu_tdp_w or min(8.0 * max(1, self._ncores // 2), 125.0)

        # GPU backend
        self._gpu = None
        self._gpu_energy_counter = False
        if device.startswith("cuda") and _HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._gpu = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
                try:
                    pynvml.nvmlDeviceGetTotalEnergyConsumption(self._gpu)
                    self._gpu_energy_counter = True
                except pynvml.NVMLError:
                    self._gpu_energy_counter = False
            except Exception:
                self._gpu = None

        # CPU backend
        self._rapl = _RaplReader() if include_cpu else None
        self.sources = {
            "gpu": (
                "nvml_energy_counter"
                if self._gpu_energy_counter and gpu_method == "counter"
                else ("nvml_power_integration" if self._gpu is not None else "none")
            ),
            "cpu": (
                "none"
                if not include_cpu
                else ("rapl" if self._rapl and self._rapl.available else "estimated_tdp")
            ),
        }
        if device.startswith("cuda") and self._gpu is None:
            self.sources["gpu"] = "unavailable_install_pynvml"
        if device == "mps":
            # Apple GPU energy is not exposed per-process; it is folded into the
            # CPU/SoC estimate.
            self.sources["gpu"] = "mps_included_in_cpu_estimate"
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self._gpu_j = 0.0
        self._cpu_j = 0.0
        self._t0 = None
        self._t_last = None
        self._gpu_counter0 = None
        self._gpu_j_counter = 0.0
        self._gpu_j_power = 0.0
        self._gpu_util: list[float] = []
        self._gpu_mem_peak = 0.0
        self._cpu_util: list[float] = []
        self._rss_peak = 0.0
        self._last_power_w = 0.0
        self._t_sample = None

    @property
    def is_estimated(self) -> bool:
        return self.sources["cpu"] == "estimated_tdp" or self.sources["gpu"].startswith(
            ("unavailable", "mps")
        )

    # -------------------------------------------------------------- sampling
    def _sample(self) -> None:
        now = time.perf_counter()
        dt = now - self._t_last
        self._t_last = now
        gpu_j = cpu_j = 0.0
        if self._gpu is not None:
            try:
                # Always integrate the power sensor; also read the energy counter when present.
                # Both totals are reported so a misbehaving source is visible. `gpu_method`
                # decides which one counts against the budget.
                p_j = pynvml.nvmlDeviceGetPowerUsage(self._gpu) / 1000.0 * dt
                self._gpu_j_power += p_j
                c_j = None
                if self._gpu_energy_counter:
                    mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self._gpu)
                    if self._gpu_counter0 is None:
                        self._gpu_counter0 = mj
                    c_total = (mj - self._gpu_counter0) / 1000.0
                    c_j = c_total - self._gpu_j_counter
                    self._gpu_j_counter = c_total
                gpu_j = c_j if (c_j is not None and self.gpu_method == "counter") else p_j
                util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu)
                self._gpu_util.append(float(util.gpu))
                self._gpu_mem_peak = max(self._gpu_mem_peak, mem.used / 2**20)
            except Exception:
                pass
        cpu_pct = self._proc.cpu_percent(None)  # % of one core, may exceed 100
        self._cpu_util.append(cpu_pct / self._ncores)
        if self.include_cpu:
            if self._rapl is not None and self._rapl.available:
                cpu_j = self._rapl.delta_j()
            else:
                busy_frac = min(cpu_pct / 100.0 / self._ncores, 1.0)
                idle_w = 0.1 * self.cpu_tdp_w
                cpu_j = (idle_w + busy_frac * (self.cpu_tdp_w - idle_w)) * dt
        try:
            self._rss_peak = max(self._rss_peak, self._proc.memory_info().rss / 2**20)
        except Exception:
            pass
        with self._lock:
            self._gpu_j += gpu_j
            self._cpu_j += cpu_j
            self._last_power_w = (gpu_j + cpu_j) / dt if dt > 0 else self._last_power_w
            self._t_sample = now

    def _loop(self) -> None:
        while not self._stop_evt.wait(self.interval_s):
            self._sample()

    # ------------------------------------------------------------------- API
    def start(self) -> EnergyMeter:
        self._reset_state()
        self._proc.cpu_percent(None)  # prime
        if self._rapl is not None and self._rapl.available:
            self._rapl.delta_j()
        self._t0 = self._t_last = time.perf_counter()
        self._sample()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def snapshot(self) -> EnergySnapshot:
        with self._lock:
            g, c = self._gpu_j, self._cpu_j
        return EnergySnapshot(g + c, g, c, time.perf_counter() - self._t0)

    def joules(self, extrapolate: bool = True) -> float:
        """Cumulative energy since start(), in joules.

        The sampler only updates every ``interval_s``. With ``extrapolate`` the
        energy since the last sample is added at the last measured power, so a
        budget check never lags the hardware by a full sampling interval.
        """
        with self._lock:
            j = self._gpu_j + self._cpu_j
            if extrapolate and self._t_sample is not None:
                j += self._last_power_w * (time.perf_counter() - self._t_sample)
            return j

    def stop(self) -> EnergyReport:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()  # final partial interval
        snap = self.snapshot()
        kwh = snap.total_j / 3.6e6
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        return EnergyReport(
            total_j=snap.total_j,
            gpu_j=snap.gpu_j,
            cpu_j=snap.cpu_j,
            elapsed_s=snap.elapsed_s,
            avg_power_w=snap.total_j / max(snap.elapsed_s, 1e-9),
            gpu_util_mean=mean(self._gpu_util),
            gpu_mem_peak_mb=self._gpu_mem_peak if self._gpu is not None else None,
            cpu_util_mean=mean(self._cpu_util) or 0.0,
            rss_peak_mb=self._rss_peak,
            sources=dict(self.sources, estimated=self.is_estimated),
            gpu_j_counter=self._gpu_j_counter if self._gpu_energy_counter else None,
            gpu_j_power=self._gpu_j_power if self._gpu is not None else None,
            kwh=kwh,
            co2_g=kwh * self.carbon_intensity,
        )

    def __enter__(self) -> EnergyMeter:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.report = self.stop()


def measure_idle_power(device: str = "cpu", seconds: float = 10.0, settle_s: float = 0.0, **meter_kw) -> dict:
    """Mean power drawn while nothing runs, measured with the same meter settings as a run.

    Load the model onto the device (and synchronise) *before* calling this, so the
    reading reflects an idle-but-ready process (CUDA context and weights resident).
    ``settle_s`` waits first, e.g. to let the GPU drop out of a high power state after
    a previous run. The measurement never counts against a training budget.
    """
    if settle_s > 0:
        time.sleep(settle_s)
    meter = EnergyMeter(device=device, **meter_kw).start()
    time.sleep(seconds)
    rep = meter.stop()
    dt = max(rep.elapsed_s, 1e-9)
    return {
        "idle_w": rep.total_j / dt,
        "idle_gpu_w": rep.gpu_j / dt,
        "idle_cpu_w": rep.cpu_j / dt,
        "idle_s": rep.elapsed_s,
        "sources": rep.sources,
    }


def try_set_gpu_power_limit(watts: float | None, gpu_index: int = 0) -> str:
    """Optionally cap GPU board power (a 'hardware configuration' knob).

    Needs root / admin on most systems. Returns a status string instead of
    raising, so experiments keep running on machines where it is not allowed.
    """
    if watts is None:
        return "not_requested"
    if not _HAS_NVML:
        return "skipped_no_pynvml"
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        lo, hi = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(h)
        mw = int(max(lo, min(hi, watts * 1000)))
        pynvml.nvmlDeviceSetPowerManagementLimit(h, mw)
        return f"set_{mw / 1000:.0f}W"
    except Exception as e:  # pragma: no cover - needs privileges
        return f"failed:{type(e).__name__}"
