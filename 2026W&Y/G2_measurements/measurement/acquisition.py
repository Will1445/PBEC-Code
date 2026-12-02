"""Background HydraHarp and Toptica power-sweep worker."""

import os
from pathlib import Path
import sys
import struct
from threading import Event
import time

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from measurement.adaptive_scan import AdaptiveScan
from measurement.analysis import fit_histogram
from measurement.models import AcquisitionConfig
from measurement.storage import save_histogram

class MeasurementWorker(QThread):
    """Acquire a power sweep without blocking the GUI thread."""

    log_message = pyqtSignal(str)
    progress = pyqtSignal(float, float, float, float)
    measurement_saved = pyqtSignal(str)
    adaptive_plan_changed = pyqtSignal(object)
    filter_prompt = pyqtSignal(float, object)
    filter_reset_prompt = pyqtSignal(int, object)
    nd_filter_count_changed = pyqtSignal(int)
    run_finished = pyqtSignal(bool, str)

    def __init__(self, config: AcquisitionConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self._stop_requested = Event()
        self._pause_requested = Event()
        self._hydra_factory = None
        self._laser_factory = None

    def request_stop(self):
        self._stop_requested.set()
        self._pause_requested.clear()

    def set_paused(self, paused: bool):
        if paused:
            self._pause_requested.set()
        else:
            self._pause_requested.clear()

    def _wait_while_paused(self) -> bool:
        while self._pause_requested.is_set() and not self._stop_requested.is_set():
            self._stop_requested.wait(0.1)
        return not self._stop_requested.is_set()

    def _load_hardware(self):
        if os.name != "nt":
            raise RuntimeError("The HydraHarp HHLIB interface requires Windows and the connected lab hardware.")
        self.log_message.emit(
            f"Python runtime: {sys.version.split()[0]}, {struct.calcsize('P') * 8}-bit, "
            f"{sys.executable}"
        )
        self.log_message.emit(r"HydraHarp DLL path: C:\Program Files\PicoQuant\UniHarp\hhlib64.dll")
        repo_root = Path(__file__).resolve().parents[3]
        wy_root = repo_root / "2026W&Y"
        for import_path in (repo_root, wy_root):
            if str(import_path) not in sys.path:
                sys.path.insert(0, str(import_path))

        from utils.hydraharp import HydraHarp
        from pylablib.devices import Toptica

        adapter_path = sys.modules[HydraHarp.__module__].__file__
        self.log_message.emit(f"HydraHarp adapter: {adapter_path}")
        hydra = self._hydra_factory() if self._hydra_factory else HydraHarp()
        try:
            laser = (
                self._laser_factory()
                if self._laser_factory
                else Toptica.TopticaIBeam(self.config.laser_com_port)
            )
        except Exception:
            hydra.close()
            raise
        return hydra, laser

    def _wait_for_filter(self, count_rate: float) -> bool:
        decision = {"continue": False}
        acknowledged = Event()
        self.filter_prompt.emit(
            count_rate,
            (decision, acknowledged, self.config.saturation_limit_cps),
        )
        while not acknowledged.wait(0.1):
            if self._stop_requested.is_set():
                return False
        return decision["continue"] and not self._stop_requested.is_set()

    def _filter_limit_reached(self, count_rate: float) -> bool:
        self.log_message.emit(
            f"Count rate {count_rate:,.0f} counts/s reached the configured limit."
        )
        return self._wait_for_filter(count_rate)

    def _wait_for_filter_reset(self, initial_count: int) -> bool:
        decision = {"continue": False}
        acknowledged = Event()
        self.filter_reset_prompt.emit(initial_count, (decision, acknowledged))
        while not acknowledged.wait(0.1):
            if self._stop_requested.is_set():
                return False
        return decision["continue"] and not self._stop_requested.is_set()

    def _acquire_block(self, hydra, seconds: float):
        hydra.start(seconds)
        deadline = time.monotonic() + seconds + 10.0
        while not hydra.complete() and not self._stop_requested.is_set():
            if time.monotonic() > deadline:
                if hydra.running:
                    hydra.stop_read()
                raise TimeoutError("HydraHarp acquisition timed out")
            time.sleep(0.05)
        result = hydra.stop_read()
        elapsed = float(result.get("elapsed_ms", 0.0)) / 1000.0
        if elapsed <= 0 and not self._stop_requested.is_set():
            elapsed = seconds
        return result, elapsed

    def _read_count_rate(self, hydra):
        samples = []
        for sample_index in range(3):
            rate = float(hydra.rates()["input_cps"][self.config.channel])
            if rate >= self.config.saturation_limit_cps:
                return rate
            samples.append(rate)
            if sample_index < 2:
                time.sleep(0.1)
        return float(np.mean(samples))

    def _corrected_count_rate(self, raw_rate, nd_filter_count):
        filters_added = max(0, nd_filter_count - self.config.initial_nd_filter_count)
        return float(raw_rate) * self.config.nd_filter_attenuation_factor**filters_added

    def _ensure_rate_safe(self, hydra, laser, power_mw, count_rate, nd_filter_count):
        while count_rate >= self.config.saturation_limit_cps:
            self.log_message.emit(
                f"Raw input rate {count_rate:,.0f} counts/s reached the configured limit."
            )
            if not self._filter_limit_reached(count_rate):
                self._stop_requested.set()
                return None, nd_filter_count
            nd_filter_count += 1
            self.nd_filter_count_changed.emit(nd_filter_count)
            self.log_message.emit(
                f"ND filter count updated to {nd_filter_count}; using configured "
                f"{self.config.nd_filter_attenuation_factor:g}× correction per added filter."
            )
            time.sleep(0.25)
            count_rate = self._read_count_rate(hydra)
            if self._stop_requested.is_set():
                break
        return count_rate, nd_filter_count

    def _measure_rate_for(self, hydra, laser, power_mw, nd_filter_count, seconds=5.0):
        laser.set_channel_power(1, float(power_mw) / 1000.0)
        time.sleep(0.25)
        deadline = time.monotonic() + seconds
        samples = []
        while time.monotonic() < deadline and not self._stop_requested.is_set():
            raw_rate = float(hydra.rates()["input_cps"][self.config.channel])
            if raw_rate >= self.config.saturation_limit_cps:
                raw_rate, nd_filter_count = self._ensure_rate_safe(
                    hydra, laser, power_mw, raw_rate, nd_filter_count
                )
                if raw_rate is None or self._stop_requested.is_set():
                    return None, nd_filter_count
                samples.clear()
                deadline = time.monotonic() + seconds
            else:
                samples.append(self._corrected_count_rate(raw_rate, nd_filter_count))
                time.sleep(0.1)
        if not samples:
            return None, nd_filter_count
        return float(np.mean(samples)), nd_filter_count

    def _acquire_power_point(
        self, hydra, laser, power_mw, nd_filter_count, point_type,
        *, target_count_rate=None, power_bounds=None, rate_bounds=None,
    ):
        actual_power_mw = float(power_mw)
        self.log_message.emit(f"Setting {point_type} point to {actual_power_mw:.4f} mW")

        if target_count_rate is not None and power_bounds and rate_bounds:
            low_power, high_power = map(float, power_bounds)
            low_rate, high_rate = map(float, rate_bounds)
            increasing = high_rate >= low_rate
            best_power = actual_power_mw
            best_rate = None
            reached_target = False

            for attempt in range(1, 13):
                candidate_rate, nd_filter_count = self._measure_rate_for(
                    hydra, laser, actual_power_mw, nd_filter_count, seconds=5.0
                )
                if candidate_rate is None or self._stop_requested.is_set():
                    return None, nd_filter_count, None, actual_power_mw
                best_power, best_rate = actual_power_mw, candidate_rate
                deviation = abs(candidate_rate - target_count_rate) / max(target_count_rate, 1.0) * 100.0
                self.log_message.emit(
                    f"Adaptive rate search {attempt}/12: {actual_power_mw:.4f} mW "
                    f"gave {candidate_rate:,.0f} reference cps; target "
                    f"{target_count_rate:,.0f} cps (off by {deviation:.2f}%)."
                )
                if deviation <= self.config.count_rate_tolerance_percent:
                    reached_target = True
                    break

                below_target = candidate_rate < target_count_rate
                if below_target == increasing:
                    low_power, low_rate = actual_power_mw, candidate_rate
                else:
                    high_power, high_rate = actual_power_mw, candidate_rate

                if high_power - low_power <= 1e-5:
                    break
                denominator = high_rate - low_rate
                if denominator != 0:
                    fraction = (target_count_rate - low_rate) / denominator
                    next_power = low_power + fraction * (high_power - low_power)
                else:
                    next_power = (low_power + high_power) / 2.0
                margin = 0.1 * (high_power - low_power)
                if not low_power + margin <= next_power <= high_power - margin:
                    next_power = (low_power + high_power) / 2.0
                actual_power_mw = next_power

            if best_rate is not None and not reached_target:
                self.log_message.emit(
                    f"Rate search stopped at {best_power:.4f} mW and {best_rate:,.0f} cps; "
                    "the configured tolerance was not reached. Acquiring at the closest measured setting."
                )
            actual_power_mw = best_power

        laser.set_channel_power(1, actual_power_mw / 1000.0)
        time.sleep(0.25)
        raw_initial_count_rate = self._read_count_rate(hydra)
        raw_initial_count_rate, nd_filter_count = self._ensure_rate_safe(
            hydra, laser, actual_power_mw, raw_initial_count_rate, nd_filter_count
        )
        if raw_initial_count_rate is None or self._stop_requested.is_set():
            return None, nd_filter_count, None, actual_power_mw
        initial_count_rate = self._corrected_count_rate(raw_initial_count_rate, nd_filter_count)

        histogram = np.zeros(hydra.n, dtype=np.uint64)
        elapsed_total = 0.0
        saturated = False
        while elapsed_total < self.config.collection_time_s:
            if not self._wait_while_paused():
                break
            block_seconds = min(1.0, self.config.collection_time_s - elapsed_total)
            result, elapsed = self._acquire_block(hydra, block_seconds)
            elapsed_total += elapsed
            histogram += np.asarray(
                result["histograms"][self.config.channel], dtype=np.uint64
            )

            count_rate = self._read_count_rate(hydra)
            self.progress.emit(
                actual_power_mw, elapsed_total,
                self.config.collection_time_s, count_rate,
            )
            status = result.get("status", {})
            warning_text = status.get("warning_text", "")
            if warning_text and not any(
                warning_code in warning_text
                for warning_code in (
                    "WARNING_INPT_RATE_RATIO",
                    "WARNING_INPUT_RATE_RATIO",
                )
            ):
                self.log_message.emit(f"HydraHarp warning: {warning_text}")

            if self._stop_requested.is_set():
                break
            if count_rate >= self.config.saturation_limit_cps:
                saturated = True
                if not self._filter_limit_reached(count_rate):
                    self._stop_requested.set()
                    break
                nd_filter_count += 1
                self.nd_filter_count_changed.emit(nd_filter_count)
                self.log_message.emit(
                    f"ND filter count updated to {nd_filter_count}; restarting this power point."
                )
                time.sleep(0.25)
                count_rate = self._read_count_rate(hydra)
                count_rate, nd_filter_count = self._ensure_rate_safe(
                    hydra, laser, actual_power_mw, count_rate, nd_filter_count
                )
                if count_rate is None or self._stop_requested.is_set():
                    break
                raw_initial_count_rate = count_rate
                initial_count_rate = self._corrected_count_rate(raw_initial_count_rate, nd_filter_count)
                histogram.fill(0)
                elapsed_total = 0.0
                saturated = False

        if elapsed_total <= 0 or saturated:
            return None, nd_filter_count, None, actual_power_mw

        resolution_ns = float(hydra.settings["resolution_ps"]) / 1000.0
        delays_ns = np.arange(hydra.n, dtype=float) * resolution_ns
        power_w = actual_power_mw / 1000.0
        saved_path = save_histogram(
            self.config.output_directory,
            delays_ns,
            histogram,
            collection_time_s=elapsed_total,
            nd_filter_count=nd_filter_count,
            initial_count_rate_cps=initial_count_rate,
            raw_count_rate_cps=raw_initial_count_rate,
            attenuation_factor=self.config.nd_filter_attenuation_factor ** max(
                0, nd_filter_count - self.config.initial_nd_filter_count
            ),
            nd_filter_attenuation_factor=self.config.nd_filter_attenuation_factor,
            reference_nd_filter_count=self.config.initial_nd_filter_count,
            power_w=power_w,
            wavelength_nm=self.config.wavelength_nm,
            point_type=point_type,
        )
        self.log_message.emit(f"Saved histogram: {saved_path}")
        return saved_path, nd_filter_count, initial_count_rate, actual_power_mw

    def run(self):
        hydra = None
        laser = None
        success = False
        summary = "Measurement stopped."
        try:
            self.log_message.emit("Connecting to HydraHarp and Toptica laser…")
            hydra, laser = self._load_hardware()
            if not 0 <= self.config.channel < hydra.channels:
                raise ValueError(
                    f"HydraHarp channel {self.config.channel} is unavailable; "
                    f"this unit has {hydra.channels} input channels."
                )

            powers_mw = np.arange(
                self.config.start_power_mw,
                self.config.end_power_mw + self.config.step_power_mw * 1e-9,
                self.config.step_power_mw,
            )
            if powers_mw.size == 0:
                raise ValueError("The configured power sweep contains no points")

            scan = AdaptiveScan(
                powers_mw,
                target_spacing_cps=self.config.target_count_rate_spacing_cps,
                change_threshold_percent=self.config.jump_threshold_percent,
                max_refinements=self.config.max_refinements,
            )
            nd_filter_count = self.config.initial_nd_filter_count
            last_requested_power_mw = None
            self.nd_filter_count_changed.emit(nd_filter_count)
            self.adaptive_plan_changed.emit([])
            self.log_message.emit(
                f"Starting {len(powers_mw)} power points; "
                f"collection time {self.config.collection_time_s:g} s each."
            )
            completed_points = 0

            def process_saved_point(power_mw, actual_power_mw, initial_count_rate, saved_path):
                nonlocal completed_points
                completed_points += 1
                try:
                    fit = fit_histogram(saved_path)
                except (OSError, ValueError, RuntimeError) as exc:
                    fit = None
                    self.log_message.emit(
                        f"Could not fit {Path(saved_path).name}; no refinement from this point: {exc}"
                    )
                if fit is None:
                    new_points = scan.mark_measured(
                        power_mw, actual_power_mw=actual_power_mw,
                        count_rate_cps=initial_count_rate
                    )
                else:
                    new_points = scan.mark_measured(
                        power_mw,
                        actual_power_mw=actual_power_mw,
                        count_rate_cps=initial_count_rate,
                        peak_height=fit.peak_height,
                        width_ns=fit.width_ns,
                    )
                if new_points:
                    self.log_message.emit(
                        "Adaptive powers queued: "
                        + ", ".join(f"{power:.4f} mW" for power in new_points)
                    )
                self.adaptive_plan_changed.emit(scan.pending_count_rates_cps)
                self.measurement_saved.emit(str(saved_path))

            for power_mw in powers_mw:
                if not self._wait_while_paused():
                    break
                saved_path, nd_filter_count, initial_count_rate, actual_power_mw = self._acquire_power_point(
                    hydra, laser, power_mw, nd_filter_count, "initial",
                )
                last_requested_power_mw = actual_power_mw
                if saved_path is not None:
                    process_saved_point(power_mw, actual_power_mw, initial_count_rate, saved_path)
                if self._stop_requested.is_set():
                    break

            while not self._stop_requested.is_set() and scan.pending_powers_mw:
                if not self._wait_while_paused():
                    break
                power_mw = scan.pending_powers_mw[0]
                if (
                    last_requested_power_mw is not None
                    and power_mw < last_requested_power_mw
                    and nd_filter_count > self.config.initial_nd_filter_count
                ):
                    self.log_message.emit(
                        f"Adaptive point {power_mw:.4f} mW is below the previous "
                        "power; requesting the initial ND filter count."
                    )
                    if not self._wait_for_filter_reset(self.config.initial_nd_filter_count):
                        self._stop_requested.set()
                        break
                    nd_filter_count = self.config.initial_nd_filter_count
                    self.nd_filter_count_changed.emit(nd_filter_count)
                    self.log_message.emit(
                        f"ND filter count reset to {nd_filter_count}."
                    )
                target_count_rate = scan.pending_count_rates[power_mw]
                power_bounds = scan.pending_bounds[power_mw]
                rate_bounds = scan.pending_rate_bounds[power_mw]
                saved_path, nd_filter_count, initial_count_rate, actual_power_mw = self._acquire_power_point(
                    hydra, laser, power_mw, nd_filter_count, "adaptive",
                    target_count_rate=target_count_rate,
                    power_bounds=power_bounds,
                    rate_bounds=rate_bounds,
                )
                last_requested_power_mw = actual_power_mw
                if saved_path is not None:
                    process_saved_point(power_mw, actual_power_mw, initial_count_rate, saved_path)
                elif self._stop_requested.is_set():
                    break
                else:
                    scan.mark_measured(power_mw, count_rate_cps=0.0)
                    self.adaptive_plan_changed.emit(scan.pending_count_rates_cps)

            success = not self._stop_requested.is_set()
            summary = (
                f"Sweep complete: {completed_points} measurement(s) saved."
                if success
                else f"Stopped: {completed_points} measurement(s) saved."
            )
            self.log_message.emit(summary)
        except Exception as exc:
            summary = str(exc)
            self.log_message.emit(f"Measurement error: {exc}")
        finally:
            self.adaptive_plan_changed.emit([])
            if laser is not None:
                close_laser = getattr(laser, "close", None)
                if callable(close_laser):
                    try:
                        close_laser()
                    except Exception as exc:
                        self.log_message.emit(f"Laser close warning: {exc}")
            if hydra is not None:
                try:
                    hydra.close()
                except Exception as exc:
                    self.log_message.emit(f"HydraHarp close warning: {exc}")
            self.run_finished.emit(success, summary)
