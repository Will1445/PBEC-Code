"""Background HydraHarp and Toptica power-sweep worker."""

import os
from pathlib import Path
import sys
import struct
import csv
from threading import Event
import time
from datetime import datetime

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

    def _add_filter_and_calibrate(
        self, hydra, laser, power_mw, over_limit_rate, nd_filter_count,
        attenuation_by_count, safe_references,
    ):
        """Add one filter and empirically calibrate its attenuation at safe flux."""
        reference = safe_references.get(nd_filter_count)
        reference_power = None
        before_rate = None
        if reference is not None:
            reference_power = reference[0]
            laser.set_channel_power(1, reference_power / 1000.0)
            time.sleep(0.25)
            candidate_rate = self._read_count_rate(hydra)
            if 0 < candidate_rate < self.config.saturation_limit_cps:
                before_rate = candidate_rate

        if before_rate is None:
            # If the sweep's first requested point is already too bright, find
            # a lower safe reference power before comparing filter stacks.
            candidate_power = min(
                float(power_mw) - self.config.step_power_mw,
                float(self.config.start_power_mw) - self.config.step_power_mw,
            )
            for _ in range(100):
                if candidate_power < 0:
                    break
                laser.set_channel_power(1, candidate_power / 1000.0)
                time.sleep(0.25)
                candidate_rate = self._read_count_rate(hydra)
                if 0 < candidate_rate < self.config.saturation_limit_cps:
                    reference_power, before_rate = candidate_power, candidate_rate
                    break
                candidate_power -= self.config.step_power_mw

        if before_rate is None or reference_power is None:
            raise RuntimeError(
                "Could not find a non-zero, below-limit reference count rate to calibrate the ND filter."
            )

        laser.set_channel_power(1, reference_power / 1000.0)
        time.sleep(0.25)
        before_rate = self._read_count_rate(hydra)
        if not 0 < before_rate < self.config.saturation_limit_cps:
            raise RuntimeError("Reference count rate became unsafe before ND attenuation calibration.")

        self.log_message.emit(
            f"Calibrating added ND filter at safe reference power {reference_power:.4f} mW."
        )
        if not self._filter_limit_reached(over_limit_rate):
            self._stop_requested.set()
            return None

        new_count = nd_filter_count + 1
        self.nd_filter_count_changed.emit(new_count)
        time.sleep(0.5)
        after_rate = self._read_count_rate(hydra)
        if after_rate <= 0 or after_rate >= before_rate:
            raise RuntimeError(
                "The added ND filter did not produce a valid lower reference count rate; "
                "check the filter placement and count-rate limit."
            )

        per_filter_factor = before_rate / after_rate
        attenuation_by_count[new_count] = attenuation_by_count[nd_filter_count] * per_filter_factor
        safe_references[new_count] = (reference_power, after_rate)
        self.log_message.emit(
            f"Measured ND attenuation factor {per_filter_factor:.4g}; "
            f"cumulative correction is {attenuation_by_count[new_count]:.4g}."
        )
        return new_count

    def _ensure_rate_safe(
        self, hydra, laser, power_mw, count_rate, nd_filter_count,
        attenuation_by_count, safe_references,
    ):
        while count_rate >= self.config.saturation_limit_cps:
            self.log_message.emit(
                f"Raw input rate {count_rate:,.0f} counts/s reached the configured limit."
            )
            updated_count = self._add_filter_and_calibrate(
                hydra, laser, power_mw, count_rate, nd_filter_count,
                attenuation_by_count, safe_references,
            )
            if updated_count is None:
                return None, count_rate, nd_filter_count
            nd_filter_count = updated_count
            laser.set_channel_power(1, float(power_mw) / 1000.0)
            time.sleep(0.25)
            count_rate = self._read_count_rate(hydra)
            if self._stop_requested.is_set():
                break
        return count_rate, count_rate, nd_filter_count

    def _run_power_rate_sweep(self, hydra, laser, powers_mw, nd_filter_count):
        attenuation_by_count = {nd_filter_count: 1.0}
        safe_references = {}
        calibration = []
        self.log_message.emit(
            f"Starting rate-only calibration sweep across {len(powers_mw)} power settings."
        )
        for index, power_mw in enumerate(powers_mw, start=1):
            if not self._wait_while_paused():
                break
            laser.set_channel_power(1, float(power_mw) / 1000.0)
            time.sleep(0.25)
            raw_rate = self._read_count_rate(hydra)
            raw_rate, _, nd_filter_count = self._ensure_rate_safe(
                hydra, laser, power_mw, raw_rate, nd_filter_count,
                attenuation_by_count, safe_references,
            )
            if self._stop_requested.is_set() or raw_rate is None:
                break
            correction = attenuation_by_count[nd_filter_count]
            corrected_rate = raw_rate * correction
            calibration.append({
                "power_mw": float(power_mw),
                "raw_rate_cps": raw_rate,
                "corrected_rate_cps": corrected_rate,
                "nd_filter_count": nd_filter_count,
                "reference_nd_filter_count": self.config.initial_nd_filter_count,
                "nd_filter_od_per_filter": self.config.nd_filter_od,
                "attenuation_factor": correction,
            })
            safe_references[nd_filter_count] = (float(power_mw), raw_rate)
            self.log_message.emit(
                f"Calibration {index}/{len(powers_mw)}: {power_mw:.4f} mW, "
                f"raw {raw_rate:,.0f} cps, reference {corrected_rate:,.0f} cps."
            )

        if calibration and not self._stop_requested.is_set():
            self.config.output_directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = self.config.output_directory / f"power_count_rate_calibration_{stamp}.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("power_mw", "raw_rate_cps", "corrected_rate_cps", "nd_filter_count", "reference_nd_filter_count", "nd_filter_od_per_filter", "attenuation_factor"),
                )
                writer.writeheader()
                writer.writerows(calibration)
            self.log_message.emit(f"Saved power/count-rate calibration: {path}")
        return calibration, nd_filter_count, attenuation_by_count, safe_references

    def _acquire_power_point(
        self, hydra, laser, power_mw, nd_filter_count, point_type,
        attenuation_by_count, safe_references, *, target_count_rate=None,
        power_bounds=None, power_for_count_rate=None,
    ):
        actual_power_mw = float(power_mw)
        power_w = float(power_mw) / 1000.0
        laser.set_channel_power(1, power_w)
        time.sleep(0.25)
        self.log_message.emit(f"Set laser power to {power_mw:.4f} mW ({point_type} point)")

        count_rate = self._read_count_rate(hydra)
        count_rate, _, nd_filter_count = self._ensure_rate_safe(
            hydra, laser, power_mw, count_rate, nd_filter_count,
            attenuation_by_count, safe_references,
        )
        if self._stop_requested.is_set() or count_rate is None:
            return None, nd_filter_count, None, actual_power_mw
        if self._stop_requested.is_set():
            return None, nd_filter_count, None, actual_power_mw

        if target_count_rate is not None and power_bounds and power_for_count_rate:
            for attempt in range(1, 4):
                corrected_rate = count_rate * attenuation_by_count[nd_filter_count]
                deviation_percent = (
                    abs(corrected_rate - target_count_rate)
                    / max(target_count_rate, 1.0) * 100.0
                )
                if deviation_percent <= self.config.count_rate_tolerance_percent:
                    break

                equivalent_power = power_for_count_rate(corrected_rate, *power_bounds)
                target_power = power_for_count_rate(target_count_rate, *power_bounds)
                proposed_power = actual_power_mw + 0.75 * (target_power - equivalent_power)
                proposed_power = min(max(proposed_power, power_bounds[0]), power_bounds[1])
                if abs(proposed_power - actual_power_mw) < 1e-6:
                    self.log_message.emit(
                        f"Rate tuning stopped at {corrected_rate:,.0f} cps; "
                        "the calibration gives no useful adjustment in this interval."
                    )
                    break

                self.log_message.emit(
                    f"Adaptive rate {corrected_rate:,.0f} cps vs target "
                    f"{target_count_rate:,.0f}; adjusting to {proposed_power:.4f} mW "
                    f"(attempt {attempt}/3)."
                )
                actual_power_mw = proposed_power
                power_w = actual_power_mw / 1000.0
                laser.set_channel_power(1, power_w)
                time.sleep(0.25)
                count_rate = self._read_count_rate(hydra)
                count_rate, _, nd_filter_count = self._ensure_rate_safe(
                    hydra, laser, actual_power_mw, count_rate, nd_filter_count,
                    attenuation_by_count, safe_references,
                )
                if self._stop_requested.is_set() or count_rate is None:
                    return None, nd_filter_count, None, actual_power_mw

            corrected_rate = count_rate * attenuation_by_count[nd_filter_count]
            self.log_message.emit(
                f"Adaptive acquisition at {actual_power_mw:.4f} mW: "
                f"{corrected_rate:,.0f} reference cps (target {target_count_rate:,.0f})."
            )

        # Preserve the detector rate measured immediately before acquisition.
        raw_initial_count_rate = count_rate
        initial_count_rate = raw_initial_count_rate * attenuation_by_count[nd_filter_count]
        safe_references[nd_filter_count] = (actual_power_mw, raw_initial_count_rate)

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
                updated_count = self._add_filter_and_calibrate(
                    hydra, laser, actual_power_mw, count_rate, nd_filter_count,
                    attenuation_by_count, safe_references,
                )
                if updated_count is None:
                    self._stop_requested.set()
                    break
                nd_filter_count = updated_count
                self.log_message.emit(
                    f"ND filter count updated to {nd_filter_count}; restarting this power point."
                )
                laser.set_channel_power(1, power_w)
                time.sleep(0.25)
                count_rate = self._read_count_rate(hydra)
                count_rate, _, nd_filter_count = self._ensure_rate_safe(
                    hydra, laser, actual_power_mw, count_rate, nd_filter_count,
                    attenuation_by_count, safe_references,
                )
                if count_rate is None or self._stop_requested.is_set():
                    break
                raw_initial_count_rate = count_rate
                initial_count_rate = raw_initial_count_rate * attenuation_by_count[nd_filter_count]
                safe_references[nd_filter_count] = (actual_power_mw, raw_initial_count_rate)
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
            attenuation_factor=attenuation_by_count[nd_filter_count],
            nd_filter_od=self.config.nd_filter_od,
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

            calibration, nd_filter_count, attenuation_by_count, safe_references = (
                self._run_power_rate_sweep(
                    hydra, laser, powers_mw, self.config.initial_nd_filter_count
                )
            )
            if self._stop_requested.is_set():
                raise RuntimeError("Measurement stopped during the count-rate calibration sweep.")
            if not calibration:
                raise RuntimeError("The count-rate calibration produced no usable points.")

            if nd_filter_count > self.config.initial_nd_filter_count:
                self.log_message.emit(
                    "Calibration added ND filters; reset the filter stack before the "
                    "histogram sweep starts at its lower power range."
                )
                if not self._wait_for_filter_reset(self.config.initial_nd_filter_count):
                    raise RuntimeError("Measurement stopped while waiting for the ND filter reset.")
                nd_filter_count = self.config.initial_nd_filter_count
                self.nd_filter_count_changed.emit(nd_filter_count)

            def power_for_count_rate(target_rate, left_power, right_power):
                points = [
                    (row["power_mw"], row["corrected_rate_cps"])
                    for row in calibration
                    if left_power <= row["power_mw"] <= right_power
                ]
                brackets = []
                for (p1, r1), (p2, r2) in zip(points, points[1:]):
                    if r1 == r2:
                        continue
                    if min(r1, r2) <= target_rate <= max(r1, r2):
                        fraction = (target_rate - r1) / (r2 - r1)
                        brackets.append((abs(p2 - p1), p1 + fraction * (p2 - p1)))
                if brackets:
                    return min(brackets, key=lambda item: item[0])[1]
                # A noisy/non-monotonic calibration may not bracket the target
                # inside this interval; the interval's power midpoint is a
                # bounded fallback and the measured rate is still checked.
                return (left_power + right_power) / 2.0

            scan = AdaptiveScan(
                powers_mw,
                target_spacing_cps=self.config.target_count_rate_spacing_cps,
                change_threshold_percent=self.config.jump_threshold_percent,
                max_refinements=self.config.max_refinements,
                power_for_count_rate=power_for_count_rate,
            )
            last_requested_power_mw = None
            self.nd_filter_count_changed.emit(nd_filter_count)
            self.adaptive_plan_changed.emit([])
            self.log_message.emit(
                f"Calibration complete. Starting {len(powers_mw)} histogram points; "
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
                    attenuation_by_count, safe_references,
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
                saved_path, nd_filter_count, initial_count_rate, actual_power_mw = self._acquire_power_point(
                    hydra, laser, power_mw, nd_filter_count, "adaptive",
                    attenuation_by_count, safe_references,
                    target_count_rate=target_count_rate,
                    power_bounds=power_bounds,
                    power_for_count_rate=power_for_count_rate,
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
