"""Evidence-based calibration workflow for the PushNav telescope IMU."""

from __future__ import annotations

from dataclasses import dataclass
import math
import json
from pathlib import Path
import threading
import time

import numpy as np

from evf.imu.alignment_calibration import (
    camera_from_telescope_from_pairs,
    sensor_to_telescope_from_sweep_axes,
)
from evf.solver.sync import orientation_from_radec_roll


@dataclass(frozen=True)
class SensorSweep:
    axis: str
    direction: int
    sensor_axis: tuple[float, float, float]
    sample_count: int
    duration_s: float
    integrated_angle_deg: float
    gyro_noise_dps: float
    started_at: float
    finished_at: float


@dataclass(frozen=True)
class CameraPair:
    frame_id: int
    frame_timestamp: float
    device_time_us: int
    quaternion: tuple[float, float, float, float]
    camera_to_sky: tuple[tuple[float, float, float], ...]
    timestamp_quality: str = "untrusted"
    clock_sync_verified: bool = False
    timing_uncertainty_s: float | None = None
    timestamp_source: str = "untrusted"
    exposure_midpoint_verified: bool = False
    evidence_origin: str = "untrusted"
    stationary_evidence: dict | None = None


class ImuAlignmentWorkflow:
    """Collect and validate actual physical alignment measurements."""

    MIN_SWEEP_SAMPLES = 50
    MIN_SWEEP_ANGLE_DEG = 8.0
    MIN_SWEEP_DURATION_S = 1.0
    MAX_SWEEP_DURATION_S = 30.0
    MAX_SWEEP_NOISE_DPS = 3.0
    MIN_CAMERA_PAIRS = 3
    MAX_SENSOR_RMS_DEG = 5.0
    MAX_CAMERA_RMS_DEG = 3.0
    MIN_CAMERA_PAIR_SEPARATION_DEG = 2.0
    # A callback-centered stillness window is an alternative physical-fit
    # method only. It never establishes exposure timing.
    STATIONARY_WINDOW_HALF_WIDTH_S = 0.75
    STATIONARY_MIN_SAMPLES = 40
    STATIONARY_MAX_SAMPLE_GAP_S = 0.500
    STATIONARY_MAX_ORIENTATION_EXCURSION_DEG = 0.35
    STATIONARY_MAX_CURRENT_SAMPLE_AGE_S = 0.20
    STATIONARY_MAX_FRAME_AGE_S = 5.0

    def __init__(self, service):
        self.service = service
        self._lock = threading.RLock()
        self._active_sweep = None
        self._sweeps = []
        self._camera_pairs = []
        self._sensor_fit = None
        self._camera_fit = None
        # Deferred iPhone callback-window retries run off the camera/solver
        # callback thread. One retry per frame prevents duplicate workers.
        self._camera_pair_retry_lock = threading.Lock()
        self._camera_pair_retry_pending: set[int] = set()
        self._camera_pair_retry_threads: set[threading.Thread] = set()
        self._camera_pair_retry_shutdown = threading.Event()
        self.CAMERA_PAIR_RETRY_TIMEOUT_S = 2.0
        self.CAMERA_PAIR_RETRY_POLL_INTERVAL_S = 0.020

    @staticmethod
    def _timing_is_verified(item) -> bool:
        """Only accept independently verified exposure-midpoint timestamps."""
        uncertainty = getattr(item, "timing_uncertainty_s", None)
        try:
            uncertainty = float(uncertainty)
        except (TypeError, ValueError):
            return False
        return bool(
            getattr(item, "timestamp_quality", "untrusted") == "exposure_midpoint"
            and getattr(item, "clock_sync_verified", False) is True
            and getattr(item, "exposure_midpoint_verified", False) is True
            and getattr(item, "evidence_origin", "untrusted") == "physical"
            and math.isfinite(uncertainty)
            and 0.0 <= uncertainty <= 0.010
        )



    @staticmethod
    def _camera_pair_retryable_rejection(reason: str | None) -> bool:
        """Only retry failures that can be fixed by later-arriving phone samples."""
        if not isinstance(reason, str):
            return False
        return (
            reason.startswith("iPhone event stream ends ")
            or reason.startswith("not enough iPhone orientation history (")
        )

    def schedule_camera_pair_retry(
        self, pointing, frame_timestamp: float, frame_id: int, frame_metadata,
        *, on_success=None, should_stop=None, retry_reason=None,
    ) -> bool:
        """Retry a temporarily incomplete iPhone callback window in a worker.

        The camera/solver callback returns immediately. Retries are bounded,
        limited to one worker per frame, and re-run the complete original
        validation on every attempt. Motion, timestamp provenance, continuity,
        quaternion, sample-gap, and interpolation gates are never bypassed.
        """
        frame_id = int(frame_id)
        reason = retry_reason or getattr(self, "_last_stationary_rejection", None)
        if not self._camera_pair_retryable_rejection(reason):
            return False
        if self._camera_pair_retry_shutdown.is_set():
            return False

        with self._camera_pair_retry_lock:
            if frame_id in self._camera_pair_retry_pending:
                return False
            self._camera_pair_retry_pending.add(frame_id)

        timeout_s = max(0.0, float(self.CAMERA_PAIR_RETRY_TIMEOUT_S))
        poll_s = max(0.005, float(self.CAMERA_PAIR_RETRY_POLL_INTERVAL_S))

        def worker():
            deadline = time.monotonic() + timeout_s
            last_error = reason
            succeeded = False
            timed_out = False
            try:
                while not self._camera_pair_retry_shutdown.is_set():
                    if should_stop is not None:
                        try:
                            if should_stop():
                                return
                        except Exception:
                            return
                    try:
                        self.capture_camera_pair(
                            pointing, frame_timestamp, frame_id, frame_metadata
                        )
                    except Exception as exc:
                        last_error = str(exc)
                        prefix = "Camera pair rejected: "
                        if last_error.startswith(prefix):
                            last_error = last_error[len(prefix):]
                        if not self._camera_pair_retryable_rejection(last_error):
                            return
                    else:
                        succeeded = True
                        if on_success is not None:
                            try:
                                on_success()
                            except Exception:
                                # Pair capture is valid even if a subsequent fit
                                # cannot yet be computed; the next pair can retry it.
                                pass
                        return

                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        break
                    self._camera_pair_retry_shutdown.wait(min(poll_s, remaining))
            finally:
                if timed_out and not succeeded and not self._camera_pair_retry_shutdown.is_set():
                    with self._lock:
                        self._last_camera_pair_rejection = (
                            f"Camera pair retry expired after {timeout_s:.2f}s: "
                            f"{last_error or 'iPhone callback window remained incomplete'}"
                        )
                with self._camera_pair_retry_lock:
                    self._camera_pair_retry_pending.discard(frame_id)
                    self._camera_pair_retry_threads.discard(threading.current_thread())

        thread = threading.Thread(
            target=worker,
            name=f"pushnav-iphone-pair-retry-{frame_id}",
            daemon=True,
        )
        with self._camera_pair_retry_lock:
            self._camera_pair_retry_threads.add(thread)
        try:
            thread.start()
        except Exception:
            with self._camera_pair_retry_lock:
                self._camera_pair_retry_pending.discard(frame_id)
                self._camera_pair_retry_threads.discard(thread)
            raise
        return True

    def stop_camera_pair_retries(self, timeout: float = 1.0) -> None:
        """Cancel and briefly join deferred pair workers during shutdown."""
        self._camera_pair_retry_shutdown.set()
        with self._camera_pair_retry_lock:
            threads = tuple(self._camera_pair_retry_threads)
        deadline = time.monotonic() + max(0.0, float(timeout))
        for thread in threads:
            if thread is threading.current_thread():
                continue
            thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def _iphone_stationary_capture_evidence(self, frame_timestamp: float, frame_metadata):
        """Qualify a phone/camera pair using the phone's own timestamped history.

        The iPhone has no Arduino serial stream. Its fused orientation samples are
        already mapped into the Windows monotonic domain, so callback pairing is
        based on an interpolated quaternion plus a stationary window around the
        camera callback. This is callback/stationary evidence, never an exposure-
        midpoint claim.
        """
        def reject(reason):
            self._last_stationary_rejection = reason
            return None

        service = self.service
        if service is None:
            return reject("iPhone motion service is unavailable")

        if (
            getattr(frame_metadata, "timestamp_quality", "untrusted") != "callback"
            or getattr(frame_metadata, "timestamp_source", "")
            != "directshow_sample_callback_qpc"
            or getattr(frame_metadata, "clock_sync_verified", False) is not True
            or getattr(frame_metadata, "exposure_midpoint_verified", False) is True
            or getattr(frame_metadata, "evidence_origin", "untrusted") != "physical"
        ):
            return reject("camera callback timestamp provenance is not qualified")

        try:
            timestamp = float(frame_timestamp)
        except (TypeError, ValueError, OverflowError):
            return reject("camera callback timestamp is invalid")
        if not math.isfinite(timestamp):
            return reject("camera callback timestamp is not finite")

        now = time.monotonic()
        frame_age = now - timestamp
        if frame_age < -0.05:
            return reject(f"camera callback is in the future ({-frame_age:.3f}s)")
        if frame_age > self.STATIONARY_MAX_FRAME_AGE_S:
            return reject(f"camera callback is too old ({frame_age:.3f}s)")

        history = tuple(getattr(service, "orientation_history", ()))
        if len(history) < self.STATIONARY_MIN_SAMPLES:
            return reject(
                f"not enough iPhone orientation history ({len(history)} samples; "
                f"need {self.STATIONARY_MIN_SAMPLES})"
            )

        half_width = float(self.STATIONARY_WINDOW_HALF_WIDTH_S)
        window_start = timestamp - half_width
        window_end = timestamp + half_width

        def event_time(item):
            value = getattr(item, "event_time_monotonic", None)
            if value is None:
                value = getattr(item, "received_at_monotonic", None)
            try:
                return float(value)
            except (TypeError, ValueError, OverflowError):
                return float("nan")

        ordered = sorted(
            (item for item in history if math.isfinite(event_time(item))),
            key=event_time,
        )
        if not ordered:
            return reject("iPhone event-time history is empty")
        first_time = event_time(ordered[0])
        last_time = event_time(ordered[-1])
        if first_time > window_start:
            return reject(
                f"iPhone history starts {first_time - window_start:.3f}s after "
                "the stationary callback window begins"
            )
        if last_time < window_end:
            return reject(
                f"iPhone event stream ends {window_end - last_time:.3f}s before "
                "the callback stationary window is covered; check phone clock and push delay"
            )

        selected = [
            item for item in ordered
            if window_start - self.STATIONARY_MAX_SAMPLE_GAP_S
            <= event_time(item)
            <= window_end + self.STATIONARY_MAX_SAMPLE_GAP_S
        ]
        if len(selected) < self.STATIONARY_MIN_SAMPLES:
            return reject(
                f"stationary callback window has only {len(selected)} iPhone samples"
            )

        continuity_ids = {int(getattr(item, "continuity_id", 0)) for item in selected}
        if len(continuity_ids) != 1:
            return reject("iPhone continuity changed inside the callback window")

        maximum_gap = 0.0
        for left, right in zip(selected, selected[1:]):
            gap = event_time(right) - event_time(left)
            if gap <= 0.0:
                return reject("iPhone event timestamps are not strictly increasing")
            maximum_gap = max(maximum_gap, gap)
        if maximum_gap > self.STATIONARY_MAX_SAMPLE_GAP_S:
            return reject(
                f"iPhone sample gap is too large ({maximum_gap * 1000.0:.1f} ms)"
            )

        try:
            q0 = np.asarray(selected[0].quaternion, dtype=float)
            q0_norm = float(np.linalg.norm(q0))
            if q0.shape != (4,) or not np.isfinite(q0).all() or q0_norm < 1e-9:
                return reject("iPhone stationary-window quaternion is invalid")
            q0 /= q0_norm
            max_excursion = 0.0
            for item in selected[1:]:
                q = np.asarray(item.quaternion, dtype=float)
                norm = float(np.linalg.norm(q))
                if q.shape != (4,) or not np.isfinite(q).all() or norm < 1e-9:
                    return reject("iPhone stationary-window quaternion is invalid")
                q /= norm
                dot = float(np.clip(abs(np.dot(q0, q)), 0.0, 1.0))
                excursion = math.degrees(2.0 * math.acos(dot))
                max_excursion = max(max_excursion, excursion)
        except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
            return reject("iPhone stationary-window quaternion could not be checked")

        if max_excursion > self.STATIONARY_MAX_ORIENTATION_EXCURSION_DEG:
            return reject(
                "iPhone moved during the callback stationary window "
                f"({max_excursion:.3f} deg; limit "
                f"{self.STATIONARY_MAX_ORIENTATION_EXCURSION_DEG:.3f} deg)"
            )

        orientation = service.orientation_at_host_time(
            timestamp, max_gap_us=30_000
        )
        if orientation is None:
            return reject(
                "no iPhone orientation samples bracket the camera callback within 30 ms"
            )
        target_time_us, _ = orientation
        self._last_stationary_rejection = None
        return {
            "capture_mode": "iphone_stationary_callback",
            "window_start_host_monotonic": float(window_start),
            "window_end_host_monotonic": float(window_end),
            "window_duration_s": float(2.0 * half_width),
            "sample_count": int(len(selected)),
            "maximum_sample_gap_s": float(maximum_gap),
            "maximum_orientation_excursion_deg": float(max_excursion),
            "continuity_id": int(next(iter(continuity_ids))),
            "continuity_verified": True,
            "window_coverage_verified": True,
            "exposure_time_established": False,
            "timestamp_quality": "callback",
            "timestamp_source": "directshow_sample_callback_qpc",
            "target_device_time_us": int(target_time_us),
            "sample_timebase": "iphone_event_host_monotonic",
            "event_time_alignment": "camera_callback_bracketed_by_stationary_phone_history",
        }

    def _stationary_capture_evidence(self, frame_timestamp: float, frame_metadata):
        """Validate stationary camera evidence using the active IMU timebase.

        Windows receipt timestamps may be bursty because serial packets arrive
        in batches. Sample continuity and coverage are therefore measured using
        unwrapped Arduino device timestamps.

        Camera callback time is mapped to the Arduino timeline using the
        existing minimum-observed serial receipt offset. This is approximate
        callback alignment, not exposure-midpoint evidence.
        """
        import math
        import time
        import numpy as np
        from evf.imu.clock_sync import map_host_time_to_device_us

        def reject(reason):
            self._last_stationary_rejection = reason
            return None

        self._last_stationary_rejection = None
        service = self.service

        if service is None:
            return reject("IMU service is unavailable")

        # The iPhone service exposes fused, host-mapped orientation history but
        # intentionally has no Arduino serial stream. Do not route it through
        # the Arduino-only stationary timing mapper below.
        if getattr(service, "is_iphone_motion_source", False) is True:
            return self._iphone_stationary_capture_evidence(
                frame_timestamp, frame_metadata
            )

        stream = getattr(service, "stream", None)
        if stream is None or getattr(stream, "history", None) is None:
            return reject("IMU device-time history is unavailable for callback timing")

        if (
            getattr(frame_metadata, "timestamp_quality", "untrusted") != "callback"
            or getattr(frame_metadata, "timestamp_source", "")
            != "directshow_sample_callback_qpc"
            or getattr(frame_metadata, "clock_sync_verified", False) is not True
            or getattr(frame_metadata, "exposure_midpoint_verified", False) is True
        ):
            return reject("camera callback timing provenance is not qualified")

        try:
            timestamp = float(frame_timestamp)
        except (TypeError, ValueError, OverflowError):
            return reject("camera callback timing timestamp is invalid")

        if not math.isfinite(timestamp):
            return reject("camera callback timing timestamp is not finite")

        now = time.monotonic()
        frame_age = now - timestamp

        if frame_age < -0.05:
            return reject(
                f"camera callback timing is in the future ({-frame_age:.3f}s)"
            )

        if frame_age > self.STATIONARY_MAX_FRAME_AGE_S:
            return reject(
                f"camera callback is too old ({frame_age:.3f}s)"
            )

        history = stream.history
        records = tuple(history.snapshot())

        if not records:
            return reject("no raw Arduino device-time samples are available")

        latest_record = history.latest()
        if latest_record is None:
            return reject("no latest Arduino sample is available")

        latest_age = now - float(latest_record.received_at_monotonic)

        if not 0.0 <= latest_age <= self.STATIONARY_MAX_CURRENT_SAMPLE_AGE_S:
            return reject(
                f"latest IMU sample is stale ({latest_age:.3f}s)"
            )

        # Measure the observed variation in serial receipt offset across the
        # same last 256 batch endpoints used by the clock mapper.
        endpoints = {}
        for record in records:
            endpoints[record.batch_id] = record

        recent_endpoints = list(endpoints.values())[-256:]

        offsets = [
            float(record.received_at_monotonic)
            - int(record.device_time_us) / 1_000_000.0
            for record in recent_endpoints
        ]

        if not offsets or not all(math.isfinite(v) for v in offsets):
            return reject("Arduino-to-host clock mapping is unavailable")

        offset_span_s = max(offsets) - min(offsets)

        # A large offset spread makes camera-to-device alignment too uncertain.
        if offset_span_s > 0.250:
            return reject(
                "Arduino-to-host clock mapping is too variable "
                f"({offset_span_s * 1000.0:.1f} ms)"
            )

        target_device_us = map_host_time_to_device_us(
            records,
            timestamp,
            max_batches=256,
        )

        if target_device_us is None:
            return reject(
                "camera callback timing could not be mapped to Arduino device time"
            )

        # Expand the stationary window by observed clock-offset variation.
        # This accounts for uncertainty in where the callback falls within
        # the serial receipt-latency range without weakening sample-gap tests.
        base_half_width_s = float(self.STATIONARY_WINDOW_HALF_WIDTH_S)
        effective_half_width_s = base_half_width_s + offset_span_s

        uncertainty_us = int(round(offset_span_s * 1_000_000.0))
        half_width_us = int(round(effective_half_width_s * 1_000_000.0))

        window_start_device_us = target_device_us - half_width_us
        window_end_device_us = target_device_us + half_width_us

        # Select estimator orientations by their original Arduino timestamps.
        orientation_history = tuple(
            getattr(service, "orientation_history", ())
        )

        samples = sorted(
            (
                item for item in orientation_history
                if window_start_device_us
                <= int(item.device_time_us)
                <= window_end_device_us
            ),
            key=lambda item: int(item.device_time_us),
        )

        if len(samples) < self.STATIONARY_MIN_SAMPLES:
            return reject(
                f"only {len(samples)} initialized-window samples; "
                f"{self.STATIONARY_MIN_SAMPLES} required"
            )

        sample_times_us = [
            int(item.device_time_us) for item in samples
        ]

        # Coverage and gaps are measured in Arduino microseconds, not
        # Windows read/receipt timestamps.
        if (
            sample_times_us[0]
            > window_start_device_us
            + int(self.STATIONARY_MAX_SAMPLE_GAP_S * 1_000_000)
        ):
            return reject(
                "missing Arduino IMU coverage before camera callback timing"
            )

        # A live callback cannot require IMU samples that have not arrived
        # yet. Require coverage through the earliest plausible callback time,
        # accounting for the observed Arduino-to-host clock uncertainty.
        earliest_callback_device_us = target_device_us - uncertainty_us

        if (
            sample_times_us[-1]
            < earliest_callback_device_us
            - int(self.STATIONARY_MAX_SAMPLE_GAP_S * 1_000_000)
        ):
            return reject(
                "missing Arduino IMU coverage through camera callback timing"
            )

        maximum_gap_us = max(
            (
                later - earlier
                for earlier, later in zip(
                    sample_times_us, sample_times_us[1:]
                )
            ),
            default=0,
        )

        maximum_gap_s = maximum_gap_us / 1_000_000.0

        if maximum_gap_s > self.STATIONARY_MAX_SAMPLE_GAP_S:
            return reject(
                "Arduino IMU sample gap too large "
                f"({maximum_gap_s * 1000.0:.1f} ms)"
            )

        continuity_ids = {
            int(item.continuity_id) for item in samples
        }

        if len(continuity_ids) != 1:
            return reject(
                "IMU continuity changed during stationary device-time window"
            )

        if any(
            getattr(item.attitude, "reference_initialized", False) is not True
            for item in samples
        ):
            return reject(
                "one or more IMU orientations are uninitialized"
            )

        quaternions = []

        for item in samples:
            try:
                q = np.asarray(item.quaternion, dtype=float)
            except (TypeError, ValueError, AttributeError):
                return reject("invalid IMU quaternion in stationary window")

            if q.shape != (4,) or not np.isfinite(q).all():
                return reject("non-finite IMU quaternion in stationary window")

            norm = float(np.linalg.norm(q))

            if not 0.9 <= norm <= 1.1:
                return reject(
                    f"IMU quaternion norm outside tolerance ({norm:.4f})"
                )

            quaternions.append(q / norm)

        reference = quaternions[len(quaternions) // 2]
        excursions = []

        for q in quaternions:
            dot = abs(float(np.dot(reference, q)))
            angle = math.degrees(
                2.0 * math.acos(float(np.clip(dot, -1.0, 1.0)))
            )
            excursions.append(angle)

        maximum_excursion = max(excursions, default=float("inf"))

        if (
            maximum_excursion
            > self.STATIONARY_MAX_ORIENTATION_EXCURSION_DEG
        ):
            return reject(
                "telescope moved too much during stationary window: "
                f"{maximum_excursion:.3f} degrees; "
                f"limit {self.STATIONARY_MAX_ORIENTATION_EXCURSION_DEG:.3f}"
            )

        return {
            "method": "stationary_imu_window",
            "window_start_monotonic": (
                timestamp - effective_half_width_s
            ),
            "window_end_monotonic": (
                timestamp + effective_half_width_s
            ),
            "window_duration_s": 2.0 * effective_half_width_s,
            "sample_count": int(len(samples)),
            "maximum_sample_gap_s": float(maximum_gap_s),
            "maximum_orientation_excursion_deg": float(maximum_excursion),
            "continuity_id": int(next(iter(continuity_ids))),
            "continuity_verified": True,
            "window_coverage_verified": True,
            "exposure_time_established": False,
            "timestamp_quality": "callback",
            "timestamp_source": "directshow_sample_callback_qpc",
            "target_device_time_us": int(target_device_us),
            "window_start_device_time_us": int(window_start_device_us),
            "window_end_device_time_us": int(window_end_device_us),
            "clock_mapping_offset_span_s": float(offset_span_s),
            "clock_mapping_uncertainty_us": int(uncertainty_us),
            "sample_timebase": "arduino_device_time_us",
        }



    def status(self):
        with self._lock:
            pair_modes = [
                "exposure_midpoint" if self._timing_is_verified(item)
                else "stationary_capture" if item.stationary_evidence is not None
                else "untrusted"
                for item in self._camera_pairs
            ]
            compatible_modes = len(set(pair_modes)) <= 1
            pairs_qualified = all(mode != "untrusted" for mode in pair_modes)
            capture_mode = (
                pair_modes[0] if pair_modes and compatible_modes
                else "mixed" if pair_modes else None
            )
            return {
                "active_sweep": (
                    {
                        "axis": self._active_sweep["axis"],
                        "direction": self._active_sweep["direction"],
                        "elapsed_s": max(
                            0.0, time.monotonic() - self._active_sweep["started_at"]
                        ),
                    }
                    if self._active_sweep else None
                ),
                "sensor_sweep_count": (
                    len(self._sweeps) if self._sweeps
                    else int((self._sensor_fit or {}).get("sweep_count", 0))
                ),
                "sensor_sweeps": (
                    [
                        {
                            "index": index,
                            "axis": item.axis,
                            "direction": item.direction,
                            "sensor_axis": list(item.sensor_axis),
                            "sample_count": item.sample_count,
                            "duration_s": item.duration_s,
                            "integrated_angle_deg": item.integrated_angle_deg,
                            "gyro_noise_dps": item.gyro_noise_dps,
                        }
                        for index, item in enumerate(self._sweeps)
                    ]
                    if self._sweeps else [
                        {"index": index, **item}
                        for index, item in enumerate(
                            (self._sensor_fit or {}).get("sweeps", [])
                        )
                    ]
                ),
                "camera_pair_count": len(self._camera_pairs),
                "last_camera_pair_rejection": getattr(self, "_last_camera_pair_rejection", None),
                "last_stationary_rejection": getattr(self, "_last_stationary_rejection", None),
                "camera_pair_retry_pending_count": len(self._camera_pair_retry_pending),
                "camera_fit_error": getattr(self, "_camera_fit_error", None),
                "trusted_camera_pair_count": sum(
                    self._timing_is_verified(item) for item in self._camera_pairs
                ),
                "stationary_camera_pair_count": sum(
                    item.stationary_evidence is not None for item in self._camera_pairs
                ),
                "camera_pair_capture_mode": capture_mode,
                "camera_exposure_midpoint_ready": (
                    len(self._camera_pairs) >= self.MIN_CAMERA_PAIRS
                    and all(self._timing_is_verified(item) for item in self._camera_pairs)
                ),
                "camera_timing_ready": (
                    len(self._camera_pairs) >= self.MIN_CAMERA_PAIRS
                    and pairs_qualified
                    and compatible_modes
                ),
                "sensor_fit": self._sensor_fit,
                "camera_fit": self._camera_fit,
                "ready_to_finalize": (
                    self._sensor_fit is not None
                    and self._camera_fit is not None
                    and len(self._camera_pairs) >= self.MIN_CAMERA_PAIRS
                    and pairs_qualified
                    and compatible_modes
                ),
            }


    def remove_sensor_sweep(self, index: int) -> dict:
        """Remove one reviewed sweep and invalidate dependent sensor fit."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Sweep index must be an integer")

        with self._lock:
            if self._active_sweep is not None:
                raise RuntimeError("Cannot remove a sweep while a sweep is active")
            if self._camera_pairs:
                raise RuntimeError(
                    "Cannot remove sensor sweeps after camera pairs exist; "
                    "reset the alignment workflow first"
                )
            if index < 0 or index >= len(self._sweeps):
                raise ValueError("Sweep index is out of range")

            removed = self._sweeps.pop(index)
            self._sensor_fit = None
            self._camera_fit = None

        return self.status()

    def start_sensor_sweep(self, axis: str, direction: int):
        axis = str(axis).lower()
        if axis not in ("altitude", "azimuth"):
            raise ValueError("axis must be altitude or azimuth")
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or +1")

        if self.service is None or self.service.stream is None:
            raise RuntimeError("IMU stream is not running")

        with self._lock:
            if self._active_sweep is not None:
                raise RuntimeError("A sensor sweep is already active")

            self._active_sweep = {
                "axis": axis,
                "direction": int(direction),
                "started_at": time.monotonic(),
                "device_start_us": (
                    self.service.stream.history.latest().device_time_us
                    if self.service.stream.history.latest() else None
                ),
            }

    def finish_sensor_sweep(self):
        with self._lock:
            active = self._active_sweep
            if active is None:
                raise RuntimeError("No sensor sweep is active")
            self._active_sweep = None

        finished = time.monotonic()
        duration = finished - active["started_at"]
        if not self.MIN_SWEEP_DURATION_S <= duration <= self.MAX_SWEEP_DURATION_S:
            raise ValueError(
                f"Sweep duration must be between "
                f"{self.MIN_SWEEP_DURATION_S:.0f} and "
                f"{self.MAX_SWEEP_DURATION_S:.0f} seconds"
            )

        records = self.service.stream.history.samples_between(
            active["started_at"], finished
        )
        if len(records) < self.MIN_SWEEP_SAMPLES:
            raise ValueError(
                f"Insufficient sweep samples: {len(records)}; "
                f"need at least {self.MIN_SWEEP_SAMPLES}"
            )

        # Use the device clock for integration; receipt timestamps select
        # the capture window but are not substituted for device time.
        records = sorted(records, key=lambda item: item.device_time_us)
        times = np.asarray(
            [item.device_time_us for item in records], dtype=float
        ) / 1_000_000.0
        gyro = np.asarray(
            [item.sample.gyro_dps for item in records], dtype=float
        )

        if not np.isfinite(gyro).all():
            raise ValueError("Sweep contains non-finite gyro samples")

        dt = np.diff(times)
        if np.any(dt <= 0) or np.any(dt > 0.1):
            raise ValueError("Sweep has invalid or discontinuous device timestamps")

        # Use the independently measured stationary gyro calibration. Do not
        # estimate bias from the sweep itself: a telescope still moving at
        # either endpoint would otherwise be mistaken for sensor bias.
        calibration_path = Path(self.service.config_dir) / "imu_calibration.json"
        try:
            with calibration_path.open("r", encoding="utf-8-sig") as handle:
                calibration = json.load(handle)
            bias = np.asarray(calibration["gyro_bias_dps"], dtype=float)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Run stationary gyroscope calibration before axis sweeps"
            ) from exc
        if bias.shape != (3,) or not np.isfinite(bias).all():
            raise ValueError("Saved gyro bias must contain three finite values")
        corrected = gyro - bias

        edge_count = max(10, len(gyro) // 10)
        edge_magnitudes = np.linalg.norm(
            np.vstack((corrected[:edge_count], corrected[-edge_count:])),
            axis=1,
        )
        if (
            float(np.median(edge_magnitudes)) > 2.0
            or float(np.percentile(edge_magnitudes, 90)) > 5.0
        ):
            raise ValueError(
                "Keep the telescope stationary at the beginning and end "
                "of each sweep"
            )

        magnitudes = np.linalg.norm(corrected, axis=1)
        moving = magnitudes >= 1.0
        if int(np.count_nonzero(moving)) < self.MIN_SWEEP_SAMPLES // 2:
            raise ValueError(
                "Not enough moving gyro samples; make a deliberate, "
                "continuous telescope sweep"
            )

        moving_vectors = corrected[moving]
        # Robustly estimate the signed axis from all moving samples. Reject
        # sweeps that reverse or wander rather than averaging them into a
        # misleading direction.
        axis_vector = np.median(moving_vectors, axis=0)
        axis_norm = float(np.linalg.norm(axis_vector))
        if axis_norm < 1.0:
            raise ValueError("Measured sweep axis is too weak")

        sensor_axis = (axis_vector * active["direction"]) / axis_norm
        projections = corrected @ sensor_axis
        moving_projection = projections[moving]
        aligned_fraction = float(np.mean(
            moving_projection * active["direction"] > 0.0
        ))
        if aligned_fraction < 0.85:
            raise ValueError(
                "Sweep direction reversed or was inconsistent; capture one "
                "continuous motion in the requested direction"
            )
        perpendicular = corrected - projections[:, None] * sensor_axis
        gyro_noise = float(np.median(np.linalg.norm(
            perpendicular[moving], axis=1
        )))

        if gyro_noise > self.MAX_SWEEP_NOISE_DPS:
            raise ValueError(
                f"Sweep gyro noise too high ({gyro_noise:.2f} dps)"
            )

        # Integrate angular speed over device-clock intervals. The measured
        # direction is retained in sensor_axis; the target direction is
        # selected explicitly by the operator.
        # Integrate signed angular velocity projected onto the fitted axis.
        # Keep rate and dt arrays aligned across every timestamp interval.
        signed_rate = projections * active["direction"]
        interval_rate = 0.5 * (signed_rate[:-1] + signed_rate[1:])
        integrated = float(np.sum(np.maximum(interval_rate, 0.0) * dt))
        if integrated < self.MIN_SWEEP_ANGLE_DEG:
            raise ValueError(
                f"Sweep moved only {integrated:.1f} degrees; "
                f"need at least {self.MIN_SWEEP_ANGLE_DEG:.0f}"
            )

        result = SensorSweep(
            axis=active["axis"],
            direction=active["direction"],
            sensor_axis=tuple(float(v) for v in sensor_axis),
            sample_count=len(records),
            duration_s=duration,
            integrated_angle_deg=integrated,
            gyro_noise_dps=gyro_noise,
            started_at=active["started_at"],
            finished_at=finished,
        )

        with self._lock:
            self._sweeps.append(result)
            self._sensor_fit = None

        return self.status()

    def fit_sensor_alignment(self):
        with self._lock:
            sweeps = tuple(self._sweeps)

        for axis in ("altitude", "azimuth"):
            directions = {
                item.direction for item in sweeps if item.axis == axis
            }
            if directions != {-1, 1}:
                raise ValueError(
                    f"Capture both positive and negative {axis} sweeps"
                )

        # Positive and negative telescope movements must identify the
        # same canonical sensor axis. A reversed operator movement would
        # otherwise be silently absorbed into the fitted sensor transform.
        for axis in ("altitude", "azimuth"):
            positive = [
                np.asarray(item.sensor_axis, dtype=float)
                for item in sweeps
                if item.axis == axis and item.direction == 1
            ]
            negative = [
                np.asarray(item.sensor_axis, dtype=float)
                for item in sweeps
                if item.axis == axis and item.direction == -1
            ]

            positive_axis = np.mean(positive, axis=0)
            negative_axis = np.mean(negative, axis=0)

            positive_norm = float(np.linalg.norm(positive_axis))
            negative_norm = float(np.linalg.norm(negative_axis))

            if positive_norm < 1e-8 or negative_norm < 1e-8:
                raise ValueError(
                    f"Insufficient directional consistency for {axis}"
                )

            alignment = float(
                np.dot(
                    positive_axis / positive_norm,
                    negative_axis / negative_norm,
                )
            )

            if alignment < 0.90:
                raise ValueError(
                    f"Positive and negative {axis} sweeps disagree "
                    f"(axis alignment {alignment:.3f}); repeat the "
                    "sweeps in their requested directions"
                )

        source = []
        target = []
        for item in sweeps:
            source.append(item.sensor_axis)
            if item.axis == "altitude":
                # Right-handed telescope frame: raising the aperture is -Y.
                target.append((0.0, -1.0, 0.0))
            else:
                # Positive azimuth is CCW viewed from above (+Z).
                target.append((0.0, 0.0, 1.0))

        matrix, rms, errors = sensor_to_telescope_from_sweep_axes(
            source, target
        )
        if rms > self.MAX_SENSOR_RMS_DEG:
            raise ValueError("Sensor alignment residual exceeds limit")

        result = {
            "matrix": matrix.tolist(),
            "rms_deg": float(rms),
            "residuals_deg": [float(v) for v in errors],
            "sweep_count": len(sweeps),
            "sample_count": sum(item.sample_count for item in sweeps),
            "axes": ["altitude", "azimuth"],
        }
        with self._lock:
            self._sensor_fit = result
        return result

    def restore_sensor_fit(self, evidence: dict) -> dict:
        """Restore a previously measured and validated physical sensor fit."""
        if not isinstance(evidence, dict) or evidence.get("evidence_origin") != "physical":
            raise ValueError("Persisted sensor fit lacks physical evidence")

        matrix = np.asarray(evidence.get("matrix"), dtype=float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("Persisted sensor matrix is malformed")
        if (
            not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4)
            or not math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-4)
        ):
            raise ValueError("Persisted sensor matrix is not a proper rotation")

        rms = float(evidence.get("rms_deg"))
        residuals = np.asarray(evidence.get("residuals_deg"), dtype=float)
        if (
            not math.isfinite(rms) or not 0.0 <= rms <= 2.0
            or residuals.shape != (4,)
            or not np.all(np.isfinite(residuals))
            or np.max(residuals) > 2.0
        ):
            raise ValueError("Persisted sensor fit residuals failed validation")

        records = evidence.get("sweeps")
        if not isinstance(records, list) or len(records) != 4:
            raise ValueError("Persisted fit must contain four physical sweeps")

        expected = {
            ("altitude", 1), ("altitude", -1),
            ("azimuth", 1), ("azimuth", -1),
        }
        seen = set()
        normalized = []
        total_samples = 0

        for item in records:
            if not isinstance(item, dict):
                raise ValueError("Malformed persisted sweep record")

            axis = str(item.get("axis", "")).lower()
            direction = item.get("direction")
            if axis not in ("altitude", "azimuth") or direction not in (-1, 1):
                raise ValueError("Invalid persisted sweep axis or direction")
            key = (axis, direction)
            if key in seen:
                raise ValueError("Duplicate persisted sweep direction")
            seen.add(key)

            vector = np.asarray(item.get("sensor_axis"), dtype=float)
            count = int(item.get("sample_count", 0))
            duration = float(item.get("duration_s", 0))
            angle = float(item.get("integrated_angle_deg", 0))
            noise = item.get("gyro_noise_dps")

            if (
                vector.shape != (3,) or not np.all(np.isfinite(vector))
                or abs(float(np.linalg.norm(vector)) - 1.0) > 0.02
                or count < 50 or not math.isfinite(duration) or duration < 1.0
                or not math.isfinite(angle) or angle < 8.0
            ):
                raise ValueError("Persisted physical sweep failed validation")
            if noise is not None and (
                not math.isfinite(float(noise)) or float(noise) < 0
            ):
                raise ValueError("Invalid persisted sweep noise value")

            total_samples += count
            normalized.append({
                "axis": axis,
                "direction": direction,
                "sensor_axis": vector.tolist(),
                "sample_count": count,
                "duration_s": duration,
                "integrated_angle_deg": angle,
                "gyro_noise_dps": None if noise is None else float(noise),
            })

        if seen != expected or total_samples != int(evidence.get("sample_count", -1)):
            raise ValueError("Persisted sweep set or sample total is inconsistent")

        restored = dict(evidence)
        restored.update({
            "matrix": matrix.tolist(),
            "rms_deg": rms,
            "residuals_deg": residuals.tolist(),
            "sweep_count": 4,
            "sample_count": total_samples,
            "sweeps": normalized,
        })

        with self._lock:
            if self._active_sweep is not None or self._sweeps:
                raise RuntimeError("Cannot restore over an active or populated workflow")
            self._sensor_fit = restored

        return self.status()

    def capture_camera_pair(
        self, pointing, frame_timestamp: float, frame_id: int, frame_metadata=None
    ):
        """Pair a solve with IMU orientation at a synchronized camera callback time."""
        if self.service is None:
            raise RuntimeError("IMU service is not running")
        if frame_metadata is None:
            raise ValueError("Camera frame has no timestamp provenance")
        stationary_evidence = None
        if not self._timing_is_verified(frame_metadata):
            stationary_evidence = self._stationary_capture_evidence(
                frame_timestamp, frame_metadata
            )
            if stationary_evidence is None:
                detail = getattr(
                    self, "_last_stationary_rejection", None
                ) or "stationary evidence did not qualify"
                with self._lock:
                    self._last_camera_pair_rejection = "Camera pair rejected: " + detail
                raise ValueError(
                    "Camera pair rejected: " + detail
                )

        if stationary_evidence is not None:
            # Reuse the exact timebase validated by the stationary evidence.
            device_time_us = int(
                stationary_evidence["target_device_time_us"]
            )
            if stationary_evidence.get("sample_timebase") == "iphone_event_host_monotonic":
                orientation = self.service.orientation_at_host_time(
                    frame_timestamp, max_gap_us=30_000
                )
                if orientation is None:
                    quaternion = None
                else:
                    device_time_us, quaternion = orientation
            else:
                quaternion = self.service.interpolated_quaternion(
                    device_time_us
                )

            if quaternion is None:
                detail = (
                    "No iPhone orientation brackets the camera callback"
                    if stationary_evidence.get("sample_timebase")
                    == "iphone_event_host_monotonic"
                    else "No initialized IMU orientation brackets the mapped "
                    "camera callback device time"
                )
                with self._lock:
                    self._last_camera_pair_rejection = detail
                raise ValueError(detail)
        else:
            # Verified exposure-midpoint timing retains the original
            # host-time interpolation path.
            orientation = self.service.orientation_at_host_time(
                frame_timestamp
            )
            if orientation is None:
                detail = "No initialized IMU orientation brackets this camera frame"
                with self._lock:
                    self._last_camera_pair_rejection = detail
                raise ValueError(detail)

            device_time_us, quaternion = orientation
        camera_matrix = orientation_from_radec_roll(
            pointing.ra_j2000,
            pointing.dec_j2000,
            pointing.roll,
        )

        pair = CameraPair(
            frame_id=int(frame_id),
            frame_timestamp=float(frame_timestamp),
            device_time_us=int(device_time_us),
            quaternion=tuple(float(v) for v in quaternion),
            camera_to_sky=tuple(
                tuple(float(v) for v in row) for row in camera_matrix
            ),
            timestamp_quality=frame_metadata.timestamp_quality,
            clock_sync_verified=bool(frame_metadata.clock_sync_verified),
            timing_uncertainty_s=frame_metadata.timing_uncertainty_s,
            timestamp_source=str(getattr(frame_metadata, "timestamp_source", "untrusted")),
            exposure_midpoint_verified=bool(frame_metadata.exposure_midpoint_verified),
            evidence_origin=str(frame_metadata.evidence_origin),
            stationary_evidence=stationary_evidence,
        )

        with self._lock:
            if any(item.frame_id == pair.frame_id for item in self._camera_pairs):
                self._last_camera_pair_rejection = (
                    f"duplicate frame ID {pair.frame_id}"
                )
                return self.status()
            # One pair per materially distinct pointing pose. This prevents a
            # stationary scope producing dozens of nearly identical solves
            # and dominating the camera/telescope rotation fit.
            new_matrix = np.asarray(pair.camera_to_sky, dtype=float)
            for existing in self._camera_pairs:
                old_matrix = np.asarray(existing.camera_to_sky, dtype=float)
                relative = old_matrix.T @ new_matrix
                cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
                separation = math.degrees(math.acos(cosine))
                if separation < self.MIN_CAMERA_PAIR_SEPARATION_DEG:
                    self._last_camera_pair_rejection = (
                        f"pointing separation {separation:.2f} deg is below "
                        f"the {self.MIN_CAMERA_PAIR_SEPARATION_DEG:.2f} deg minimum"
                    )
                    return self.status()
            self._camera_pairs.append(pair)
            self._camera_fit = None
            self._camera_fit_error = None
            self._last_camera_pair_rejection = None

        return self.status()

    def fit_camera_alignment(self):
        with self._lock:
            pairs = tuple(self._camera_pairs)

        if len(pairs) < self.MIN_CAMERA_PAIRS:
            raise ValueError(
                f"Need at least {self.MIN_CAMERA_PAIRS} distinct "
                "plate-solve/IMU pairs"
            )

        matrices = [np.asarray(item.camera_to_sky, dtype=float) for item in pairs]
        distinct_motion = []
        for i in range(len(matrices)):
            for j in range(i + 1, len(matrices)):
                relative = matrices[i].T @ matrices[j]
                angle = math.degrees(math.acos(float(np.clip(
                    (np.trace(relative) - 1.0) / 2.0, -1.0, 1.0
                ))))
                if angle >= 3.0:
                    distinct_motion.append(angle)

        try:
            matrix, rms, errors, diagnostics = camera_from_telescope_from_pairs(
                [item.quaternion for item in pairs],
                [item.camera_to_sky for item in pairs],
                minimum_pair_angle_deg=3.0,
                maximum_rms_deg=self.MAX_CAMERA_RMS_DEG,
                return_diagnostics=True,
            )
            inlier_indices = diagnostics["inlier_pair_indices"]
            if len(inlier_indices) < self.MIN_CAMERA_PAIRS:
                raise ValueError(
                    f"Only {len(inlier_indices)} original pointings support the "
                    f"camera fit; at least {self.MIN_CAMERA_PAIRS} are required. "
                    f"Rejected frame IDs: "
                    f"{[pairs[i].frame_id for i in diagnostics['rejected_pair_indices']]}"
                )

            inlier_frame_ids = [int(pairs[i].frame_id) for i in inlier_indices]
            rejected_frame_ids = [
                int(pairs[i].frame_id)
                for i in diagnostics["rejected_pair_indices"]
            ]
            result = {
                "matrix": matrix.tolist(),
                "rms_deg": float(rms),
                "residuals_deg": [float(v) for v in errors],
                "pair_count": len(inlier_indices),
                "input_pair_count": len(pairs),
                "frame_ids": inlier_frame_ids,
                "inlier_frame_ids": inlier_frame_ids,
                "rejected_frame_ids": rejected_frame_ids,
                "distinct_motion_count": len(distinct_motion),
                "candidate_axis_pair_count": diagnostics["candidate_axis_pair_count"],
                "inlier_axis_pair_count": diagnostics["inlier_axis_pair_count"],
                "rejected_axis_pair_count": diagnostics["rejected_axis_pair_count"],
                "all_axis_residuals_deg": diagnostics["all_axis_residuals_deg"],
                "inlier_threshold_deg": diagnostics["inlier_threshold_deg"],
            }
        except Exception as exc:
            with self._lock:
                self._camera_fit_error = f"{type(exc).__name__}: {exc}"
            raise

        with self._lock:
            self._camera_fit = result
            self._camera_fit_error = None
        return result

    def measured_result(self):
        with self._lock:
            sensor_fit = self._sensor_fit
            camera_fit = self._camera_fit
            all_pairs = tuple(self._camera_pairs)

        if sensor_fit is None or camera_fit is None:
            raise ValueError(
                "Both sensor and camera alignment fits must pass before finalization"
            )
        inlier_frame_ids = set(
            int(value) for value in camera_fit.get(
                "inlier_frame_ids", camera_fit.get("frame_ids", [])
            )
        )
        pairs = tuple(
            item for item in all_pairs if int(item.frame_id) in inlier_frame_ids
        )
        if len(pairs) < self.MIN_CAMERA_PAIRS:
            raise ValueError(
                "The robust camera fit does not retain enough original pairs "
                "for finalization"
            )

        modes = {
            "exposure_midpoint" if self._timing_is_verified(item)
            else "stationary_capture" if item.stationary_evidence is not None
            else "untrusted"
            for item in pairs
        }
        if "untrusted" in modes or len(modes) != 1:
            raise ValueError(
                "Camera inlier pairs must all use the same qualified timing method; "
                "do not mix exposure-midpoint and stationary-capture evidence"
            )
        capture_mode = next(iter(modes))

        if capture_mode == "exposure_midpoint":
            timing_evidence = {
                "capture_mode": "exposure_midpoint",
                "pair_count": len(pairs),
                "frame_ids": [item.frame_id for item in pairs],
                "timestamp_source": pairs[0].timestamp_source,
                "clock_sync_verified": True,
                "timing_uncertainty_s": max(
                    float(item.timing_uncertainty_s) for item in pairs
                ),
                "exposure_midpoint_verified": True,
                "evidence_origin": "physical",
                "timestamp_quality": "exposure_midpoint",
            }
            calibration_method = "physical_sweeps_and_paired_plate_solves_robust_v3"
        else:
            timing_evidence = {
                "capture_mode": "stationary_capture",
                "pair_count": len(pairs),
                "frame_ids": [item.frame_id for item in pairs],
                "timestamp_source": pairs[0].timestamp_source,
                "clock_sync_verified": all(
                    item.clock_sync_verified is True for item in pairs
                ),
                "timing_uncertainty_s": None,
                "exposure_midpoint_verified": False,
                "exposure_time_established": False,
                "evidence_origin": "physical",
                "timestamp_quality": "callback",
                "stationary_window_evidence": [
                    {"frame_id": item.frame_id, **item.stationary_evidence}
                    for item in pairs
                ],
            }
            calibration_method = "physical_sweeps_and_stationary_camera_pairs_robust_v4"

        return {
            "sensor_to_telescope": sensor_fit["matrix"],
            "camera_from_telescope": camera_fit["matrix"],
            "sensor_evidence": sensor_fit,
            "camera_evidence": camera_fit,
            "camera_timing_evidence": timing_evidence,
            "calibration_method": calibration_method,
            "created_at_unix": time.time(),
        }

    def reset(self):
        with self._lock:
            if self._active_sweep is not None:
                raise RuntimeError("Finish or cancel the active sweep first")
            self._sweeps.clear()
            self._camera_pairs.clear()
            self._sensor_fit = None
            self._camera_fit = None




