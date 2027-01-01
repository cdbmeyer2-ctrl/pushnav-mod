from __future__ import annotations

import math
import time
from types import SimpleNamespace

import pytest

from evf.imu.alignment_workflow import ImuAlignmentWorkflow


class FakeRawHistory:
    def __init__(self, orientations):
        self._records = tuple(
            SimpleNamespace(
                batch_id=index,
                device_time_us=int(item.device_time_us),
                received_at_monotonic=float(item.received_at_monotonic),
            )
            for index, item in enumerate(orientations)
        )

    def snapshot(self):
        return self._records

    def latest(self):
        return self._records[-1] if self._records else None


class FakeService:
    def __init__(self, history):
        self.orientation_history = tuple(history)
        self.latest_snapshot = self.orientation_history[-1]
        self.stream = SimpleNamespace(
            history=FakeRawHistory(self.orientation_history)
        )


def make_workflow(angle_function=None, omit_interval=None):
    now = time.monotonic()
    frame_timestamp = now - 2.0
    half = ImuAlignmentWorkflow.STATIONARY_WINDOW_HALF_WIDTH_S
    start = frame_timestamp - half
    end = frame_timestamp + half
    history = []
    t = start - 0.03
    while t <= now:
        if omit_interval is None or not (omit_interval[0] <= t <= omit_interval[1]):
            angle = 0.0 if angle_function is None else angle_function(t, start, end)
            half_angle = math.radians(angle) / 2.0
            q = (math.cos(half_angle), 0.0, 0.0, math.sin(half_angle))
            history.append(SimpleNamespace(
                received_at_monotonic=t,
                device_time_us=int(t * 1_000_000),
                quaternion=q,
                continuity_id=7,
                attitude=SimpleNamespace(reference_initialized=True),
            ))
        t += 0.01
    workflow = object.__new__(ImuAlignmentWorkflow)
    workflow.service = FakeService(history)
    metadata = SimpleNamespace(
        timestamp_quality="callback",
        timestamp_source="directshow_sample_callback_qpc",
        clock_sync_verified=True,
        exposure_midpoint_verified=False,
    )
    return workflow, frame_timestamp, metadata


def test_stationary_callback_window_is_accepted_but_not_exposure_timing():
    workflow, timestamp, metadata = make_workflow()
    evidence = workflow._stationary_capture_evidence(timestamp, metadata)
    assert evidence is not None
    assert evidence["method"] == "stationary_imu_window"
    assert evidence["exposure_time_established"] is False
    assert evidence["timestamp_quality"] == "callback"
    assert evidence["window_duration_s"] == pytest.approx(1.5)


def test_stationary_callback_window_rejects_actual_scope_motion():
    workflow, timestamp, metadata = make_workflow(
        lambda t, start, end: 2.0 * (t - start) / (end - start)
    )
    assert workflow._stationary_capture_evidence(timestamp, metadata) is None


def test_stationary_callback_window_rejects_sample_gap():
    workflow, timestamp, metadata = make_workflow()
    # Rebuild with a gap inside the tested window.
    half = workflow.STATIONARY_WINDOW_HALF_WIDTH_S
    start = timestamp - half
    workflow, timestamp, metadata = make_workflow(
        omit_interval=(start + 0.30, start + 0.42)
    )
    assert workflow._stationary_capture_evidence(timestamp, metadata) is None


def test_stationary_callback_window_requires_verified_clock_mapping():
    workflow, timestamp, metadata = make_workflow()
    metadata.clock_sync_verified = False
    assert workflow._stationary_capture_evidence(timestamp, metadata) is None


def test_stationary_callback_window_rejects_non_callback_source():
    workflow, timestamp, metadata = make_workflow()
    metadata.timestamp_source = "unknown"
    assert workflow._stationary_capture_evidence(timestamp, metadata) is None
