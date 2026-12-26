
import time
from types import SimpleNamespace

import pytest

from evf.imu.alignment_workflow import ImuAlignmentWorkflow


class FakeHistory:
    def __init__(self, records):
        self._records = tuple(records)

    def snapshot(self):
        return self._records

    def latest(self):
        return self._records[-1] if self._records else None


class FakeService:
    def __init__(self, records, orientations):
        self.stream = SimpleNamespace(history=FakeHistory(records))
        self.orientation_history = tuple(orientations)
        self.latest_snapshot = orientations[-1] if orientations else None


def make_case(remove_gap=False):
    now = time.monotonic()
    host_base = now - 4.0

    records = []
    orientations = []

    device_times = list(range(1_000_000, 4_000_001, 10_000))

    if remove_gap:
        device_times = [
            value for value in device_times
            if not (2_400_000 < value < 2_600_000)
        ]

    for index, device_us in enumerate(device_times):
        # Simulate host serial-read batching and variable receipt latency.
        # Device sample timing remains exactly 10 ms.
        jitter = 0.0 if index % 5 == 0 or index == len(device_times) - 1 else 0.080
        received = host_base + device_us / 1_000_000.0 + jitter

        records.append(
            SimpleNamespace(
                batch_id=index,
                device_time_us=device_us,
                received_at_monotonic=received,
            )
        )

        orientations.append(
            SimpleNamespace(
                device_time_us=device_us,
                received_at_monotonic=received,
                quaternion=(1.0, 0.0, 0.0, 0.0),
                continuity_id=1,
                attitude=SimpleNamespace(reference_initialized=True),
            )
        )

    service = FakeService(records, orientations)
    workflow = ImuAlignmentWorkflow(service)

    frame_timestamp = host_base + 2.5

    metadata = SimpleNamespace(
        timestamp_quality="callback",
        timestamp_source="directshow_sample_callback_qpc",
        clock_sync_verified=True,
        exposure_midpoint_verified=False,
    )

    return workflow, frame_timestamp, metadata


def test_stationary_capture_uses_device_time_despite_host_batch_jitter():
    workflow, timestamp, metadata = make_case()

    evidence = workflow._stationary_capture_evidence(
        timestamp, metadata
    )

    assert evidence is not None, workflow._last_stationary_rejection
    assert evidence["sample_timebase"] == "arduino_device_time_us"
    assert evidence["maximum_sample_gap_s"] == pytest.approx(0.010)
    assert evidence["clock_mapping_offset_span_s"] == pytest.approx(0.080)
    assert evidence["exposure_time_established"] is False
    assert evidence["sample_count"] >= 80


def test_stationary_capture_rejects_real_device_time_gap():
    workflow, timestamp, metadata = make_case(remove_gap=True)

    evidence = workflow._stationary_capture_evidence(
        timestamp, metadata
    )

    assert evidence is None
    assert (
        "Arduino IMU sample gap too large"
        in workflow._last_stationary_rejection
    )


def test_stationary_capture_rejects_unverified_callback_clock():
    workflow, timestamp, metadata = make_case()
    metadata.clock_sync_verified = False

    evidence = workflow._stationary_capture_evidence(
        timestamp, metadata
    )

    assert evidence is None
    assert "timing provenance" in workflow._last_stationary_rejection

