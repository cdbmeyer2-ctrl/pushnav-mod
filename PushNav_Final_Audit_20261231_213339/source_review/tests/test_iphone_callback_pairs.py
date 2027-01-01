import math
import threading
import time
from types import SimpleNamespace

from evf.imu.alignment_workflow import ImuAlignmentWorkflow


class FakeIPhoneService:
    """Small timestamped phone-history stand-in; deliberately has no stream."""

    stream = None
    is_iphone_motion_source = True

    def __init__(self, frame_timestamp, *, excursion_deg=0.0, end_gap_s=0.0):
        self.rows = []
        start = frame_timestamp - 0.75
        count = 151
        for index in range(count):
            event_time = start + index * 0.01
            if event_time > frame_timestamp + 0.75 - end_gap_s:
                break
            angle = math.radians(excursion_deg) * index / max(1, count - 1)
            quaternion = (
                math.cos(angle / 2.0),
                0.0,
                math.sin(angle / 2.0),
                0.0,
            )
            self.rows.append(SimpleNamespace(
                event_time_monotonic=event_time,
                received_at_monotonic=event_time,
                quaternion=quaternion,
                continuity_id=7,
            ))

    @property
    def orientation_history(self):
        return tuple(self.rows)

    def orientation_at_host_time(self, host_time, max_gap_us=30_000):
        if not self.rows:
            return None
        times = [row.event_time_monotonic for row in self.rows]
        before = max((value for value in times if value <= host_time), default=None)
        after = min((value for value in times if value >= host_time), default=None)
        if before is None or after is None or (after - before) * 1e6 > max_gap_us:
            return None
        return round(host_time * 1e6), (1.0, 0.0, 0.0, 0.0)


METADATA = SimpleNamespace(
    timestamp_quality="callback",
    timestamp_source="directshow_sample_callback_qpc",
    clock_sync_verified=True,
    exposure_midpoint_verified=False,
    evidence_origin="physical",
    timing_uncertainty_s=None,
)


def test_iphone_callback_pair_uses_phone_history_without_arduino_stream():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time)
    workflow = ImuAlignmentWorkflow(service)
    pointing = SimpleNamespace(ra_j2000=125.0, dec_j2000=22.0, roll=4.0)

    status = workflow.capture_camera_pair(pointing, frame_time, 10, METADATA)

    assert status["camera_pair_count"] == 1
    assert status["stationary_camera_pair_count"] == 1
    assert workflow._camera_pairs[0].stationary_evidence["sample_timebase"] == (
        "iphone_event_host_monotonic"
    )


def test_iphone_callback_pair_rejects_motion_during_stationary_window():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, excursion_deg=2.0)
    workflow = ImuAlignmentWorkflow(service)

    evidence = workflow._stationary_capture_evidence(frame_time, METADATA)

    assert evidence is None
    assert "moved during" in workflow._last_stationary_rejection


def test_iphone_callback_pair_rejects_history_that_does_not_cover_callback():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, end_gap_s=0.6)
    workflow = ImuAlignmentWorkflow(service)

    evidence = workflow._stationary_capture_evidence(frame_time, METADATA)

    assert evidence is None
    assert "event stream ends" in workflow._last_stationary_rejection


def test_iphone_callback_pair_rejects_unqualified_camera_metadata():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time)
    workflow = ImuAlignmentWorkflow(service)
    bad_metadata = SimpleNamespace(**{
        **METADATA.__dict__,
        "clock_sync_verified": False,
    })

    evidence = workflow._stationary_capture_evidence(frame_time, bad_metadata)

    assert evidence is None
    assert "provenance is not qualified" in workflow._last_stationary_rejection


def test_iphone_snapshot_separates_event_time_from_http_receive_time(tmp_path):
    import time

    from evf.imu.iphone_motion import IPhoneMotionService

    service = IPhoneMotionService(tmp_path)
    service.start()
    received_wall = time.time()
    received_mono = time.monotonic()
    event_wall = received_wall - 0.12
    payload = {
        "payload": [{
            "name": "orientation",
            "time": int(event_wall * 1_000_000_000),
            "values": {
                "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            },
        }]
    }

    assert service.ingest_payload(
        payload,
        received_wall_time=received_wall,
        received_monotonic=received_mono,
    ) == 1
    snapshot = service.latest_snapshot

    assert snapshot is not None
    assert abs(snapshot.event_time_monotonic - (received_mono - 0.12)) < 0.002
    assert snapshot.received_at_monotonic == snapshot.event_time_monotonic
    assert snapshot.http_received_at_monotonic == received_mono



def test_iphone_callback_pair_retry_is_nonblocking_and_accepts_late_samples():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, end_gap_s=0.45)
    complete_service = FakeIPhoneService(frame_time)
    workflow = ImuAlignmentWorkflow(service)
    pointing = SimpleNamespace(ra_j2000=125.0, dec_j2000=22.0, roll=4.0)
    completed = threading.Event()

    started = time.monotonic()
    try:
        workflow.capture_camera_pair(pointing, frame_time, 41, METADATA)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete future window should initially reject")

    def add_late_samples():
        time.sleep(0.08)
        service.rows = list(complete_service.rows)

    producer = threading.Thread(target=add_late_samples, daemon=True)
    producer.start()
    scheduled = workflow.schedule_camera_pair_retry(
        pointing, frame_time, 41, METADATA,
        on_success=completed.set,
    )
    elapsed = time.monotonic() - started

    assert scheduled is True
    assert elapsed < 0.10, "retry scheduling must not block the camera callback"
    assert completed.wait(1.0), "late samples should allow the deferred pair to qualify"
    producer.join(timeout=0.5)
    assert workflow.status()["camera_pair_count"] == 1
    assert workflow.status()["camera_pair_retry_pending_count"] == 0


def test_iphone_callback_pair_retry_does_not_retry_motion_rejection():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, excursion_deg=2.0)
    workflow = ImuAlignmentWorkflow(service)

    evidence = workflow._stationary_capture_evidence(frame_time, METADATA)

    assert evidence is None
    assert "moved during" in workflow._last_stationary_rejection
    assert workflow.schedule_camera_pair_retry(
        SimpleNamespace(ra_j2000=125.0, dec_j2000=22.0, roll=4.0),
        frame_time, 42, METADATA,
    ) is False
    assert workflow.status()["camera_pair_retry_pending_count"] == 0


def test_iphone_callback_pair_retry_expires_and_clears_pending_state():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, end_gap_s=0.60)
    workflow = ImuAlignmentWorkflow(service)
    workflow.CAMERA_PAIR_RETRY_TIMEOUT_S = 0.08
    workflow.CAMERA_PAIR_RETRY_POLL_INTERVAL_S = 0.01
    pointing = SimpleNamespace(ra_j2000=125.0, dec_j2000=22.0, roll=4.0)

    try:
        workflow.capture_camera_pair(pointing, frame_time, 43, METADATA)
    except ValueError:
        pass

    assert workflow.schedule_camera_pair_retry(pointing, frame_time, 43, METADATA)
    deadline = time.monotonic() + 1.0
    while workflow.status()["camera_pair_retry_pending_count"] and time.monotonic() < deadline:
        time.sleep(0.01)

    status = workflow.status()
    assert status["camera_pair_retry_pending_count"] == 0
    assert status["camera_pair_count"] == 0
    assert "retry expired" in status["last_camera_pair_rejection"].lower()


def test_iphone_callback_pair_retry_is_deduplicated_by_frame_id():
    frame_time = time.monotonic() - 0.2
    service = FakeIPhoneService(frame_time, end_gap_s=0.60)
    workflow = ImuAlignmentWorkflow(service)
    workflow.CAMERA_PAIR_RETRY_TIMEOUT_S = 0.15
    pointing = SimpleNamespace(ra_j2000=125.0, dec_j2000=22.0, roll=4.0)

    try:
        workflow.capture_camera_pair(pointing, frame_time, 44, METADATA)
    except ValueError:
        pass

    assert workflow.schedule_camera_pair_retry(pointing, frame_time, 44, METADATA)
    assert not workflow.schedule_camera_pair_retry(pointing, frame_time, 44, METADATA)
    workflow.stop_camera_pair_retries(timeout=0.5)
    assert workflow.status()["camera_pair_retry_pending_count"] == 0
