import math
import time
from pathlib import Path

from evf.imu.iphone_motion import IPhoneMotionService


def test_four_timestamp_clock_offset_and_uncertainty(tmp_path):
    service = IPhoneMotionService(tmp_path)
    # Phone clock is 120 seconds behind host monotonic in this synthetic case.
    result = service.complete_clock_sync(
        client_send_s=1000.000,
        host_receive_s=1120.010,
        host_send_s=1120.012,
        client_receive_s=1000.022,
        clock_domain="uptime",
    )
    assert math.isclose(result["offset_s"], 120.0, abs_tol=1e-9)
    assert math.isclose(result["round_trip_s"], 0.020, abs_tol=1e-9)
    assert result["uncertainty_s"] <= 0.013


def test_best_low_rtt_clock_sample_is_retained(tmp_path):
    service = IPhoneMotionService(tmp_path)
    slow = service.complete_clock_sync(
        client_send_s=10.0, host_receive_s=20.040, host_send_s=20.041,
        client_receive_s=10.081, clock_domain="uptime")
    fast = service.complete_clock_sync(
        client_send_s=11.0, host_receive_s=21.010, host_send_s=21.011,
        client_receive_s=11.021, clock_domain="uptime")
    assert fast["uncertainty_s"] < slow["uncertainty_s"]
    assert fast["sample_count"] == 2


def test_native_coremotion_samples_map_into_host_monotonic(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    now = time.monotonic()
    service.complete_clock_sync(
        client_send_s=now - 100.0, host_receive_s=now + 0.002, host_send_s=now + 0.003,
        client_receive_s=now - 99.993, clock_domain="uptime")
    body = {"source": "pushnav_coremotion_v1", "samples": [
        {"uptime_s": now - 99.900, "quaternion": {"w": 1, "x": 0, "y": 0, "z": 0},
         "roll": 0, "pitch": 0, "yaw": 0,
         "user_acceleration_g": {"x": 0, "y": 0, "z": 0},
         "rotation_rate_dps": {"x": 0, "y": 0, "z": 0}},
        {"uptime_s": now - 99.890, "quaternion": {"w": 1, "x": 0, "y": 0, "z": 0},
         "roll": 0, "pitch": 0, "yaw": 0,
         "user_acceleration_g": {"x": 0, "y": 0, "z": 0},
         "rotation_rate_dps": {"x": 0, "y": 0, "z": 0}},
    ]}
    assert service.ingest_native_payload(body, received_monotonic=now + 0.2) == 2
    assert service.orientation_at_host_time(now + 0.105) is not None


def test_native_stream_rejected_without_clock_sync(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    body = {"source": "pushnav_coremotion_v1", "samples": [
        {"uptime_s": 100.1, "quaternion": {"w": 1, "x": 0, "y": 0, "z": 0}}
    ]}
    try:
        service.ingest_native_payload(body)
    except ValueError as exc:
        assert "synchronized timestamp" in str(exc)
    else:
        raise AssertionError("native data must not be accepted before clock sync")


def test_clock_sync_rejects_invalid_round_trip(tmp_path):
    service = IPhoneMotionService(tmp_path)
    try:
        service.complete_clock_sync(
            client_send_s=10, host_receive_s=20, host_send_s=20.1,
            client_receive_s=10.05, clock_domain="uptime")
    except ValueError as exc:
        assert "round-trip" in str(exc)
    else:
        raise AssertionError("negative network delay must be rejected")


def test_sensor_logger_unix_timestamps_use_clock_handshake(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    phone_wall = time.time()
    host_mono = time.monotonic()
    service.complete_clock_sync(
        client_send_s=phone_wall,
        host_receive_s=host_mono + 0.002,
        host_send_s=host_mono + 0.003,
        client_receive_s=phone_wall + 0.007,
        clock_domain="unix",
    )
    event_ns = int((phone_wall - 0.100) * 1_000_000_000)
    payload = {"payload": [{
        "name": "orientation", "time": event_ns,
        "values": {"qw": 1, "qx": 0, "qy": 0, "qz": 0,
                   "roll": 0, "pitch": 0, "yaw": 0},
    }]}
    assert service.ingest_payload(
        payload, received_wall_time=phone_wall,
        received_monotonic=host_mono) == 1
    snapshot = service.latest_snapshot
    assert abs(snapshot.event_time_monotonic - (host_mono - 0.101)) < 0.005


def test_clock_mapping_rejects_uncertainty_above_ten_ms(tmp_path):
    service = IPhoneMotionService(tmp_path)
    now = time.monotonic()
    service.complete_clock_sync(
        client_send_s=now - 50.0,
        host_receive_s=now + 0.010,
        host_send_s=now + 0.011,
        client_receive_s=now - 49.970,
        clock_domain="uptime",
    )
    assert service.clock_status()["uncertainty_s"] > 0.010
    assert service._phone_time_to_host_monotonic(now - 49.9, "uptime") is None
