import json
import math
import socket
import time
from datetime import datetime

import pytest

from evf.imu.iphone_motion import IPhoneMotionService
from evf.imu.sensorlog_udp import SensorLogJsonReassembler, SensorLogUDPReceiver


def sensorlog_record(
    *,
    uptime=100.0,
    logging_epoch=None,
    quaternion=(1.0, 0.0, 0.0, 0.0),
    sample=1,
):
    wall_text = (
        datetime.fromtimestamp(logging_epoch).strftime("%Y-%m-%d %H:%M:%S.%f")
        if logging_epoch is not None else "not-a-timestamp"
    )
    w, x, y, z = quaternion
    return {
        "deviceID": "my_iOS_device",
        "loggingSample": sample,
        "loggingTime": wall_text,
        "motionTimestamp_sinceReboot": str(uptime),
        "motionAttitudeReferenceFrame": "XArbitraryCorrectedZVertical",
        "motionQuaternionW": str(w),
        "motionQuaternionX": str(x),
        "motionQuaternionY": str(y),
        "motionQuaternionZ": str(z),
        "motionRoll": "0.0",
        "motionPitch": "0.0",
        "motionYaw": "0.0",
        "motionRotationRateX": "0.0",
        "motionRotationRateY": "0.0",
        "motionRotationRateZ": "0.0",
        "motionUserAccelerationX": "0.01",
        "motionUserAccelerationY": "-0.02",
        "motionUserAccelerationZ": "0.03",
    }


def test_reassembler_joins_three_udp_fragments_without_emitting_partial_json():
    record = sensorlog_record(logging_epoch=1_797_906_775.125)
    encoded = json.dumps(record, separators=(",", ":")).encode("utf-8")
    first, second, third = encoded[:83], encoded[83:241], encoded[241:]
    parser = SensorLogJsonReassembler()
    peer = ("172.20.10.1", 57536)

    assert parser.feed(peer, first, now=1.0) == []
    assert parser.feed(peer, second, now=1.01) == []
    assert parser.feed(peer, third, now=1.02) == [record]


def test_reassembler_emits_multiple_records_in_one_datagram():
    first = sensorlog_record(uptime=100.0, sample=1)
    second = sensorlog_record(uptime=100.01, sample=2)
    parser = SensorLogJsonReassembler()
    packet = (
        json.dumps(first, separators=(",", ":"))
        + json.dumps(second, separators=(",", ":"))
    ).encode("utf-8")

    assert parser.feed(("127.0.0.1", 9000), packet, now=2.0) == [first, second]


def test_reassembler_discards_expired_partial_record_and_recovers():
    record = sensorlog_record(sample=9)
    encoded = json.dumps(record).encode("utf-8")
    parser = SensorLogJsonReassembler(fragment_timeout_s=0.2)
    peer = ("127.0.0.1", 9001)

    assert parser.feed(peer, encoded[:40], now=1.0) == []
    assert parser.expire(now=1.3) == 1
    assert parser.feed(peer, encoded, now=1.31) == [record]
    assert parser.expired_fragments == 1


def test_reassembler_ignores_tail_fragment_when_listener_starts_mid_record():
    parser = SensorLogJsonReassembler()
    peer = ("172.20.10.1", 57536)
    assert parser.feed(peer, b'eld":"partial"}', now=1.0) == []
    record = sensorlog_record(sample=10)
    assert parser.feed(peer, json.dumps(record).encode(), now=1.01) == [record]


def test_sensorlog_record_ingest_maps_logging_time_to_host_monotonic(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall_receive = 1_797_906_776.0
    monotonic_receive = 500.0
    event_wall = wall_receive - 0.010
    record = sensorlog_record(
        uptime=123.456,
        logging_epoch=event_wall,
        quaternion=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    )

    assert service.ingest_sensorlog_record(
        record,
        received_wall_time=wall_receive,
        received_monotonic=monotonic_receive,
    ) == 1
    snapshot = service.latest_snapshot
    assert snapshot is not None
    assert snapshot.device_time_us == pytest.approx(500_000_000, abs=2_000)
    assert math.sqrt(sum(value * value for value in snapshot.quaternion)) == pytest.approx(1.0)
    assert snapshot.raw_sample.accel_g == pytest.approx((0.01, -0.02, 0.03))
    assert snapshot.raw_sample.gyro_dps == pytest.approx((0.0, 0.0, 0.0))
    status = service.status()
    assert status["transport"] == "SensorLog UDP"
    assert status["timestamp_source"] == "SensorLog uptime + per-session host-monotonic offset (estimated)"
    assert status["sensorlog_records"] == 1
    service.stop()


def test_sensorlog_restart_recalculates_clock_offset_for_each_session(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()

    wall1 = 1_797_906_775.0
    mono1 = 500.0
    service.ingest_sensorlog_record(
        sensorlog_record(
            uptime=123.456,
            logging_epoch=wall1 + 8 * 3600,
            sample=1,
        ),
        received_wall_time=wall1,
        received_monotonic=mono1,
    )
    first_offset = service.status()["sensorlog_phone_to_host_offset_s"]
    first_event = service.latest_snapshot.device_time_us
    assert first_event == pytest.approx(500_000_000, abs=2_000)
    assert first_offset is not None

    service.stop()
    service.start()

    # A restarted service must not retain its previous event history or offset.
    assert service.latest_snapshot is None
    assert service.status()["sensorlog_phone_to_host_offset_s"] is None

    wall2 = wall1 + 100.0
    mono2 = 600.0
    uptime2 = 75.0
    logging_epoch2 = wall2 - 8 * 3600
    service.ingest_sensorlog_record(
        sensorlog_record(
            uptime=uptime2,
            logging_epoch=logging_epoch2,
            sample=2,
        ),
        received_wall_time=wall2,
        received_monotonic=mono2,
    )

    second_offset = service.status()["sensorlog_phone_to_host_offset_s"]
    second_event = service.latest_snapshot.device_time_us

    expected_second_offset = mono2 - uptime2
    assert second_offset == pytest.approx(expected_second_offset, abs=0.002)
    assert second_offset != pytest.approx(first_offset, abs=0.1)
    assert second_event == pytest.approx(600_000_000, abs=2_000)

    # First sample of each PushNav session is aligned to its host receive time,
    # irrespective of an eight-hour iPhone/Windows wall-clock discrepancy.
    assert second_event == int(round(mono2 * 1_000_000))
    assert service.status()["timestamp_source"] == (
        "SensorLog uptime + per-session host-monotonic offset (estimated)"
    )
    service.stop()


def test_sensorlog_uptime_fallback_is_explicitly_marked_estimated(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    first = sensorlog_record(uptime=20.0, sample=1)
    first.pop("loggingTime")
    second = sensorlog_record(uptime=20.01, sample=2)
    second.pop("loggingTime")

    assert service.ingest_sensorlog_record(
        first, received_wall_time=1_797_906_775.0, received_monotonic=700.0
    ) == 1
    assert service.ingest_sensorlog_record(
        second, received_wall_time=1_797_906_775.01, received_monotonic=700.01
    ) == 1
    status = service.status()
    assert "estimated" in status["timestamp_source"]
    assert status["timestamp_uncertainty_s"] is None
    assert status["orientation_samples"] == 2
    service.stop()


def test_sensorlog_rejects_invalid_or_missing_quaternion_without_publishing(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    record = sensorlog_record()
    record["motionQuaternionW"] = "0"
    record["motionQuaternionX"] = "0"
    record["motionQuaternionY"] = "0"
    record["motionQuaternionZ"] = "0"

    with pytest.raises(ValueError, match="invalid orientation quaternion"):
        service.ingest_sensorlog_record(record, received_monotonic=1.0)
    assert service.latest_snapshot is None
    service.stop()


def test_sensorlog_gap_preserves_phone_frame_but_does_not_interpolate_missing_interval(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    base_wall = 1_797_906_775.0
    base_mono = 800.0
    for i, uptime in enumerate((50.0, 50.01)):
        service.ingest_sensorlog_record(
            sensorlog_record(
                uptime=uptime,
                logging_epoch=base_wall + i * 0.01,
                sample=i,
            ),
            received_wall_time=base_wall + i * 0.01,
            received_monotonic=base_mono + i * 0.01,
        )
    previous_epoch = service.latest_snapshot.continuity_id
    service.ingest_sensorlog_record(
        sensorlog_record(
            uptime=50.50,
            logging_epoch=base_wall + 0.50,
            sample=3,
        ),
        received_wall_time=base_wall + 0.50,
        received_monotonic=base_mono + 0.50,
    )
    assert service.latest_snapshot.continuity_id == previous_epoch
    assert service.status()["sensorlog_gap_count"] == 1
    assert service.status()["sensorlog_last_gap_s"] == pytest.approx(0.49)
    # A frame timestamp inside the packet-loss interval is not interpolated.
    assert service.orientation_at_host_time(base_mono + 0.25) is None
    service.stop()



def test_sensorlog_out_of_order_record_is_dropped_without_rebooting_phone_frame(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 950.0
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=150.0, logging_epoch=wall, sample=1),
        received_wall_time=wall,
        received_monotonic=mono,
    )
    epoch = service.latest_snapshot.continuity_id

    accepted = service.ingest_sensorlog_record(
        sensorlog_record(uptime=149.99, logging_epoch=wall + 0.01, sample=2),
        received_wall_time=wall + 0.01,
        received_monotonic=mono + 0.01,
    )

    assert accepted == 0
    assert service.latest_snapshot.continuity_id == epoch
    assert service.status()["sensorlog_out_of_order_count"] == 1
    service.stop()

def test_sensorlog_device_reboot_starts_a_new_continuity_epoch(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 900.0
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=100.0, logging_epoch=wall, sample=1),
        received_wall_time=wall,
        received_monotonic=mono,
    )
    first_epoch = service.latest_snapshot.continuity_id
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=2.0, logging_epoch=wall + 0.1, sample=2),
        received_wall_time=wall + 0.1,
        received_monotonic=mono + 0.1,
    )
    assert service.latest_snapshot.continuity_id == first_epoch + 1
    service.stop()


def test_sensorlog_attitude_reference_frame_change_starts_a_new_epoch(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 1000.0
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=200.0, logging_epoch=wall, sample=1),
        received_wall_time=wall,
        received_monotonic=mono,
    )
    first_epoch = service.latest_snapshot.continuity_id
    changed = sensorlog_record(uptime=200.01, logging_epoch=wall + 0.01, sample=2)
    changed["motionAttitudeReferenceFrame"] = "XTrueNorthZVertical"
    service.ingest_sensorlog_record(
        changed,
        received_wall_time=wall + 0.01,
        received_monotonic=mono + 0.01,
    )
    assert service.latest_snapshot.continuity_id == first_epoch + 1
    assert len(service.orientation_history) == 1
    service.stop()



def test_sensorlog_udp_status_marks_stale_and_recovers_on_next_sample(tmp_path, monkeypatch):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 1200.0
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=75.0, logging_epoch=wall, sample=1),
        received_wall_time=wall,
        received_monotonic=mono,
    )

    # Exactly 750 ms old remains connected and current.
    monkeypatch.setattr("evf.imu.iphone_motion.time.monotonic", lambda: mono + 0.75)
    boundary = service.status()
    assert boundary["connected"] is True
    assert boundary["data_degraded"] is False

    # 751 ms old is stale.
    monkeypatch.setattr("evf.imu.iphone_motion.time.monotonic", lambda: mono + 0.751)
    stale = service.status()
    assert stale["connected"] is False
    assert stale["data_degraded"] is True
    assert stale["degraded_reason"]

    # A new sample restores the live status.
    service.ingest_sensorlog_record(
        sensorlog_record(uptime=75.751, logging_epoch=wall + 0.751, sample=2),
        received_wall_time=wall + 0.751,
        received_monotonic=mono + 0.751,
    )
    monkeypatch.setattr("evf.imu.iphone_motion.time.monotonic", lambda: mono + 0.751)
    recovered = service.status()
    assert recovered["connected"] is True
    assert recovered["data_degraded"] is False
    service.stop()

def test_udp_receiver_reassembles_real_loopback_datagrams(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    receiver = SensorLogUDPReceiver(service, host="127.0.0.1", port=0)
    assert receiver.start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        record = sensorlog_record(uptime=300.0, sample=77)
        encoded = json.dumps(record, separators=(",", ":")).encode()
        for chunk in (encoded[:111], encoded[111:257], encoded[257:]):
            sender.sendto(chunk, ("127.0.0.1", receiver.port))
        deadline = time.monotonic() + 2.0
        while service.latest_snapshot is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.latest_snapshot is not None
        status = receiver.status()
        assert status["listening"] is True
        assert status["datagrams_received"] == 3
        assert status["records_reassembled"] == 1
        assert status["records_accepted"] == 1
    finally:
        sender.close()
        receiver.stop()
        service.stop()
