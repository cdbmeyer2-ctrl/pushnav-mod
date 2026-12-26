import math

from evf.imu.iphone_motion import IPhoneMotionService


def _orientation(t_ns, q=(1.0, 0.0, 0.0, 0.0)):
    return {
        "name": "orientation",
        "time": t_ns,
        "values": {
            "qw": q[0], "qx": q[1], "qy": q[2], "qz": q[3],
            "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
        },
    }


def test_sensor_logger_flat_payload_and_clock_mapping(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 500.0
    payload = {"payload": [
        _orientation(int((wall + i * 0.01) * 1e9))
        for i in range(100)
    ]}
    assert service.ingest_payload(payload, wall, mono) == 100
    snap = service.latest_snapshot
    assert snap is not None
    assert snap.device_time_us == int((mono + 0.99) * 1e6)
    assert snap.continuity_id == 0
    assert abs(math.sqrt(sum(v*v for v in snap.quaternion)) - 1.0) < 1e-6
    assert 98.0 <= service.status()["sample_rate_hz"] <= 102.0


def test_timestamp_interpolation_and_gap_epoch(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    wall = 1_797_906_775.0
    mono = 1000.0
    payload = {"payload": [
        _orientation(int((wall + 0.000) * 1e9)),
        _orientation(int((wall + 0.010) * 1e9)),
        _orientation(int((wall + 0.020) * 1e9)),
    ]}
    service.ingest_payload(payload, wall, mono)
    result = service.orientation_at_host_time(mono + 0.015)
    assert result is not None
    assert result[0] == int((mono + 0.015) * 1e6)

    service.ingest_payload(
        {"payload": [_orientation(int((wall + 0.600) * 1e9))]},
        wall, mono,
    )
    assert service.latest_snapshot.continuity_id == 1
    assert service.orientation_at_host_time(mono + 0.300) is None


def test_authenticated_receiver_token_and_rotation_transform(tmp_path):
    service = IPhoneMotionService(tmp_path)
    service.start()
    assert service.authenticate(service.push_token)
    assert not service.authenticate("wrong-token")

    # A 90-degree rotation about +Z: identity phone attitude becomes the
    # same fixed transform after conversion into telescope axes.
    rot_z_90 = (
        (0.0, -1.0, 0.0),
        (1.0,  0.0, 0.0),
        (0.0,  0.0, 1.0),
    )
    service.set_orientation_transform(rot_z_90)
    wall, mono = 1_797_906_775.0, 2000.0
    service.ingest_payload(
        {"payload": [_orientation(int(wall * 1e9))]}, wall, mono
    )
    q = service.latest_snapshot.quaternion
    assert abs(q[0] - math.sqrt(0.5)) < 1e-6
    assert abs(q[3] - math.sqrt(0.5)) < 1e-6
    assert service.sensor_mapping_verified
