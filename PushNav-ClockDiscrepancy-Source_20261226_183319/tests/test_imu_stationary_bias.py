"""Tests for conservative stationary gyro-bias adaptation."""

import pytest

from evf.imu.calibration import Calibration
from evf.imu.estimator import RelativeAttitudeEstimator
from evf.imu.protocol import RawSample


def make_sample(timestamp_us, gyro_counts=(0, 0, 0), accel_counts=(0, 0, 16384)):
    return RawSample(
        1, timestamp_us,
        accel_counts[0], accel_counts[1], accel_counts[2],
        gyro_counts[0], gyro_counts[1], gyro_counts[2],
        0,
    )


def make_estimator():
    calibration = Calibration(
        gyro_bias_dps=(0.0, 0.0, 0.0),
        accel_mean_g=(0.0, 0.0, 1.0),
        gyro_noise_dps=(0.0, 0.0, 0.0),
        sample_count=500,
    )
    return RelativeAttitudeEstimator(
        calibration, stationary_bias_tracking_enabled=True
    )


def test_stationary_window_learns_small_residual_bias_and_limits_yaw_drift():
    estimator = make_estimator()
    # 3 LSB at 131 LSB/(degree/second) is about 0.0229 degree/second.
    for index in range(3001):
        timestamp = 1_000_000 + index * 10_000
        estimator.update(
            make_sample(timestamp, gyro_counts=(0, 0, 3)),
            device_time_us=timestamp,
        )

    assert estimator.stationary_bias_tracking is True
    assert estimator.gyro_bias_estimate_dps[2] == pytest.approx(3 / 131.0, abs=0.001)
    # Without adaptation, the residual would produce about 0.69 deg over 30 s.
    assert abs(estimator.attitude.yaw_relative_deg) < 0.15
    assert estimator.attitude.stationary_bias_tracking is True


def test_stationary_bias_tracker_does_not_learn_during_clear_rotation():
    estimator = make_estimator()
    # About 0.5 degree/second around Z is clearly outside the stillness gate.
    for index in range(501):
        timestamp = 1_000_000 + index * 10_000
        estimator.update(
            make_sample(timestamp, gyro_counts=(0, 0, 66)),
            device_time_us=timestamp,
        )

    assert estimator.stationary_bias_tracking is False
    assert estimator.gyro_bias_estimate_dps == pytest.approx((0.0, 0.0, 0.0))
    assert abs(estimator.attitude.yaw_relative_deg) > 1.0


def test_long_timestamp_gap_clears_stationary_window():
    estimator = make_estimator()
    for index in range(201):
        timestamp = 1_000_000 + index * 10_000
        estimator.update(make_sample(timestamp), device_time_us=timestamp)

    assert estimator.stationary_bias_tracking is True
    before = estimator.gyro_bias_estimate_dps
    estimator.update(make_sample(4_000_000), device_time_us=4_000_000)

    assert estimator.stationary_bias_tracking is False
    assert estimator.gyro_bias_estimate_dps == before


def test_new_calibration_replaces_online_bias_estimate():
    estimator = make_estimator()
    for index in range(301):
        timestamp = 1_000_000 + index * 10_000
        estimator.update(
            make_sample(timestamp, gyro_counts=(0, 0, 3)),
            device_time_us=timestamp,
        )

    new_calibration = Calibration(
        gyro_bias_dps=(0.01, -0.02, 0.03),
        accel_mean_g=(0.0, 0.0, 1.0),
        gyro_noise_dps=(0.01, 0.01, 0.01),
        sample_count=500,
    )
    estimator.cal = new_calibration
    estimator.update(make_sample(5_000_000), device_time_us=5_000_000)

    assert estimator.gyro_bias_estimate_dps == pytest.approx(
        new_calibration.gyro_bias_dps
    )
    assert estimator.stationary_bias_tracking is False


def test_stationary_bias_tracking_is_opt_in_for_direct_estimator_users():
    calibration = Calibration(
        gyro_bias_dps=(0.0, 0.0, 0.0),
        accel_mean_g=(0.0, 0.0, 1.0),
        gyro_noise_dps=(0.0, 0.0, 0.0),
        sample_count=500,
    )
    estimator = RelativeAttitudeEstimator(calibration)
    for index in range(301):
        timestamp = 1_000_000 + index * 10_000
        estimator.update(
            make_sample(timestamp, gyro_counts=(0, 0, 3)),
            device_time_us=timestamp,
        )
    assert estimator.stationary_bias_tracking is False
    assert estimator.gyro_bias_estimate_dps == pytest.approx((0.0, 0.0, 0.0))
