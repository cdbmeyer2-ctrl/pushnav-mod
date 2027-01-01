"""SensorLog timestamp mapping diagnostic regression tests."""

import pytest

from evf.imu.iphone_motion import _sensorlog_timebase_diagnostics


def test_precise_logging_time_preserves_original_mapping_formula():
    values = _sensorlog_timebase_diagnostics(
        uptime_s=100.0,
        logging_epoch=1_700_000_000.0,
        received_wall_time=1_700_000_003.884,
        received_monotonic=503.884,
        precision=3,
    )

    assert values["uptime_arrival_offset_s"] == pytest.approx(403.884)
    assert values["logging_epoch_candidate_offset_s"] == pytest.approx(400.0)
    assert values["logging_to_receive_lag_s"] == pytest.approx(3.884)
    assert values["logging_time_resolution_s"] == pytest.approx(0.0005)


def test_missing_logging_time_uses_uptime_arrival_estimate():
    values = _sensorlog_timebase_diagnostics(
        uptime_s=100.0,
        logging_epoch=None,
        received_wall_time=1_700_000_000.0,
        received_monotonic=500.025,
        precision=None,
    )

    assert values["uptime_arrival_offset_s"] == pytest.approx(400.025)
    assert values["logging_epoch_candidate_offset_s"] is None
    assert values["logging_to_receive_lag_s"] is None
    assert values["logging_time_resolution_s"] is None


def test_logging_precision_is_not_misrepresented_as_clock_accuracy():
    values = _sensorlog_timebase_diagnostics(
        uptime_s=12.0,
        logging_epoch=1_700_000_012.0,
        received_wall_time=1_700_000_012.01,
        received_monotonic=112.01,
        precision=4,
    )

    assert values["logging_time_resolution_s"] == pytest.approx(0.00005)


def test_constant_udp_lag_is_measured_without_removing_it():
    values = _sensorlog_timebase_diagnostics(
        uptime_s=90.0,
        logging_epoch=1_700_000_000.0,
        received_wall_time=1_700_000_003.9,
        received_monotonic=490.0,
        precision=3,
    )

    assert values["logging_to_receive_lag_s"] == pytest.approx(3.9)
    assert values["logging_epoch_candidate_offset_s"] == pytest.approx(
        values["uptime_arrival_offset_s"] - 3.9
    )


def test_negative_logging_to_receive_lag_is_preserved():
    values = _sensorlog_timebase_diagnostics(
        uptime_s=10.0,
        logging_epoch=1_700_000_001.0,
        received_wall_time=1_700_000_000.5,
        received_monotonic=20.5,
        precision=3,
    )

    assert values["logging_to_receive_lag_s"] == pytest.approx(-0.5)


def test_epoch_candidate_is_independent_of_text_precision():
    low = _sensorlog_timebase_diagnostics(
        uptime_s=50.0,
        logging_epoch=1_700_000_050.0,
        received_wall_time=1_700_000_050.1,
        received_monotonic=250.1,
        precision=2,
    )
    high = _sensorlog_timebase_diagnostics(
        uptime_s=50.0,
        logging_epoch=1_700_000_050.0,
        received_wall_time=1_700_000_050.1,
        received_monotonic=250.1,
        precision=6,
    )

    assert low["logging_epoch_candidate_offset_s"] == pytest.approx(
        high["logging_epoch_candidate_offset_s"]
    )
    assert low["logging_time_resolution_s"] > high["logging_time_resolution_s"]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            uptime_s=float("nan"),
            logging_epoch=None,
            received_wall_time=1.0,
            received_monotonic=2.0,
            precision=None,
        ),
        dict(
            uptime_s=1.0,
            logging_epoch=float("inf"),
            received_wall_time=1.0,
            received_monotonic=2.0,
            precision=3,
        ),
        dict(
            uptime_s=1.0,
            logging_epoch=None,
            received_wall_time=1.0,
            received_monotonic=2.0,
            precision=12,
        ),
    ],
)
def test_invalid_timebase_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        _sensorlog_timebase_diagnostics(**kwargs)
