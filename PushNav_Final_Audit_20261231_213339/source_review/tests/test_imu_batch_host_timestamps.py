import pytest

from evf.imu.stream import estimate_batch_host_timestamps


def test_reconstructs_ten_millisecond_samples():
    result = estimate_batch_host_timestamps(
        100.0, [1_000_000, 1_010_000, 1_020_000]
    )
    assert result == pytest.approx([99.98, 99.99, 100.0])


def test_preserves_irregular_device_intervals():
    result = estimate_batch_host_timestamps(
        50.0, [2_000_000, 2_010_000, 2_030_000, 2_040_000]
    )
    assert [
        (b - a) * 1000.0 for a, b in zip(result, result[1:])
    ] == pytest.approx([10.0, 20.0, 10.0])


def test_single_sample():
    assert estimate_batch_host_timestamps(12.5, [7_000_000]) == pytest.approx([12.5])


def test_empty_batch():
    assert estimate_batch_host_timestamps(12.5, []) == []
