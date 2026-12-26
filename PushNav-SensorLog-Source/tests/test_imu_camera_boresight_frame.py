
import math
from types import SimpleNamespace

import numpy as np
import pytest

from evf.engine.engine import Engine
from evf.solver.sync import orientation_from_radec_roll


CAMERA_FROM_TELESCOPE = np.array([
    [-0.07992114802761349, -0.9864169410460332,  0.1435068936160653],
    [ 0.28380537788315835, -0.16052666641252494, -0.9453495104219806],
    [ 0.9555454555292205, -0.03482538998872108,  0.29277990817265365],
])


def test_saved_transform_has_expected_boresight_offset():
    offset = Engine._camera_telescope_boresight_offset_deg(
        CAMERA_FROM_TELESCOPE
    )
    assert offset == pytest.approx(17.1481728, abs=1e-5)


def test_camera_boresight_is_converted_to_telescope_coordinates():
    vector = Engine._camera_boresight_in_telescope(
        CAMERA_FROM_TELESCOPE
    )

    assert vector is not None

    recovered_camera_vector = (
        CAMERA_FROM_TELESCOPE @ np.asarray(vector)
    )

    np.testing.assert_allclose(
        recovered_camera_vector,
        np.array((0.0, 0.0, 1.0)),
        atol=1e-7,
    )


def test_zero_imu_motion_preserves_plate_solved_coordinates():
    ra = 53.26367490373742
    dec = 49.482638235230276
    roll = 12.0

    camera_to_sky = orientation_from_radec_roll(ra, dec, roll)
    telescope_to_sky = (
        camera_to_sky @ CAMERA_FROM_TELESCOPE
    )

    boresight_telescope = (
        Engine._camera_boresight_in_telescope(
            CAMERA_FROM_TELESCOPE
        )
    )

    anchor_quaternion = (
        math.cos(0.3), 0.0, math.sin(0.3), 0.0
    )

    anchor = SimpleNamespace(
        ra_j2000=ra,
        dec_j2000=dec,
        quaternion=anchor_quaternion,
        telescope_to_sky=telescope_to_sky,
        camera_boresight_telescope=boresight_telescope,
    )

    result = Engine._imu_propagate_radec(
        anchor, anchor_quaternion
    )

    assert result is not None
    assert result[0] == pytest.approx(ra, abs=1e-7)
    assert result[1] == pytest.approx(dec, abs=1e-7)


def test_old_hard_coded_telescope_axis_reproduces_seventeen_degree_error():
    ra = 53.26367490373742
    dec = 49.482638235230276
    roll = 12.0

    camera_to_sky = orientation_from_radec_roll(ra, dec, roll)
    telescope_to_sky = camera_to_sky @ CAMERA_FROM_TELESCOPE

    camera_boresight_sky = camera_to_sky @ np.array((0.0, 0.0, 1.0))
    old_telescope_axis_sky = telescope_to_sky @ np.array((1.0, 0.0, 0.0))

    camera_ra = math.degrees(
        math.atan2(camera_boresight_sky[1], camera_boresight_sky[0])
    ) % 360.0
    camera_dec = math.degrees(
        math.atan2(
            camera_boresight_sky[2],
            math.hypot(camera_boresight_sky[0], camera_boresight_sky[1]),
        )
    )

    old_ra = math.degrees(
        math.atan2(old_telescope_axis_sky[1], old_telescope_axis_sky[0])
    ) % 360.0
    old_dec = math.degrees(
        math.atan2(
            old_telescope_axis_sky[2],
            math.hypot(old_telescope_axis_sky[0], old_telescope_axis_sky[1]),
        )
    )

    error = Engine._angular_separation_deg(
        camera_ra, camera_dec, old_ra, old_dec
    )

    assert error == pytest.approx(17.1481728, abs=1e-5)


def test_invalid_camera_transform_is_rejected():
    assert Engine._camera_boresight_in_telescope(
        np.zeros((3, 3))
    ) is None
