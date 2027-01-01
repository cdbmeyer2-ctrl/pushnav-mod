import math

import numpy as np
import pytest

from evf.imu.alignment_calibration import camera_from_telescope_from_pairs


def _axis_rotation(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    angle = math.radians(degrees)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _matrix_to_quaternion(matrix):
    m = np.asarray(matrix, dtype=float)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s,
             (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s,
             (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
             0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
             (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    return (q / np.linalg.norm(q)).tolist()


def _synthetic_pairs():
    imu_matrices = [
        _axis_rotation([1, 0, 0], 0),
        _axis_rotation([1, 0, 0], 24),
        _axis_rotation([0, 1, 0], 33),
        _axis_rotation([0, 0, 1], 41),
        _axis_rotation([1, 1, 0], 37),
        _axis_rotation([0, 1, 1], -29),
    ]
    global_rotation = _axis_rotation([0.2, 0.7, -0.1], 62)
    body_rotation = _axis_rotation([0.4, -0.1, 0.8], 35)
    camera_matrices = [global_rotation @ item @ body_rotation for item in imu_matrices]
    quaternions = [_matrix_to_quaternion(item) for item in imu_matrices]
    return quaternions, camera_matrices, body_rotation


def test_robust_camera_fit_recovers_clean_alignment():
    quaternions, camera, expected_body = _synthetic_pairs()
    matrix, rms, errors, diagnostics = camera_from_telescope_from_pairs(
        quaternions[:4], camera[:4], return_diagnostics=True
    )
    assert np.allclose(matrix, expected_body.T, atol=1e-6)
    assert rms < 1e-6
    assert len(errors) == diagnostics["inlier_axis_pair_count"]
    assert diagnostics["inlier_pair_indices"] == [0, 1, 2, 3]
    assert diagnostics["rejected_pair_indices"] == []


def test_robust_camera_fit_rejects_one_inconsistent_original_pair():
    quaternions, camera, expected_body = _synthetic_pairs()
    camera[-1] = camera[-1] @ _axis_rotation([0.3, 0.8, 0.2], 47)
    matrix, rms, _, diagnostics = camera_from_telescope_from_pairs(
        quaternions, camera, return_diagnostics=True
    )
    assert np.allclose(matrix, expected_body.T, atol=1e-5)
    assert rms < 1e-5
    assert diagnostics["inlier_pair_indices"] == [0, 1, 2, 3, 4]
    assert diagnostics["rejected_pair_indices"] == [5]
    assert diagnostics["rejected_axis_pair_count"] > 0


def test_camera_fit_rejects_collinear_rotation_axes():
    imu = [_axis_rotation([1, 0, 0], angle) for angle in (0, 20, 45, 75)]
    body = _axis_rotation([0.2, 0.7, 0.1], 30)
    global_rotation = _axis_rotation([0.1, 0.4, 0.8], 55)
    quaternions = [_matrix_to_quaternion(item) for item in imu]
    camera = [global_rotation @ item @ body for item in imu]
    with pytest.raises(ValueError, match="consistent rotation|angular diversity|underconstrained"):
        camera_from_telescope_from_pairs(quaternions, camera)
