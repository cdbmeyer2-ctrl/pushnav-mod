"""Measured IMU/telescope and camera/telescope rotational calibration."""

from __future__ import annotations

import math
import numpy as np


def _rotation(value, name="rotation"):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3):
        raise ValueError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-3):
        raise ValueError(f"{name} must have determinant +1")
    return matrix


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Rotation axis is degenerate")
    return vector / norm


def fit_rotation(source_vectors, target_vectors, minimum_angle_deg=10.0):
    """Return proper rotation mapping source vectors onto target vectors.

    Uses the Kabsch/Wahba solution. Rows in each input are corresponding
    measured directions. Requires two nonparallel constraints.
    """
    source = np.asarray(source_vectors, dtype=float)
    target = np.asarray(target_vectors, dtype=float)

    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("Vector inputs must be 2D arrays")
    if source.shape != target.shape or source.shape[1] != 3:
        raise ValueError("Inputs must have matching Nx3 shape")
    if source.shape[0] < 2 or not np.isfinite(source).all() \
            or not np.isfinite(target).all():
        raise ValueError("At least two finite vector pairs are required")

    source = np.array([_unit(v) for v in source])
    target = np.array([_unit(v) for v in target])

    # Reject effectively collinear direction sets.
    #
    # Two nonparallel direction families are sufficient to determine a
    # proper 3D rotation. Their centered point cloud is normally planar,
    # so the *smallest* singular value is expected to be zero. Use the
    # second-largest singular value to detect whether the directions span
    # at least two independent axes.
    source_spread = np.linalg.svd(
        source, compute_uv=False
    )
    target_spread = np.linalg.svd(
        target, compute_uv=False
    )
    threshold = math.sin(math.radians(minimum_angle_deg))
    if (
        source_spread.size < 2
        or target_spread.size < 2
        or source_spread[1] < threshold
        or target_spread[1] < threshold
    ):
        raise ValueError("Calibration vectors lack angular diversity")

    covariance = source.T @ target
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    result = vt.T @ correction @ u.T
    _rotation(result, "fitted rotation")

    predicted = (result @ source.T).T
    # atan2(cross magnitude, dot) is well-conditioned near zero degrees.
    # arccos(dot) loses precision when dot is extremely close to 1.
    cross_magnitudes = np.linalg.norm(
        np.cross(predicted, target), axis=1
    )
    dot_products = np.clip(
        np.sum(predicted * target, axis=1), -1.0, 1.0
    )
    errors = np.degrees(
        np.arctan2(cross_magnitudes, dot_products)
    )
    return result, float(np.sqrt(np.mean(errors ** 2))), errors.tolist()


def sensor_to_telescope_from_sweep_axes(sensor_axes, telescope_axes):
    """Fit sensor->telescope from signed, known physical rotation axes.

    sensor_axes: gyro rotation axes in raw sensor coordinates.
    telescope_axes: corresponding signed axes in telescope coordinates.
    Telescope frame convention: x aperture-forward, y transverse,
    z upward. Example known axis targets: altitude=(0,1,0),
    azimuth=(0,0,1), provided the sweep directions were signed correctly.
    """
    matrix, rms, errors = fit_rotation(sensor_axes, telescope_axes)
    if rms > 5.0:
        raise ValueError(f"Sensor alignment residual too high: {rms:.2f} deg")
    return matrix, rms, errors


def _quaternion_matrix(q):
    """Convert scalar-first unit quaternion to body->reference matrix."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Quaternion must contain four finite values")
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError("Quaternion norm is zero")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _rotation_axis_angle(matrix):
    """Return signed axis and angle in radians for a proper rotation."""
    matrix = _rotation(matrix)
    angle = math.acos(float(np.clip(
        (np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0
    )))
    if angle < math.radians(2.0):
        return None, angle

    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ]) / (2.0 * math.sin(angle))
    return _unit(axis), angle


def camera_from_telescope_from_pairs(
    imu_quaternions,
    camera_to_sky_matrices,
    minimum_pair_angle_deg=3.0,
    maximum_rms_deg=3.0,
    return_diagnostics=False,
):
    """Robustly estimate camera<-telescope from paired orientations.

    Relative-rotation axes are fitted with deterministic RANSAC followed by
    Kabsch/Wahba refinement. A bad original pair can corrupt several
    pairwise measurements, so the fit reports which original pair indices
    are supported by the consensus set. The ordinary three-value return is
    preserved for existing callers.
    """
    import itertools

    if len(imu_quaternions) != len(camera_to_sky_matrices):
        raise ValueError("IMU and plate-solve sample counts differ")
    pair_count = len(imu_quaternions)
    if pair_count < 3:
        raise ValueError("At least three paired orientations are required")
    if not np.isfinite(float(minimum_pair_angle_deg)) or minimum_pair_angle_deg <= 0:
        raise ValueError("minimum_pair_angle_deg must be positive and finite")
    if not np.isfinite(float(maximum_rms_deg)) or maximum_rms_deg <= 0:
        raise ValueError("maximum_rms_deg must be positive and finite")

    imu = [_quaternion_matrix(q) for q in imu_quaternions]
    camera = [_rotation(m, "camera_to_sky") for m in camera_to_sky_matrices]

    source_axes = []
    target_axes = []
    frame_edges = []
    min_angle = math.radians(float(minimum_pair_angle_deg))

    for i in range(pair_count):
        for j in range(i + 1, pair_count):
            imu_relative = imu[i].T @ imu[j]
            camera_relative = camera[i].T @ camera[j]
            imu_axis, imu_angle = _rotation_axis_angle(imu_relative)
            camera_axis, camera_angle = _rotation_axis_angle(camera_relative)
            if imu_axis is None or camera_axis is None:
                continue
            if min(imu_angle, camera_angle) < min_angle:
                continue
            source_axes.append(imu_axis)
            target_axes.append(camera_axis)
            frame_edges.append((i, j))

    candidate_count = len(source_axes)
    if candidate_count < 3:
        raise ValueError(
            "Camera fit is underconstrained: only "
            f"{candidate_count} pairwise rotations exceed "
            f"{minimum_pair_angle_deg:.1f} deg in both IMU and camera data; "
            "need at least three useful rotations from varied pointings"
        )

    source = np.asarray(source_axes, dtype=float)
    target = np.asarray(target_axes, dtype=float)
    inlier_threshold_deg = max(2.0, 2.0 * float(maximum_rms_deg))

    def residuals_for(matrix):
        predicted = (matrix @ source.T).T
        cross = np.linalg.norm(np.cross(predicted, target), axis=1)
        dot = np.clip(np.sum(predicted * target, axis=1), -1.0, 1.0)
        return np.degrees(np.arctan2(cross, dot))

    def represented_frames(mask):
        represented = set()
        for use, edge in zip(mask, frame_edges):
            if use:
                represented.update(edge)
        return represented

    required_axis_inliers = max(3, int(math.ceil(0.35 * candidate_count)))

    def refine(seed_matrix):
        mask = residuals_for(seed_matrix) <= inlier_threshold_deg
        for _ in range(8):
            if (
                int(np.count_nonzero(mask)) < required_axis_inliers
                or len(represented_frames(mask)) < 3
            ):
                return None
            try:
                fitted, rms_value, fitted_errors = fit_rotation(
                    source[mask], target[mask], minimum_angle_deg=5.0
                )
            except (ValueError, np.linalg.LinAlgError):
                return None
            revised = residuals_for(fitted) <= inlier_threshold_deg
            if (
                int(np.count_nonzero(revised)) < required_axis_inliers
                or len(represented_frames(revised)) < 3
            ):
                return None
            if np.array_equal(revised, mask):
                return fitted, float(rms_value), np.asarray(fitted_errors), revised
            mask = revised
        # One final fit on the converged consensus set.
        try:
            fitted, rms_value, fitted_errors = fit_rotation(
                source[mask], target[mask], minimum_angle_deg=5.0
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        revised = residuals_for(fitted) <= inlier_threshold_deg
        if (
            not np.array_equal(revised, mask)
            or int(np.count_nonzero(revised)) < required_axis_inliers
            or len(represented_frames(revised)) < 3
        ):
            return None
        return fitted, float(rms_value), np.asarray(fitted_errors), revised

    # Exhaustively test two-axis hypotheses for normal calibration sizes.
    # For unusually large histories, use a fixed-seed sample so results are
    # deterministic and runtime remains bounded.
    total_hypotheses = candidate_count * (candidate_count - 1) // 2
    max_hypotheses = 4096
    if total_hypotheses <= max_hypotheses:
        hypotheses = list(itertools.combinations(range(candidate_count), 2))
    else:
        rng = np.random.default_rng(20261201)
        chosen = set()
        while len(chosen) < max_hypotheses:
            a, b = rng.choice(candidate_count, size=2, replace=False)
            if a > b:
                a, b = b, a
            chosen.add((int(a), int(b)))
        hypotheses = sorted(chosen)

    best = None
    best_score = None
    for first, second in hypotheses:
        try:
            seed, _, _ = fit_rotation(
                source[[first, second]],
                target[[first, second]],
                minimum_angle_deg=5.0,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        candidate = refine(seed)
        if candidate is None:
            continue
        fitted, rms_value, fitted_errors, mask = candidate
        frame_support = represented_frames(mask)
        score = (
            int(np.count_nonzero(mask)),
            len(frame_support),
            -float(rms_value),
        )
        if best_score is None or score > best_score:
            best_score = score
            best = (fitted, rms_value, fitted_errors, mask.copy())

    if best is None:
        raise ValueError(
            "Robust camera fit found no consistent rotation: the pairwise "
            "IMU/camera axes do not provide at least three mutually "
            "consistent pointings with two independent rotation directions. "
            f"Candidate pairwise rotations={candidate_count}, "
            f"inlier threshold={inlier_threshold_deg:.1f} deg. "
            "Move the telescope through substantially different altitude "
            "and azimuth positions, then collect another stationary pair."
        )

    matrix, rms, inlier_errors, inlier_mask = best
    all_errors = residuals_for(matrix)
    inlier_indices = [int(i) for i in np.flatnonzero(inlier_mask)]
    inlier_frame_indices = sorted(represented_frames(inlier_mask))
    rejected_frame_indices = [
        i for i in range(pair_count) if i not in set(inlier_frame_indices)
    ]

    if rms > float(maximum_rms_deg):
        raise ValueError(
            f"Robust camera alignment RMS {rms:.2f} deg exceeds "
            f"the {float(maximum_rms_deg):.2f} deg limit after outlier "
            f"rejection ({len(inlier_indices)}/{candidate_count} pairwise "
            f"rotations retained across {len(inlier_frame_indices)} "
            "original pointings)"
        )

    diagnostics = {
        "candidate_axis_pair_count": int(candidate_count),
        "inlier_axis_pair_count": int(len(inlier_indices)),
        "rejected_axis_pair_count": int(candidate_count - len(inlier_indices)),
        "inlier_pair_indices": inlier_frame_indices,
        "rejected_pair_indices": rejected_frame_indices,
        "all_axis_residuals_deg": [float(v) for v in all_errors],
        "inlier_axis_residuals_deg": [float(v) for v in inlier_errors],
        "inlier_threshold_deg": float(inlier_threshold_deg),
        "minimum_pair_angle_deg": float(minimum_pair_angle_deg),
    }
    if return_diagnostics:
        return matrix, float(rms), [float(v) for v in inlier_errors], diagnostics
    return matrix, float(rms), [float(v) for v in inlier_errors]



