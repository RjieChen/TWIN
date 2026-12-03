"""Global Mechanical Emulation (GME): ROI-aware subsampling for teacher-branch inputs.

Heuristic ROI: frontal azimuth wedge (same convention as ``roi_azimuth_subsample_then_cap``
in ``data_processor``).  Intended for numpy point clouds before CPU voxelization.
"""

import numpy as np


def apply_gme_numpy(points, noise_rot, config):
    """Downsample a dense / foveated cloud toward a mechanical-LiDAR-like point budget.

    Args:
        points: (N, C) float32/float64, columns 0:3 are x,y,z in **world** frame.
        noise_rot: yaw (rad) from ``data_dict['noise_rot']`` (world augmentation).
        config: mapping with keys:
            ROI_AZIMUTH_DEG (float): half-angle of frontal ROI in degrees.
            ROI_KEEP_RATIO (float): Bernoulli keep prob inside ROI, in (0,1).
            NON_ROI_KEEP_RATIO (float): Bernoulli keep prob outside ROI; 1.0 keeps all.
            USE_SENSOR_FRAME_AZIMUTH (bool): undo ``noise_rot`` on xy before azimuth.
            TARGET_POINTS (int): hard cap after subsample (alias: MAX_POINTS_GLOBAL).
            EXACT_NUM_POINTS (bool): if True and n < cap, resample with replacement to cap.

    Returns:
        Filtered ``points`` array (new array).
    """
    if points is None or len(points) == 0:
        return points

    roi_az_deg = float(config.get('ROI_AZIMUTH_DEG', 20.0))
    roi_keep_ratio = float(config.get('ROI_KEEP_RATIO', 0.2))
    non_roi_keep_ratio = float(config.get('NON_ROI_KEEP_RATIO', 1.0))
    use_sensor_frame = bool(config.get('USE_SENSOR_FRAME_AZIMUTH', True))
    max_pts = int(
        config.get('TARGET_POINTS', 0)
        or config.get('MAX_POINTS_GLOBAL', 0)
        or config.get('GLOBAL_SAMPLE_NUM', 0)
    )
    exact = bool(config.get('EXACT_NUM_POINTS', False))

    nr = float(noise_rot) if use_sensor_frame else 0.0

    if abs(nr) > 1e-6:
        cos_t = np.cos(-nr)
        sin_t = np.sin(-nr)
        x_sensor = points[:, 0] * cos_t - points[:, 1] * sin_t
        y_sensor = points[:, 0] * sin_t + points[:, 1] * cos_t
        azimuth = np.arctan2(y_sensor, x_sensor)
    else:
        azimuth = np.arctan2(points[:, 1], points[:, 0])

    roi_mask = np.abs(azimuth) < np.deg2rad(roi_az_deg)

    rnd = np.random.rand(points.shape[0])
    keep_roi = rnd < roi_keep_ratio
    keep_non = rnd < non_roi_keep_ratio
    keep = np.where(roi_mask, keep_roi, keep_non)
    out = points[keep]

    if out.shape[0] == 0:
        out = points

    if max_pts > 0:
        n = out.shape[0]
        if n >= max_pts:
            sel = np.random.choice(n, size=max_pts, replace=False)
            out = out[sel]
        elif exact and n > 0:
            sel = np.random.choice(n, size=max_pts, replace=True)
            out = out[sel]

    return out
