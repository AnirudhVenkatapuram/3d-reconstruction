"""Coordinate checks for a frozen geometric-prior canary (no optimization)."""
import numpy as np


def anchor_indices(centers, count=3):
    centers = np.asarray(centers, dtype=np.float64)
    selected = [0]
    while len(selected) < count:
        distance = np.linalg.norm(centers[:, None] - centers[selected][None], axis=-1).min(axis=1)
        distance[selected] = -1
        candidate = int(distance.argmax())
        if distance[candidate] <= 1e-8:
            raise ValueError("Not enough distinct training camera centers")
        selected.append(candidate)
    return selected


def anchor_similarity(predicted, known):
    """Positive median-baseline scale and proper rotation from matching anchors."""
    predicted, known = np.asarray(predicted, np.float64), np.asarray(known, np.float64)
    x, y = predicted-predicted.mean(0), known-known.mean(0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    a, b = np.triu_indices(len(predicted), 1)
    pred_distance = np.linalg.norm(predicted[a]-predicted[b], axis=-1)
    known_distance = np.linalg.norm(known[a]-known[b], axis=-1)
    valid = (pred_distance > 1e-8) & (known_distance > 1e-8)
    if not valid.any():
        raise ValueError("Degenerate anchor baselines")
    ratios = known_distance[valid] / pred_distance[valid]
    scale = float(np.median(ratios))
    translation = known.mean(0) - scale*(rotation @ predicted.mean(0))
    return scale, rotation, translation, dict(baseline_scale_ratios=ratios.tolist(),
        anchor_singular_values=singular.tolist())


def original_pixels(square_xy, coordinates):
    """Undo VGGT square padding/resizing using pixel-center coordinates."""
    x1, y1, x2, y2, width, height = np.asarray(coordinates, np.float64)
    xy = np.asarray(square_xy, np.float64)
    return (xy+.5-np.array([x1, y1]))*np.array([width/(x2-x1), height/(y2-y1)])-.5


def backproject_wriva(uv, depth, frame):
    """Camera-z depth on known WRIVA/OpenGL cameras, with canonical intrinsics."""
    uv, depth = np.asarray(uv, np.float64), np.asarray(depth, np.float64)
    rays = np.column_stack(((uv[:, 0]-frame["cx"])/frame["fl_x"],
                            (uv[:, 1]-frame["cy"])/frame["fl_y"], np.ones(len(uv))))
    camera = np.asarray(frame["transform_matrix"], np.float64)
    rotation_cv = camera[:3, :3] @ np.diag([1., -1., -1.])
    return (rays*depth[:, None]) @ rotation_cv.T + camera[:3, 3]
