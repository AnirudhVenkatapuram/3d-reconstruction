import numpy as np
import pytest
from fsgr.research.depth_geometry import anchor_indices, anchor_similarity, original_pixels, backproject_wriva


def test_anchor_alignment_recovers_world_scale_and_proper_rotation():
    predicted = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    known = 2.5*predicted @ rotation.T + np.array([4., 5., 6.])
    scale, actual, offset, _ = anchor_similarity(predicted[:3], known[:3])
    np.testing.assert_allclose(scale*predicted @ actual.T+offset, known, atol=1e-10)
    assert np.linalg.det(actual) == pytest.approx(1.)
    assert scale == pytest.approx(2.5)


def test_padding_inverse_and_opengl_forward_direction_agree():
    uv = original_pixels([[258.5, 258.5]], [0, 64.75, 518, 453.25, 1008, 756])
    np.testing.assert_allclose(uv, [[503.5, 377.5]])
    frame = dict(cx=503.5, cy=377.5, fl_x=800., fl_y=800., transform_matrix=np.eye(4))
    np.testing.assert_allclose(backproject_wriva(uv, [2.], frame), [[0., 0., -2.]])
    np.testing.assert_allclose(backproject_wriva(uv+[[80., 80.]], [2.], frame), [[.2, -.2, -2.]])


def test_anchor_selection_rejects_coincident_camera_centers():
    with pytest.raises(ValueError, match="distinct"):
        anchor_indices(np.zeros((8, 3)))
    selected = anchor_indices(np.array([[0.,0.,0.],[2.,0.,0.],[1.,1.,0.],[1.,0.,0.]]))
    assert selected == [0, 1, 2]
