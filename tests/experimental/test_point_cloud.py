import numpy as np
import pytest
from scipy.spatial.distance import cdist

import pyroomacoustics as pra

LABELS = ["a", "b", "c", "d"]
X = np.array([[0.2, 1.2, 0.5, 0.9], [0.1, 1.1, 1.4, 0.3], [0.3, 1.3, 0.2, 1.7]])


def edm(points):
    return cdist(points.T, points.T, "sqeuclidean")


def test_point_cloud_indexing():
    pc = pra.experimental.PointCloud(X=X.copy(), labels=LABELS)

    assert pc.key2ind("c") == 2
    np.testing.assert_array_equal(pc["b"], X[:, 1])
    np.testing.assert_array_equal(pc[1], X[:, 1])
    np.testing.assert_array_equal(pc[["a", 3]], X[:, [0, 3]])


@pytest.mark.parametrize("marker", [1, "b"])
@pytest.mark.parametrize("axis", [0, 1, 2, "x", "y", "z"])
def test_point_cloud_align(marker, axis):
    pc = pra.experimental.PointCloud(X=X.copy(), labels=LABELS)
    pc.align(marker, axis)
    k = "xyz".index(axis) if isinstance(axis, str) else axis

    np.testing.assert_allclose(pc.EDM(), edm(X), atol=1e-12)
    np.testing.assert_allclose(pc.X[k], X[k], atol=1e-12)


def test_point_cloud_align_integer():
    pc = pra.experimental.PointCloud(X=np.array([[0, 1], [0, 1]]))
    pc.align(1, 2)

    np.testing.assert_allclose(pc.X, [[0.0, np.sqrt(2.0)], [0.0, 0.0]], atol=1e-12)


def test_point_cloud_normalize_3d():
    pc = pra.experimental.PointCloud(X=X.copy())
    pc.normalize()
    x0, x1, x2, x3 = pc.X.T

    np.testing.assert_allclose(x0, 0.0, atol=1e-12)
    np.testing.assert_allclose(x1, [np.sqrt(3.0), 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(x2[2], 0.0, atol=1e-12)
    assert x2[1] > 0 and x3[2] > 0
    np.testing.assert_allclose(pc.EDM(), edm(X), atol=1e-12)


def test_point_cloud_trilateration():
    points = np.array([[0.0, 0.0, 0.7, 0.9], [0.0, 1.0, 0.2, 1.4]])
    pc = pra.experimental.PointCloud(m=4, dim=2)
    pc.fromEDM(edm(points), method="tri")

    np.testing.assert_allclose(pc.EDM(), edm(points), atol=1e-12)
