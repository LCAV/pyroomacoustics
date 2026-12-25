import numpy as np
import pytest

from pyroomacoustics.directivities import (
    DirectionVector,
    FigureEight,
    HyperCardioid,
)


@pytest.mark.parametrize("cls, p", [(FigureEight, 0.0), (HyperCardioid, 0.25)])
def test_cardioid_family_magnitude(cls, p):
    directivity = cls(DirectionVector(azimuth=0, colatitude=90), gain=2.0)
    azimuth = np.array([0.0, 60.0, 180.0])
    # pattern formula: gain * (p + (1 - p) * cos(angle))
    signed = 2.0 * (p + (1 - p) * np.array([1.0, 0.5, -1.0]))

    resp = directivity.get_response(azimuth, colatitude=np.full(3, 90.0))
    np.testing.assert_allclose(resp, signed)

    resp = directivity.get_response(
        azimuth, colatitude=np.full(3, 90.0), magnitude=True
    )
    np.testing.assert_allclose(resp, np.abs(signed))
