from unittest import TestCase

import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import DirectionVector, FigureEight

# Disable the high-pass filter to keep consistent test result.
_prev_rir_hpf = pra.constants.get("rir_hpf_enable")
pra.constants.set("rir_hpf_enable", False)

# create room
room = pra.ShoeBox(
    p=[7, 5, 5],
    materials=pra.Material(0.07),
    fs=16000,
    max_order=1,
)

# define source with figure_eight directivity
ORIENTATION = DirectionVector(azimuth=90, colatitude=90, degrees=True)
directivity = FigureEight(orientation=ORIENTATION)

# add source with figure_eight directivity
room.add_source([2.5, 2.5, 2.5], directivity=directivity)

# add microphone in its null
room.add_microphone([5, 2.5, 2.5])

# compute rir
try:
    room.compute_rir()
finally:
    pra.constants.set("rir_hpf_enable", _prev_rir_hpf)


class TestSourceDirectivity(TestCase):
    def test_zero_gain(self):
        gain = np.amax(room.rir[0][0])
        self.assertTrue(gain < 1e-7)


def get_error():
    gain = np.amax(room.rir[0][0])
    theoretical_gain = 0
    error = abs(gain - theoretical_gain)
    print()
    print("-" * 40)
    print("The error in gain calculation is: {}".format(error))
    print("-" * 40)


if __name__ == "__main__":
    get_error()
