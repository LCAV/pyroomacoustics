"""
# Test for Issues 379 and 456

[issue #379](https://github.com/LCAV/pyroomacoustics/issues/379)

Assigning ``room.air_absorption = True`` replaced the coefficients with a bool
and the simulation failed later with ``TypeError: 'bool' object is not
subscriptable``. Assigning now dispatches to ``set_air_absorption()`` or
``unset_air_absorption()``.

[issue #456](https://github.com/LCAV/pyroomacoustics/issues/456)

``unset_air_absorption()`` only cleared a flag that ``compute_rir()`` never
read, so air absorption stayed in the RIR. It now clears the coefficients.
"""

import numpy as np
import pytest

import pyroomacoustics as pra


def _room(air_absorption=False):
    room = pra.ShoeBox(
        [3.0, 4.0, 5.0],
        fs=16000,
        max_order=3,
        materials=pra.Material(energy_absorption=0.1),
        air_absorption=air_absorption,
    )
    room.add_source([1.001, 0.999, 1.002]).add_microphone([2.0, 3.0, 4.0])
    return room


def _rir(room):
    room.compute_rir()
    return room.rir[0][0]


@pytest.mark.parametrize("value", [True, np.True_])
def test_assigning_true_turns_air_absorption_on(value):
    room = _room()
    room.air_absorption = value

    assert room.simulator_state["air_abs_needed"]
    np.testing.assert_allclose(room.air_absorption, _room(True).air_absorption)
    np.testing.assert_allclose(_rir(room), _rir(_room(True)))


@pytest.mark.parametrize("value", [False, np.False_, None])
def test_assigning_false_or_none_turns_air_absorption_off(value):
    room = _room(air_absorption=True)
    room.air_absorption = value

    assert not room.simulator_state["air_abs_needed"]
    assert room.air_absorption is None
    np.testing.assert_allclose(_rir(room), _rir(_room()))


def test_assigning_coefficients_sets_them():
    coeffs = [0.1, 0.2, 0.4, 1.3, 2.8, 9.4, 23.0]
    room = _room()
    room.air_absorption = coeffs

    expected = _room()
    expected.set_air_absorption(coefficients=coeffs)
    np.testing.assert_allclose(room.air_absorption, expected.air_absorption)


def test_unset_air_absorption_removes_it_from_the_simulation():
    room = _room(air_absorption=True)
    room.unset_air_absorption()

    assert room.air_absorption is None
    np.testing.assert_allclose(_rir(room), _rir(_room()))
    assert room.rt60_theory() == _room().rt60_theory()


def test_set_after_unset_turns_air_absorption_on_again():
    room = _room(air_absorption=True)
    room.unset_air_absorption()
    room.set_air_absorption()

    np.testing.assert_allclose(room.air_absorption, _room(True).air_absorption)
