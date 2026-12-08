"""Regression tests for GitHub issue #460:
Ray tracing late reverberation tail missing for sources close to the microphone
due to frozen-rate sampling in rt.poisson_sequence for small t0.
"""

import math

import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.simulation import rt


def test_poisson_sequence_near_source_and_statistics():
    """Exact thinning must produce timely pulses for small t0 (including t0=0)."""
    pra.random.seed(0)
    volume = 6.0 * 5.0 * 3.0  # 90 m^3
    c = 343.0
    max_rate = 10000
    fpcv = 4.0 * math.pi * (c**3) / volume
    t_sat = math.sqrt(max_rate / fpcv)

    # 1. Source 5 cm away (t0 ~ 0.146 ms): 2nd pulse must arrive within ~20 ms,
    #    not seconds later as with the old frozen-rate sampler.
    t0_near = 0.05 / c
    second_pulses = []
    for _ in range(10):
        t0_out, times = rt.poisson_sequence(
            volume, 1.0, c, max_rate=max_rate, t0=t0_near
        )
        assert t0_out == t0_near
        assert times[0] == t0_near
        assert times[-1] >= t0_near + 1.0
        assert np.all(np.diff(times) >= 0)
        second_pulses.append(times[1])
    assert max(second_pulses) < 0.05  # < 50 ms (expected ~7 ms)

    # 2. Check expected count in inhomogeneous region [t0, t_sat] and saturated tail:
    #    E[N(t0, t_sat)] = integral_{t0}^{t_sat} fpcv * t^2 dt = fpcv/3 * (t_sat^3 - t0^3)
    expected_inhom = (fpcv / 3.0) * (t_sat**3 - t0_near**3)
    counts_inhom = []
    counts_tail = []
    for _ in range(50):
        _, times = rt.poisson_sequence(volume, 1.0, c, max_rate=max_rate, t0=t0_near)
        # Exclude the deterministic initial point times[0] == t0_near
        arrivals = times[1:]
        counts_inhom.append(np.sum(arrivals < t_sat))
        counts_tail.append(np.sum((arrivals >= 0.2) & (arrivals < 0.8)))

    assert abs(np.mean(counts_inhom) - expected_inhom) / expected_inhom < 0.15
    assert abs(np.mean(counts_tail) - 0.6 * max_rate) / (0.6 * max_rate) < 0.05

    # 3. Edge cases: t0=0 (no divide-by-zero), t0=None, tiny duration < t_sat, duration=0.
    t0_z, times_z = rt.poisson_sequence(volume, 0.2, c, max_rate=max_rate, t0=0.0)
    assert t0_z == 0.0 and times_z[0] == 0.0 and times_z[-1] >= 0.2

    t0_def, times_def = rt.poisson_sequence(volume, 0.2, c, max_rate=max_rate, t0=None)
    assert t0_def > 0.0 and times_def[0] == t0_def and times_def[-1] >= t0_def + 0.2

    _, times_short = rt.poisson_sequence(
        volume, 0.005, c, max_rate=max_rate, t0=t0_near
    )
    assert times_short[0] == t0_near and times_short[-1] >= t0_near + 0.005

    _, times_zero = rt.poisson_sequence(volume, 0.0, c, max_rate=max_rate, t0=t0_near)
    assert np.array_equal(times_zero, np.array([t0_near]))


def test_ray_tracing_near_source_preserves_late_tail():
    """A near source (5 cm) and far source (3 m) must have matching late/tail energy ratio."""
    fs = 16000
    room_dim = [6.0, 5.0, 3.0]
    mic = np.array([2.0, 2.0, 1.5])

    def simulate(distance_m, seed=0):
        pra.random.seed(seed)
        room = pra.ShoeBox(
            room_dim,
            fs=fs,
            materials=pra.Material(0.2),
            max_order=2,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(n_rays=20000, receiver_radius=0.5, time_thres=1.0)
        room.add_microphone(mic)
        room.add_source(mic + np.array([distance_m, 0.0, 0.0]))
        room.compute_rir()
        return np.asarray(room.rir[0][0])

    def late_vs_tail_db(rir, start=0.15, end=0.30):
        e = np.square(rir, dtype=np.float64)
        late = e[int(start * fs) : int(end * fs)].sum()
        tail = e[int(0.01 * fs) :].sum()
        assert late > 0.0 and tail > 0.0
        return 10.0 * math.log10(late / tail)

    far_db = late_vs_tail_db(simulate(3.0, seed=0))
    near_db = late_vs_tail_db(simulate(0.05, seed=0))

    # Previously near_db was ~ -61 dB vs far_db ~ -16 dB (~45 dB gap).
    assert abs(near_db - far_db) < 3.0, (
        f"Near source late/tail energy ({near_db:.1f} dB) diverges from far source "
        f"({far_db:.1f} dB)"
    )
