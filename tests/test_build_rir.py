from __future__ import division, print_function

import os
import time

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics import libroom

try:
    from pyroomacoustics import build_rir

    build_rir_available = True
except:
    print("build_rir not available")
    build_rir_available = False

# tolerance for test success (1%)
tol = 0.01

fdl = 81
fs = 16000

t0 = (2 * fdl + 0.1) / fs
t1 = (3 * fdl - 0.1) / fs
t2 = (4 * fdl + 0.45) / fs
t3 = (5 * fdl + 0.001) / fs
t4 = (6 * fdl + 0.999) / fs

times = np.array(
    [
        [
            t0,
            t1 + (1 / 40 / fs),
            t2,
        ],
        [
            t0,
            t1 + (10 / fs),
            3 * t3,
        ],
        [
            t0,
            t3,
            t4,
        ],
    ],
)
alphas = np.array(
    [
        [1.0, 0.5, -0.1],
        [0.5, 0.3, 0.1],
        [0.3, 2.0, 0.1],
    ],
)
visibilities = np.array(
    [
        [
            1,
            1,
            1,
        ],
        [
            1,
            1,
            1,
        ],
        [
            0,
            1,
            1,
        ],
    ],
    dtype=np.int32,
)


def build_rir_wrap(time, alpha, fs, fdl):
    # fractional delay length
    fdl = pra.constants.get("frac_delay_length")
    fdl2 = (fdl - 1) // 2

    # the number of samples needed
    N = int(np.ceil(time.max() * fs) + fdl)

    ir_ref = np.zeros(N)
    ir_cython = np.zeros(N)

    ir_cpp_f = ir_cython.astype(np.float32)

    # Try to use the Cython extension
    # build_rir.fast_rir_builder(ir_cython, time, alpha, fs, fdl)
    libroom.rir_builder(
        ir_cpp_f,
        time.astype(np.float32),
        alpha.astype(np.float32),
        fs,
        fdl,
        20,
        2,
    )

    # fallback to pure Python implemenation
    for i in range(time.shape[0]):
        time_ip = int(np.round(fs * time[i]))
        time_fp = (fs * time[i]) - time_ip
        ir_ref[time_ip - fdl2 : time_ip + fdl2 + 1] += alpha[i] * pra.fractional_delay(
            time_fp
        )

    return ir_ref, ir_cpp_f


def test_build_rir():
    if not build_rir_available:
        return

    for t, a, v in zip(times, alphas, visibilities):
        ir_ref, ir_cython = build_rir_wrap(times[0], alphas[0], fs, fdl)
        assert np.max(np.abs(ir_ref - ir_cython)) < tol


def test_short():
    """Tests that an error is raised if a provided time goes below the zero index"""

    if not build_rir_available:
        return

    N = 100
    fs = 16000
    fdl = 81
    rir = np.zeros(N, dtype=np.float32)

    time = np.array([0.0], dtype=np.float32)
    alpha = np.array([1.0], dtype=np.float32)

    with pytest.raises(RuntimeError):
        libroom.rir_builder(
            rir,
            time,
            alpha,
            fs,
            fdl,
            20,
            2,
        )


def test_long():
    """Tests that an error is raised if a time falls outside the rir array"""

    if not build_rir_available:
        return

    N = 100
    fs = 16000
    fdl = 81
    rir = np.zeros(N, dtype=np.float32)

    time = np.array([(N - 1) / fs], dtype=np.float32)
    alpha = np.array([1.0], dtype=np.float32)

    with pytest.raises(RuntimeError):
        libroom.rir_builder(rir, time, alpha, fs, fdl, 20, 2)


def test_errors():
    """Tests that errors are raised when array lengths differ"""

    if not build_rir_available:
        return

    N = 300
    fs = 16000
    fdl = 81
    rir = np.zeros(N, dtype=np.float32)

    time = np.array([100 / fs, 200 / fs], dtype=np.float32)
    alpha = np.array([1.0, 1.0], dtype=np.float32)

    with pytest.raises(RuntimeError):
        libroom.rir_builder(rir, time, alpha[:1], fs, fdl, 20, 2)

    with pytest.raises(RuntimeError):
        libroom.rir_builder(rir, time, alpha, fs, 80, 20, 2)


@pytest.mark.parametrize("dtype,tol", [(np.float32, 1e-5), (np.float64, 1e-7)])
def test_delay_sum(dtype, tol):
    n = 1000
    taps = 81
    n_threads = os.cpu_count()
    rir_len = 16000

    np.random.seed(0)
    irs = np.random.randn(n, taps).astype(dtype)
    delays = np.random.randint(0, rir_len - taps, size=n, dtype=np.int32)
    out1 = np.zeros(rir_len, dtype=dtype)
    out2 = np.zeros(rir_len, dtype=dtype)

    libroom.delay_sum(irs, delays, out1, n_threads)

    for i in range(n):
        out2[delays[i] : delays[i] + taps] += irs[i]

    error = abs(out1 - out2).max()
    assert error < tol

    with pytest.raises(RuntimeError):
        libroom.delay_sum(irs[:-1, :], delays, out1, n_threads)

    with pytest.raises(RuntimeError):
        libroom.delay_sum(irs, delays + rir_len, out1, n_threads)

    with pytest.raises(RuntimeError):
        libroom.delay_sum(irs, delays - rir_len, out1, n_threads)


@pytest.mark.parametrize("dtype,tol", [(np.float32, 0.005), (np.float64, 0.005)])
def test_fractional_delay(dtype, tol):
    n = 10000
    lut_size = 20
    n_threads = os.cpu_count()
    fdl = pra.constants.get("frac_delay_length")
    delays = (np.random.rand(n) - 0.5).astype(dtype)
    out1 = pra.fractional_delay(delays)
    out2 = np.zeros((n, fdl), dtype=dtype)
    libroom.fractional_delay(out2, delays, lut_size, n_threads)
    error = abs(out1 - out2).max()
    print(error)
    assert error < tol

    with pytest.raises(RuntimeError):
        libroom.fractional_delay(out2, delays[:-1], lut_size, n_threads)

    with pytest.raises(RuntimeError):
        libroom.fractional_delay(out2[0, :], delays, lut_size, n_threads)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiband_rir_builder_matches_single_band_and_validates(dtype):
    """2D multi-band rir_builder matches 1D loop, single/multi-thread, and validates inputs."""
    rng = np.random.default_rng(12)
    fs = 16000
    fdl = 81
    lut_gran = 20
    n_bands = 7
    n_times = 5000

    times = rng.uniform(0.01, 0.4, size=n_times).astype(dtype)
    alphas = rng.standard_normal((n_bands, n_times)).astype(dtype)
    rir_len = int(np.ceil(times.max() * fs)) + fdl + 10

    rir_1d_loop = np.zeros((n_bands, rir_len), dtype=dtype)
    for b in range(n_bands):
        libroom.rir_builder(rir_1d_loop[b], times, alphas[b], fs, fdl, lut_gran, 4)

    rir_2d_1t = np.zeros((n_bands, rir_len), dtype=dtype)
    libroom.rir_builder(rir_2d_1t, times, alphas, fs, fdl, lut_gran, 1)

    rir_2d_4t = np.zeros((n_bands, rir_len), dtype=dtype)
    libroom.rir_builder(rir_2d_4t, times, alphas, fs, fdl, lut_gran, 4)

    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(rir_2d_1t, rir_1d_loop, atol=tol, rtol=tol)
    assert np.allclose(rir_2d_4t, rir_1d_loop, atol=tol, rtol=tol)

    # Empty input must be a clean no-op
    empty_t = np.zeros(0, dtype=dtype)
    empty_a = np.zeros((n_bands, 0), dtype=dtype)
    libroom.rir_builder(rir_2d_4t, empty_t, empty_a, fs, fdl, lut_gran, 4)

    # fdl == 1 must not divide by zero or poison LUT cache with NaN
    rir_fdl1 = np.zeros(rir_len, dtype=dtype)
    libroom.rir_builder(rir_fdl1, times[:10], alphas[0, :10], fs, 1, 1, 1)
    assert np.all(np.isfinite(rir_fdl1))

    # Non-C-contiguous and read-only output arrays must be rejected (no silent copy loss)
    f_order = np.asfortranarray(np.zeros((n_bands, rir_len), dtype=dtype))
    with pytest.raises(RuntimeError):
        libroom.rir_builder(f_order, times, alphas, fs, fdl, lut_gran, 1)

    ro_out = np.zeros(rir_len, dtype=dtype)
    ro_out.setflags(write=False)
    with pytest.raises(RuntimeError):
        libroom.rir_builder(ro_out, times, alphas[0], fs, fdl, lut_gran, 1)

    # Invalid dtype, lut_gran=0, 2D time, and NaN time must raise RuntimeError
    with pytest.raises(RuntimeError):
        libroom.rir_builder(
            np.zeros(rir_len, dtype=np.int32), times, alphas[0], fs, fdl, lut_gran, 1
        )
    with pytest.raises(RuntimeError):
        libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype), times, alphas[0], fs, fdl, 0, 1
        )
    with pytest.raises(RuntimeError):
        libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype),
            times.reshape(-1, 1),
            alphas[0],
            fs,
            fdl,
            lut_gran,
            1,
        )
    bad_times = times.copy()
    bad_times[5] = np.nan
    with pytest.raises(RuntimeError):
        libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype), bad_times, alphas[0], fs, fdl, lut_gran, 1
        )


def test_fractional_delay_and_delay_sum_edge_cases():
    """Verify fractional_delay clamping, fdl=0/1, delay_sum threading, and validation."""
    fdl = 81
    lut_gran = 20

    # Slight overshoot above +1.0 must clamp smoothly to bin 0 (not jump to bin 1)
    d_edge = np.array([1.0, 1.0001, -1.0, -1.0001], dtype=np.float64)
    out = np.zeros((4, fdl), dtype=np.float64)
    libroom.fractional_delay(out, d_edge, lut_gran, 1)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[0], out[1], atol=1e-12)
    assert np.allclose(out[2], out[3], atol=1e-12)

    # out.shape[1] == 0 must return cleanly without unsigned underflow
    out_empty = np.zeros((4, 0), dtype=np.float32)
    libroom.fractional_delay(out_empty, d_edge.astype(np.float32), lut_gran, 1)

    # Non-contiguous output and 2D time rejected
    with pytest.raises(RuntimeError):
        libroom.fractional_delay(
            np.asfortranarray(np.zeros((4, fdl), dtype=np.float64)),
            d_edge,
            lut_gran,
            1,
        )
    with pytest.raises(RuntimeError):
        libroom.fractional_delay(
            np.zeros((4, fdl), dtype=np.float64),
            np.zeros((4, 2), dtype=np.float64),
            lut_gran,
            1,
        )

    # Multi-threaded delay_sum parity vs single-threaded + validation
    rng = np.random.default_rng(19)
    n_irs, n_taps = 4000, 32
    irs = rng.standard_normal((n_irs, n_taps)).astype(np.float64)
    delays = rng.integers(0, 5000, size=n_irs, dtype=np.int32)
    out_1t = np.zeros(5000 + n_taps, dtype=np.float64)
    out_4t = np.zeros(5000 + n_taps, dtype=np.float64)
    libroom.delay_sum(irs, delays, out_1t, 1)
    libroom.delay_sum(irs, delays, out_4t, 4)
    assert np.allclose(out_1t, out_4t, atol=1e-11, rtol=1e-11)

    with pytest.raises(RuntimeError):
        libroom.delay_sum(irs, delays, out_1t[::2], 1)  # non-contiguous output
    with pytest.raises(RuntimeError):
        libroom.delay_sum(irs, delays, np.zeros(5000 + n_taps, dtype=np.int32), 1)


def measure_runtime(dtype=np.float32, num_threads=4):
    n_repeat = 20
    n_img = 1000000
    T = 3.0
    fs = 16000
    fdl = 81
    time_arr = T * np.random.rand(n_img).astype(dtype) + (fdl // 2) / fs
    alpha = np.random.randn(n_img).astype(dtype)
    rir_len = int(np.ceil(time_arr.max() * fs) + fdl)
    rir = np.zeros(rir_len, dtype=dtype)

    tick = time.perf_counter()
    rir[:] = 0.0
    for i in range(n_repeat):
        libroom.rir_builder(rir, time_arr, alpha, fs, fdl, 20, 1)
    tock_1 = (time.perf_counter() - tick) / n_repeat

    tick = time.perf_counter()
    rir[:] = 0.0
    for i in range(n_repeat):
        libroom.rir_builder(rir, time_arr, alpha, fs, fdl, 20, num_threads)
    tock_8 = (time.perf_counter() - tick) / n_repeat

    tick = time.perf_counter()
    rir[:] = 0.0
    for i in range(n_repeat):
        tt = time_arr
        td = np.round(tt).astype(np.int32)
        tf = (tt - td).astype(dtype)
        irs = np.zeros((tt.shape[0], fdl), dtype=dtype)
        libroom.fractional_delay(irs, tf, 20, num_threads)
        irs *= alpha[:, None]
        libroom.delay_sum(irs, td, rir, num_threads)
    tock_2steps = (time.perf_counter() - tick) / n_repeat

    if dtype == np.float64:
        tick = time.perf_counter()
        rir[:] = 0.0
        for i in range(n_repeat):
            build_rir.fast_rir_builder(rir, time_arr, alpha, fs, fdl)
        tock_old = (time.perf_counter() - tick) / n_repeat

    print("runtime:")
    print(f"  - 1 thread : {tock_1}")
    print(f"  - {num_threads} threads: {tock_8}")
    print(f"  - {num_threads} threads, 2-steps: {tock_2steps}")
    if dtype == np.float64:
        print(f"  - old: {tock_old}")
    print(f"speed-up vs single-thread: {tock_1 / tock_8:.2f}x")
    print(f"speed-up 2-steps vs single-thread: {tock_1 / tock_2steps:.2f}x")
    if dtype == np.float64:
        print(f"speed-up vs old: {tock_old / tock_8:.2f}x")
        print(f"speed-up single-threaded vs old: {tock_old / tock_1:.2f}x")
        print(f"speed-up 2-steps vs old: {tock_old / tock_2steps:.2f}x")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    test_fractional_delay(np.float32, 2e-2)
    test_fractional_delay(np.float64, 2e-2)
    test_delay_sum(np.float32, 1e-4)

    for t, a, v in zip(times, alphas, visibilities):
        ir_ref, ir_cython = build_rir_wrap(t, a, v, fs, fdl)

        print("Error:", np.max(np.abs(ir_ref - ir_cython)))

        plt.figure()
        plt.plot(ir_ref, label="ref")
        plt.plot(ir_cython, label="cython")
        plt.legend()

    test_short()
    test_long()
    test_errors()

    num_threads = os.cpu_count()
    measure_runtime(dtype=np.float32, num_threads=num_threads)
    measure_runtime(dtype=np.float64, num_threads=num_threads)

    plt.show()
