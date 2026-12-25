import functools
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import pyroomacoustics as pra

# We use several sound samples for each source to have a long enough length
wav_root = Path(__file__).parent / "../../"
wav_files = [
    [
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0004.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0005.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0006.wav",
    ],
    [
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0001.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0002.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0003.wav",
    ],
]

# Short, medium, and long frame lengths spanning [256, 4096]
L = [256, 1024, 4096]


@functools.lru_cache(maxsize=None)
def _get_room_recordings(n_src):
    """Simulate and cache separate source recordings and microphone mixture."""
    np.random.seed(0)
    room_dim = [8, 9]
    room = pra.ShoeBox(room_dim, fs=16000, max_order=0, sigma2_awgn=1e-8)

    signals = [
        np.concatenate([wavfile.read(f)[1].astype(np.float32) for f in source_files])
        for source_files in wav_files[:n_src]
    ]
    delays = [1.0, 0.0][:n_src]
    locations = [[2.5, 3], [2.5, 6]][:n_src]

    for sig, d, loc in zip(signals, delays, locations):
        room.add_source(loc, signal=np.zeros_like(sig), delay=d)

    room.add_microphone_array(
        pra.MicrophoneArray(np.c_[[6.5, 4.49], [6.5, 4.51]], fs=room.fs)
    )
    room.compute_rir()

    separate_recordings = []
    for source, signal in zip(room.sources, signals):
        source.signal[:] = signal
        room.simulate()
        separate_recordings.append(room.mic_array.signals)
        source.signal[:] = 0.0

    separate_recordings = np.array(separate_recordings)
    mics_signals = np.sum(separate_recordings, axis=0)
    separate_recordings.setflags(write=False)
    mics_signals.setflags(write=False)
    return separate_recordings, mics_signals


@functools.lru_cache(maxsize=None)
def _get_stft(n_src, frame_len):
    """Compute and cache STFT of the simulated mixture."""
    _, mics_signals = _get_room_recordings(n_src)
    X = pra.transform.stft.analysis(
        mics_signals.T,
        frame_len,
        frame_len,
        zp_front=frame_len // 2,
        zp_back=frame_len // 2,
    )
    X.setflags(write=False)
    return X


# Frequency Blind Source Separation
def freq_bss(algo="auxiva", L=256, **kwargs):
    np.random.seed(0)
    n_src = 1 if algo == "overiva" else 2
    separate_recordings, _ = _get_room_recordings(n_src)
    X = _get_stft(n_src, L).copy()

    ## START BSS
    if algo == "auxiva":
        # Run AuxIVA
        Y = pra.bss.auxiva(X, n_iter=30, proj_back=True, **kwargs)
        max_mse = 5e-2
    elif algo == "ilrma":
        # Run ILRMA
        Y = pra.bss.ilrma(X, n_iter=30, n_components=2, proj_back=True, **kwargs)
        max_mse = 5e-2
    elif algo == "sparseauxiva":
        # Estimate set of active frequency bins
        ratio = 0.35
        average = np.abs(np.mean(np.mean(X, axis=2), axis=0))
        k = np.int_(average.shape[0] * ratio)
        S = np.sort(np.argpartition(average, -k)[-k:])
        # Run SparseAuxIva
        Y = pra.bss.sparseauxiva(X, S, n_iter=30, proj_back=True, **kwargs)
        max_mse = 1.5e-1
    elif algo == "overiva":
        Y = pra.bss.auxiva(X, n_src=1, n_iter=30, proj_back=True, **kwargs)
        max_mse = 0.5
    elif algo == "fastmnmf":
        Y = pra.bss.fastmnmf(X, n_iter=30, n_components=2, **kwargs)
        max_mse = 1e-1
    elif algo == "fastmnmf2":
        Y = pra.bss.fastmnmf2(X, n_iter=30, n_components=2, **kwargs)
        max_mse = 1e-1

    ## STFT Synthesis
    if algo == "overiva":
        y = pra.transform.stft.synthesis(
            Y[:, :, 0], L, L, zp_front=L // 2, zp_back=L // 2
        ).T
        y = y[None, :]
    else:
        y = pra.transform.stft.synthesis(Y, L, L, zp_front=L // 2, zp_back=L // 2).T

    # Calculate MSE
    ref = np.moveaxis(separate_recordings, 1, 2)
    y_aligned = y[:, L // 2 : ref.shape[1] + L // 2]

    mse = np.mean((ref[:, : y_aligned.shape[1], 0] - y_aligned) ** 2)
    ref_var = np.var(np.concatenate(ref[:, : y_aligned.shape[1], 0]))

    print(
        "%s with a %d frame length: Relative MSE (expected less than %.e)"
        % (algo, L, max_mse),
        mse / ref_var,
    )
    assert (mse / ref_var) < max_mse


@pytest.mark.parametrize("block", L)
def test_bss_auxiva_laplace(block):
    freq_bss(algo="auxiva", L=block, model="laplace")


@pytest.mark.parametrize("block", L)
def test_bss_auxiva_gauss(block):
    freq_bss(algo="auxiva", L=block, model="gauss")


@pytest.mark.parametrize("n_src", [1, 2, 3])
def test_auxiva_init_eig(n_src):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((33, 3, 3)) + 1j * rng.standard_normal((33, 3, 3))
    S = rng.standard_normal((200, 33, 3)) + 1j * rng.standard_normal((200, 33, 3))
    X = np.einsum("fcs,tfs->tfc", A, S)

    _, W = pra.bss.auxiva(
        X,
        n_src=n_src,
        n_iter=0,
        init_eig=True,
        proj_back=False,
        return_filters=True,
    )

    # the initial outputs are the principal components of the input
    Cx = np.einsum("tfc,tfd->fcd", X, np.conj(X)) / X.shape[0]
    Cy = W @ Cx @ np.conj(W).swapaxes(1, 2)
    largest = np.linalg.eigvalsh(Cx)[:, -n_src:]
    expected = np.eye(n_src) * largest[:, None, :]
    np.testing.assert_allclose(Cy, expected, atol=1e-8 * largest.max())


@pytest.mark.parametrize("block", L)
def test_bss_ilrma(block):
    freq_bss(algo="ilrma", L=block)


@pytest.mark.parametrize("block", L)
def test_bss_sparse_auxiva_laplace(block):
    freq_bss(algo="sparseauxiva", L=block, model="laplace")


@pytest.mark.parametrize("block", L)
def test_bss_sparse_auxiva_gauss(block):
    freq_bss(algo="sparseauxiva", L=block, model="gauss")


@pytest.mark.parametrize("block", L)
def test_bss_overiva(block):
    freq_bss(algo="overiva", L=block)


@pytest.mark.parametrize("block", L)
def test_bss_fastmnmf(block):
    freq_bss(algo="fastmnmf", L=block)


@pytest.mark.parametrize("block", L)
def test_bss_fastmnmf2(block):
    freq_bss(algo="fastmnmf2", L=block)


if __name__ == "__main__":
    pytest.main([__file__])
