"""
Offline Blind Source Separation example

Demonstrate the performance of different blind source separation (BSS) algorithms:

1) Independent Vector Analysis based on auxiliary function (AuxIVA)
The method implemented is described in the following publication

    N. Ono, *Stable and fast update rules for independent vector analysis based
    on auxiliary function technique*, Proc. IEEE, WASPAA, 2011.

2) Independent Low-Rank Matrix Analysis (ILRMA)
The method implemented is described in the following publications

    D. Kitamura, N. Ono, H. Sawada, H. Kameoka, H. Saruwatari, *Determined blind
    source separation unifying independent vector analysis and nonnegative matrix
    factorization*, IEEE/ACM Trans. ASLP, vol. 24, no. 9, pp. 1626-1641, September 2016

    D. Kitamura, N. Ono, H. Sawada, H. Kameoka, and H. Saruwatari *Determined Blind
    Source Separation with Independent Low-Rank Matrix Analysis*, in Audio Source Separation,
    S. Makino, Ed. Springer, 2018, pp.  125-156.

3) Sparse Independent Vector Analysis based on auxiliary function (SparseAuxIVA)
The method implemented is described in the following publication

    J. Jansky, Z. Koldovsky, and N. Ono *A computationally cheaper method for blind speech
    separation based on AuxIVA and incomplete demixing transform*, Proc. IEEE, IWAENC, 2016.

4) Fast Multichannel Nonnegative Matrix Factorization (FastMNMF)
The method implemented is described in the following publication

    K. Sekiguchi, A. A. Nugraha, Y. Bando, K. Yoshii, *Fast Multichannel Source
    Separation Based on Jointly Diagonalizable Spatial Covariance Matrices*, EUSIPCO, 2019.

5) Fast Multichannel Nonnegative Matrix Factorization 2 (FastMNMF2)
The method implemented is described in the following publication

    K. Sekiguchi, Y. Bando, A. A. Nugraha, K. Yoshii, T. Kawahara, *Fast Multichannel Nonnegative
    Matrix Factorization With Directivity-Aware Jointly-Diagonalizable Spatial
    Covariance Matrices for Blind Source Separation*, IEEE/ACM TASLP, 2020.

All the algorithms work in the STFT domain. The test files were extracted from the
`CMU ARCTIC <http://www.festvox.org/cmu_arctic/>`_ corpus.

Depending on the input arguments running this script will do these actions:

1. Separate the sources.
2. Show a plot of the clean and separated spectrograms
3. Show a plot of the SDR and SIR as a function of the number of iterations.
4. Create a `play(ch)` function that can be used to play the `ch` source (if you are in ipython say).
5. Save the separated sources as .wav files
6. Show a GUI where mixed signals and the separated sources can be played

This script requires the `mir_eval` to run, and `tkinter` and `sounddevice` packages for the GUI option.
"""

import time

import numpy as np
from mir_eval.separation import bss_eval_sources
from scipy.io import wavfile

# We concatenate a few samples to make them long enough
wav_files = [
    [
        "examples/input_samples/cmu_arctic_us_axb_a0004.wav",
        "examples/input_samples/cmu_arctic_us_axb_a0005.wav",
        "examples/input_samples/cmu_arctic_us_axb_a0006.wav",
    ],
    [
        "examples/input_samples/cmu_arctic_us_aew_a0001.wav",
        "examples/input_samples/cmu_arctic_us_aew_a0002.wav",
        "examples/input_samples/cmu_arctic_us_aew_a0003.wav",
    ],
]

if __name__ == "__main__":
    choices = ["ilrma", "auxiva", "sparseauxiva", "fastmnmf", "fastmnmf2"]

    import argparse

    parser = argparse.ArgumentParser(
        description="Demonstration of blind source separation using "
        "IVA, ILRMA, sparse IVA, FastMNMF, or FastMNMF2."
    )
    parser.add_argument("-b", "--block", type=int, default=2048, help="STFT block size")
    parser.add_argument(
        "-a",
        "--algo",
        type=str,
        default=choices[0],
        choices=choices,
        help="Chooses BSS method to run",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Creates a small GUI for easy playback of the sound samples",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Saves the output of the separation to wav files",
    )
    args = parser.parse_args()

    if args.gui:
        # avoids a bug with tkinter and matplotlib
        import matplotlib

        matplotlib.use("TkAgg")

    import pyroomacoustics as pra

    # Prepare one-shot STFT
    L = args.block
    hop = L // 2
    win_a = pra.hann(L)
    win_s = pra.transform.stft.compute_synthesis_window(win_a, hop)

    # Create a 3D shoebox geometry
    fs = 16000
    room_dim = [8.0, 9.0, 3.0]
    geom = pra.ShoeBoxGeometry(room_dim, materials=pra.Material(0.35))

    # Load source signals
    signals = [
        np.concatenate([wavfile.read(f)[1].astype(np.float32) for f in source_files])
        for source_files in wav_files
    ]
    delays = [1.0, 0.0]
    sources = [[2.5, 3.0, 1.5], [2.5, 6.0, 1.5]]
    mics = [[6.5, 4.49, 1.5], [6.5, 4.51, 1.5]]

    # Compute RIRs and render both the noisy mix and per-source premix
    result = pra.compute_rir(
        geom,
        fs=fs,
        sources=sources,
        mics=mics,
        ism=pra.ISMConfig(max_order=15),
    )
    render_res = result.render(
        signals,
        delays=delays,
        noise=pra.WhiteNoise(rms=np.sqrt(1e-8)),
        seed=0,
        return_details=True,
    )
    separate_recordings = render_res.premix  # shape (n_sources, n_mics, n_samples)
    mics_signals = render_res.mix  # shape (n_mics, n_samples)

    # Monitor convergence
    ref = np.moveaxis(separate_recordings, 1, 2)
    SDR, SIR = [], []

    def convergence_callback(Y):
        global SDR, SIR
        y = pra.transform.stft.synthesis(Y, L, hop, win=win_s)
        y = y[L - hop :, :].T
        m = np.minimum(y.shape[1], ref.shape[1])
        sdr, sir, sar, perm = bss_eval_sources(ref[:, :m, 0], y[:, :m])
        SDR.append(sdr)
        SIR.append(sir)

    # STFT analysis
    X = pra.transform.stft.analysis(mics_signals.T, L, hop, win=win_a)

    t_begin = time.perf_counter()

    # Start BSS
    bss_type = args.algo
    if bss_type == "auxiva":
        Y = pra.bss.auxiva(X, n_iter=30, proj_back=True, callback=convergence_callback)
    elif bss_type == "ilrma":
        Y = pra.bss.ilrma(
            X, n_iter=30, n_components=2, proj_back=True, callback=convergence_callback
        )
    elif bss_type == "fastmnmf":
        Y = pra.bss.fastmnmf(
            X, n_iter=30, n_components=2, n_src=2, callback=convergence_callback
        )
    elif bss_type == "fastmnmf2":
        Y = pra.bss.fastmnmf2(
            X, n_iter=30, n_components=2, n_src=2, callback=convergence_callback
        )
    elif bss_type == "sparseauxiva":
        ratio = 0.35
        average = np.abs(np.mean(np.mean(X, axis=2), axis=0))
        k = np.int_(average.shape[0] * ratio)
        S = np.sort(np.argpartition(average, -k)[-k:])
        Y = pra.bss.sparseauxiva(
            X, S, n_iter=30, proj_back=True, callback=convergence_callback
        )

    t_end = time.perf_counter()
    print(f"Time for BSS: {t_end - t_begin:.2f} s")

    # STFT synthesis
    y = pra.transform.stft.synthesis(Y, L, hop, win=win_s)

    # Compare SDR and SIR
    y = y[L - hop :, :].T
    m = np.minimum(y.shape[1], ref.shape[1])
    sdr, sir, sar, perm = bss_eval_sources(ref[:, :m, 0], y[:, :m])
    print("SDR:", sdr)
    print("SIR:", sir)

    # Plot results
    import matplotlib.pyplot as plt

    plt.figure()
    plt.subplot(2, 2, 1)
    plt.specgram(ref[0, :, 0], NFFT=1024, Fs=fs)
    plt.title("Source 0 (clean)")

    plt.subplot(2, 2, 2)
    plt.specgram(ref[1, :, 0], NFFT=1024, Fs=fs)
    plt.title("Source 1 (clean)")

    plt.subplot(2, 2, 3)
    plt.specgram(y[perm[0], :], NFFT=1024, Fs=fs)
    plt.title("Source 0 (separated)")

    plt.subplot(2, 2, 4)
    plt.specgram(y[perm[1], :], NFFT=1024, Fs=fs)
    plt.title("Source 1 (separated)")

    plt.tight_layout(pad=0.5)

    plt.figure()
    a = np.array(SDR)
    b = np.array(SIR)
    plt.plot(
        np.arange(a.shape[0]) * 10, a[:, 0], label="SDR Source 0", c="r", marker="*"
    )
    plt.plot(
        np.arange(a.shape[0]) * 10, a[:, 1], label="SDR Source 1", c="r", marker="o"
    )
    plt.plot(
        np.arange(b.shape[0]) * 10, b[:, 0], label="SIR Source 0", c="b", marker="*"
    )
    plt.plot(
        np.arange(b.shape[0]) * 10, b[:, 1], label="SIR Source 1", c="b", marker="o"
    )
    plt.legend()

    plt.tight_layout(pad=0.5)

    # GUI
    if not args.gui:
        plt.show()
    else:
        plt.show(block=False)

    if args.save:
        wavfile.write(
            "bss_iva_mix.wav",
            fs,
            pra.normalize(mics_signals[0, :], bits=16).astype(np.int16),
        )
        for i, sig in enumerate(y):
            wavfile.write(
                f"bss_iva_source{i + 1}.wav",
                fs,
                pra.normalize(sig, bits=16).astype(np.int16),
            )

    if args.gui:
        from tkinter import Button, Label, Tk

        import sounddevice as sd

        class PlaySoundGUI(object):
            def __init__(self, master, fs, mix, sources):
                self.master = master
                self.fs = fs
                self.mix = mix
                self.sources = sources
                master.title("A simple GUI")

                self.label = Label(master, text="This is our first GUI!")
                self.label.pack()

                self.mix_button = Button(
                    master, text="Mix", command=lambda: self.play(self.mix)
                )
                self.mix_button.pack()

                self.buttons = []
                for i, source in enumerate(self.sources):
                    self.buttons.append(
                        Button(
                            master,
                            text="Source " + str(i + 1),
                            command=lambda src=source: self.play(src),
                        )
                    )
                    self.buttons[-1].pack()

                self.stop_button = Button(master, text="Stop", command=sd.stop)
                self.stop_button.pack()

                self.close_button = Button(master, text="Close", command=master.quit)
                self.close_button.pack()

            def play(self, src):
                sd.play(pra.normalize(src) * 0.75, samplerate=self.fs, blocking=False)

        root = Tk()
        my_gui = PlaySoundGUI(root, fs, mics_signals[0, :], y)
        root.mainloop()
