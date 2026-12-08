import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def trinicon(
    signals,
    w0=None,
    filter_length=1024,
    block_length=None,
    n_blocks=8,
    alpha_on=None,
    j_max=10,
    delta_max=1e-4,
    sigma2_0=1e-6,
    mu=0.003,
    lambd_a=0.2,
    return_filters=False,
):
    """
    Implementation of the TRINICON Blind Source Separation algorithm as described in

    R. Aichner, H. Buchner, F. Yan, and W. Kellermann  *A real-time
    blind source separation scheme and its application to reverberant and noisy
    acoustic environments*,  Signal Processing, 86(6), 1260-1277.
    doi:10.1016/j.sigpro.2005.06.022, 2006. `[pdf] <http://www.buchner-net.com/lnt2006_19.pdf>`_

    Specifically, adaptation of the broadband block-online algorithm with
    row-wise Sylvester constraint (SCR).

    The implementation is hard-coded for 2 output channels.

    Parameters
    ----------
    signals: ndarray (nchannels, nsamples)
        The microphone input signals (time domain)
    w0: ndarray (nchannels, nsources, filter_length), optional
        Optional initial value for the demixing filters
    filter_length: int, optional
        The length of the demixing filters (default 1024); if w0 is provided,
        this option is ignored
    block_length: int, optional
        Offline block length (default 2x filter_length)
    n_blocks: int, optional
        Number of offline blocks processed at once (default 8)
    alpha_on: int, optional
        Online overlap factor (default ``n_blocks``)
    j_max: int, optional
        Number of offline iterations (default 10)
    delta_max: float, optional
        Regularization parameter setting the maximum value of the dynamic
        regularization term for normalized mean block power (default 1e-4)
    sigma2_0: float, optional
        Regularization parameter setting the reference power scale in the
        exponential regularization term (default 1e-6)
    mu: float, optional
        Offline update step size (default 0.003)
    lambd_a: float, optional
        Online forgetting factor (default 0.2)
    return_filters: bool
        If true, the function will return the demixing matrix too (default False)

    Returns
    -------
    ndarray
        Returns an (nsources, nsamples) array. Also returns
        the demixing matrix (nchannels, nsources, filter_length)
        if ``return_filters`` keyword is True.
    """
    signals = np.asarray(signals, dtype=np.float64)
    if signals.ndim != 2 or signals.shape[0] < 2:
        raise ValueError("signals must be a 2D array with at least 2 channels.")

    P, S_orig = signals.shape  # number of microphones, input length
    Q = 2  # number of output channels

    # Initialize demixing filters
    if w0 is None:
        L = int(filter_length)
        w = np.zeros((P, Q, L), dtype=np.float64)
        w[: P // 2, 0, L // 2] = 1.0
        w[P // 2 :, 1, L // 2] = 1.0
    else:
        w = np.array(w0, dtype=np.float64, copy=True)
        if w.ndim != 3 or w.shape[0] != P or w.shape[1] != Q:
            raise ValueError(f"w0 must have shape ({P}, {Q}, filter_length).")
        L = w.shape[2]

    if L < 1:
        raise ValueError("filter_length must be >= 1.")

    # Normalize input amplitude internally so dynamic regularization is scale-invariant
    scale = np.max(np.abs(signals)) if S_orig > 0 else 0.0
    if scale == 0.0:
        y = np.zeros((Q, S_orig), dtype=np.float64)
        return (y, w) if return_filters else y

    signals_norm = signals / scale

    K = int(n_blocks)  # Number of successive offline blocks processed at once
    N = 2 * L if block_length is None else int(block_length)
    alpha_on = K if alpha_on is None else int(alpha_on)
    if K < 1 or N < 1 or alpha_on < 1:
        raise ValueError("n_blocks, block_length, and alpha_on must be >= 1.")

    # Online block spans K non-overlapping offline blocks of length N
    N_online = K * N
    x_len = N_online + L
    hop = max(1, N_online // alpha_on)

    # Pad with zeros to a whole number of online hops
    rem = S_orig % hop
    if rem != 0:
        signals_norm = np.concatenate(
            (signals_norm, np.zeros((P, hop - rem), dtype=np.float64)), axis=1
        )

    S = signals_norm.shape[1]
    M = S // hop
    y = np.zeros((Q, S), dtype=np.float64)

    # Precompute fast FFT lengths for overlap-save filtering, cross-correlation, and gradient
    n_fft_y = next_fast_len(x_len)
    n_fft_r = next_fast_len(max(N + L - 1, 2 * L - 1))
    n_fft_dw = next_fast_len(3 * L - 2) if L > 1 else 1
    eps = np.finfo(np.float64).eps

    for m in range(1, M + 1):
        end = m * hop
        start = end - x_len
        if start >= 0:
            x = signals_norm[:, start:end]
        else:
            x = np.zeros((P, x_len), dtype=np.float64)
            x[:, -end:] = signals_norm[:, :end]

        # Transform input chunk once per online block
        Xf = rfft(x, n=n_fft_y, axis=1)  # (P, F_y)

        # Initialize offline filters from previous online state
        w_new = w.copy()

        # Skip adaptation on zero-padded prefix blocks when the signal spans a full online block
        if start >= 0 or S_orig < x_len:
            for _ in range(j_max):
                # Overlap-save filtering: indices [L : x_len] give N_online alias-free samples
                Wf = rfft(w_new, n=n_fft_y, axis=2)  # (P, Q, F_y)
                Yf = np.einsum("pf,pqf->qf", Xf, Wf)
                y_c = irfft(Yf, n=n_fft_y, axis=1)[:, L:x_len]  # (Q, N_online)

                # Partition into K non-overlapping blocks of length N
                y_blocks = y_c.reshape(Q, K, N)

                # Mean power per block and dynamic exponential regularization
                sigma2 = np.mean(y_blocks**2, axis=2)  # (Q, K)
                denom = sigma2 + eps
                if delta_max > 0.0:
                    denom = denom + delta_max * np.exp(-sigma2 / sigma2_0)

                # Normalized cross-correlations across all K blocks:
                # r21[i, k + (L-1)] = (1/N) * sum_n y1[n + k] * y0[n] for k = -(L-1)..(L-1)
                Y1f = rfft(y_blocks[1], n=n_fft_r, axis=1)
                Y0f = rfft(y_blocks[0], n=n_fft_r, axis=1)
                r_circ = irfft(Y1f * np.conj(Y0f), n=n_fft_r, axis=1) / N
                if L > 1:
                    r21 = np.concatenate((r_circ[:, -(L - 1) :], r_circ[:, :L]), axis=1)
                else:
                    r21 = r_circ[:, :1]
                r12 = r21[:, ::-1]

                # Average normalized cross-correlations over K blocks before convolving
                # (valid by linearity of convolution with w_new)
                R_avg = np.stack(
                    (
                        np.mean(r21 / denom[0, :, None], axis=0),
                        np.mean(r12 / denom[1, :, None], axis=0),
                    ),
                    axis=0,
                )  # (Q, 2L - 1)

                # Row-wise Sylvester constraint (SCR) gradient update
                Rf = rfft(R_avg, n=n_fft_dw, axis=1)  # (Q, F_dw)
                Wrev_f = rfft(w_new[:, ::-1, ::-1], n=n_fft_dw, axis=2)  # (P, Q, F_dw)
                dw_full = irfft(Rf[None, :, :] * Wrev_f, n=n_fft_dw, axis=2)
                delta_w = dw_full[:, :, L - 1 : 2 * L - 1][:, :, ::-1]

                w_new = w_new - mu * delta_w

        # Online exponential smoothing update
        w = lambd_a * w + (1.0 - lambd_a) * w_new

        # Compute output hop using updated online filters
        Wf = rfft(w, n=n_fft_y, axis=2)
        Yf = np.einsum("pf,pqf->qf", Xf, Wf)
        y_hop = irfft(Yf, n=n_fft_y, axis=1)[:, x_len - hop : x_len]
        y[:, (m - 1) * hop : m * hop] = y_hop

    y = y[:, :S_orig] * scale

    if return_filters:
        return y, w
    else:
        return y
