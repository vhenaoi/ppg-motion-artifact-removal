import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from scipy import signal as sgn
from scipy.signal import (
    filtfilt, lfilter, firwin2, freqz, find_peaks, welch
)
from scipy.signal import firwin, lfilter, correlate, find_peaks
from multiprocessing import Pool
import multiprocessing

def DCremoval(fs):
    """
    Design a simple IIR high-pass filter for DC removal.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    b_iir : np.ndarray
        Numerator coefficients of the filter.
    a_iir : np.ndarray
        Denominator coefficients of the filter.
    """
    # Filter definition: H(z) = (1 - z^-1) / (1 - 0.992 z^-1)
    b_iir = np.array([1.0, -1.0])
    a_iir = np.array([1.0, -0.992])
    r = 0.992

    # Approximate cutoff frequency
    fc_approx = -np.log(r) * fs / (2 * np.pi)
    print(f"Approx. -3 dB cutoff of the IIR high-pass (r={r}): {fc_approx:.5f} Hz")

    return b_iir, a_iir


def design_hamming_fir(fs, numtaps, passband_hz, stop_hz):
    """
    Design a Hamming-window FIR filter using firwin2.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz.
    numtaps : int
        Number of filter taps.
    passband_hz : float
        Passband frequency in Hz.
    stop_hz : float
        Stopband frequency in Hz.

    Returns
    -------
    taps : np.ndarray
        FIR filter coefficients.
    """
    nyquist = fs / 2.0
    if stop_hz >= nyquist:
        raise ValueError("stop_hz must be < Nyquist (fs/2).")

    # Frequency and gain specifications
    freqs = [0.0,
             passband_hz,
             (passband_hz + stop_hz) / 2.0,
             stop_hz,
             nyquist]
    gains = [1.0, 1.0, 0.5, 0.1, 0.0]

    taps = firwin2(numtaps, freqs, gains, fs=fs, window=('hamming',))
    return taps


def estimate_period_via_autocorr(x, fs, min_freq=0.5, max_freq=4.0, smooth=None):
    """
    Estimate dominant period of a quasi-periodic signal using autocorrelation.

    Parameters
    ----------
    x : array-like
        Input signal.
    fs : float
        Sampling frequency in Hz.
    min_freq : float, optional
        Minimum frequency of interest (default=0.5 Hz).
    max_freq : float, optional
        Maximum frequency of interest (default=4.0 Hz).
    smooth : int or None, optional
        Window size for optional smoothing of the autocorrelation.

    Returns
    -------
    period_samples : int or None
        Estimated period in samples.
    period_seconds : float or None
        Estimated period in seconds.
    ac : np.ndarray
        Autocorrelation sequence.
    lags : np.ndarray
        Array of lag indices.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 10:
        raise ValueError("Signal too short to estimate period.")

    # Remove mean to improve autocorrelation peak detection
    x = x - np.mean(x)

    # Compute autocorrelation
    corr = np.correlate(x, x, mode='full')
    mid = len(corr) // 2
    ac = corr[mid:]  # Non-negative lags

    # Normalize autocorrelation (ac[0] = variance)
    if ac[0] != 0:
        ac = ac / ac[0]

    # Restrict search range
    min_lag = int(np.floor(fs / max_freq))
    max_lag = int(np.ceil(fs / min_freq))
    min_lag = max(1, min_lag)  # Avoid lag 0
    max_lag = min(len(ac) - 1, max_lag)

    # Optional smoothing
    if smooth and smooth > 1:
        from scipy.ndimage import uniform_filter1d
        ac_search = uniform_filter1d(ac[min_lag:max_lag + 1], size=smooth)
    else:
        ac_search = ac[min_lag:max_lag + 1]

    # Peak detection
    peaks, _ = find_peaks(ac_search, height=0)
    if peaks.size > 0:
        # Choose the strongest peak
        peak_idx_rel = peaks[np.argmax(ac_search[peaks])]
        peak_lag = peak_idx_rel + min_lag
        period_samples = int(round(peak_lag))
        period_seconds = period_samples / fs
        return period_samples, period_seconds, ac, np.arange(len(ac))
    else:
        # Fallback to PSD estimation if autocorrelation fails
        f, Pxx = welch(x, fs=fs, nperseg=min(1024, len(x)))
        band_mask = (f >= min_freq) & (f <= max_freq)
        if np.any(band_mask):
            fband = f[band_mask]
            Pband = Pxx[band_mask]
            f_dom = fband[np.argmax(Pband)]
            period_seconds = 1.0 / f_dom
            period_samples = int(round(period_seconds * fs))
            return period_samples, period_seconds, ac, np.arange(len(ac))
        else:
            return None, None, ac, np.arange(len(ac))

def generate_rect_pulse_train_from_peaks(peaks_idx, length_samples, width_samples, bipolar=False):
    """
    Generate a rectangular pulse train from peak indices.

    Parameters
    ----------
    peaks_idx : array-like
        Indices where pulses are centered.
    length_samples : int
        Total length of the output signal in samples.
    width_samples : int
        Width of each pulse in samples.

    Returns
    -------
    train : np.ndarray
        Binary pulse train signal.
    """
    train = np.zeros(length_samples, dtype=float)
    half_width = int(round(width_samples / 2))
    for p in peaks_idx:
        start = max(0, p - half_width)
        stop = min(length_samples, p + half_width + 1)
        train[start:stop] = 1.0
    if bipolar:
        train = 2 * train - 1  # 1/0 -> 1/-1
    return train

def generate_reference_from_signal(ir_signal, fs,
                                   min_freq=0.5, max_freq=4.0,
                                   pulse_width_frac=0.25,
                                   segment_mode=True, segment_len_sec=60):
    """
    Generate a rectangular pulse reference signal for cICA from a preprocessed IR signal.

    Parameters
    ----------
    ir_signal : array-like
        Preprocessed IR signal (already filtered and DC removed).
    fs : float
        Sampling frequency in Hz.
    min_freq : float, optional
        Minimum frequency for period estimation (default=0.5 Hz).
    max_freq : float, optional
        Maximum frequency for period estimation (default=4.0 Hz).
    pulse_width_frac : float, optional
        Fraction of estimated period used as pulse width (default=0.25).
    segment_mode : bool, optional
        If True, estimate period and build reference segment by segment.
        If False, use the entire signal at once.
    segment_len_sec : int, optional
        Length of each segment in seconds (default=60).

    Returns
    -------
    ref_total : np.ndarray
        Generated rectangular pulse reference signal (same length as ir_signal).
    period_samples_final : int or None
        Estimated period in samples. None if estimation fails.
    """
    x = np.asarray(ir_signal, dtype=float)
    N = len(x)
    if N == 0:
        return np.array([]), None

    if not segment_mode:
        # Global estimation mode
        period_samples, period_s, _, _ = estimate_period_via_autocorr(
            x, fs, min_freq, max_freq, smooth=5
        )
        if period_s is None:
            raise RuntimeError("Could not estimate period from signal.")

        # Minimum distance between peaks to avoid duplicates
        min_peak_distance = int(round(0.6 * period_samples))

        # Peak detection thresholds based on median absolute deviation (MAD)
        mad = np.median(np.abs(x - np.median(x))) + 1e-12
        min_height = np.median(x) + 0.5 * mad
        peaks, _ = find_peaks(
            x,
            distance=min_peak_distance,
            height=min_height,
            prominence=0.2 * np.std(x)
        )

        if peaks.size == 0:
            # Fallback: uniformly generate pulses using estimated period
            starts = np.arange(0, N, period_samples).astype(int)
            width_samples = max(1, int(round(pulse_width_frac * period_samples)))
            ref = np.zeros(N, dtype=float)
            for s in starts:
                e = min(N, s + width_samples)
                ref[s:e] = 1.0
            return ref, period_samples
        else:
            # Build rectangular pulses centered at detected peaks
            width_samples = max(1, int(round(pulse_width_frac * period_samples)))
            ref = generate_rect_pulse_train_from_peaks(peaks, N, width_samples)
            return ref, period_samples

    else:
        # Segment-by-segment processing mode
        seg_len = int(round(segment_len_sec * fs))
        n_segments = int(np.ceil(N / seg_len))
        ref_total = np.zeros(N, dtype=float)
        estimated_periods = []

        for s in range(n_segments):
            start = s * seg_len
            stop = min(start + seg_len, N)
            x_seg = x[start:stop]

            if len(x_seg) < 10:
                continue

            period_samples, period_s, _, _ = estimate_period_via_autocorr(
                x_seg, fs, min_freq, max_freq, smooth=5
            )
            if period_samples is None:
                continue  # Skip segment if period estimation fails

            estimated_periods.append(period_samples)

            # Detect peaks in the current segment
            min_peak_distance = max(1, int(round(0.6 * period_samples)))
            mad = np.median(np.abs(x_seg - np.median(x_seg))) + 1e-12
            min_height = np.median(x_seg) + 0.5 * mad
            peaks, _ = find_peaks(
                x_seg,
                distance=min_peak_distance,
                height=min_height,
                prominence=0.2 * np.std(x_seg)
            )

            if peaks.size == 0:
                # Fallback: uniform pulses within the segment
                starts = np.arange(0, len(x_seg), period_samples).astype(int)
                width_samples = max(1, int(round(pulse_width_frac * period_samples)))
                ref_seg = np.zeros(len(x_seg), dtype=float)
                for ss in starts:
                    e = min(len(x_seg), ss + width_samples)
                    ref_seg[ss:e] = 1.0
            else:
                # Pulses centered at detected peaks
                width_samples = max(1, int(round(pulse_width_frac * period_samples)))
                ref_seg = generate_rect_pulse_train_from_peaks(peaks, len(x_seg), width_samples)

            ref_total[start:stop] = ref_seg

        # Use median period across segments as representative
        period_samples_final = (
            int(np.median(estimated_periods)) if len(estimated_periods) > 0 else None
        )
        return ref_total, period_samples_final

def add_synthetic_ma(clean_signal, ma_signal, snr_db=0):
    """
    Add synthetic motion artifact (MA) to a clean PPG signal with a target SNR.

    Parameters
    ----------
    clean_signal : np.ndarray
        Clean PPG signal.
    ma_signal : np.ndarray
        Motion artifact signal to be added.
    snr_db : float, optional
        Desired signal-to-noise ratio (SNR) in dB (default=0).

    Returns
    -------
    mixed_signal : np.ndarray
        Resulting PPG signal with synthetic motion artifact added.
    lambda_factor : float
        Scaling factor applied to the motion artifact to achieve the target SNR.
    """
    rms_signal = np.sqrt(np.mean(clean_signal ** 2))
    rms_ma = np.sqrt(np.mean(ma_signal ** 2))

    # Convert SNR from dB to linear scale
    snr_linear = 10 ** (snr_db / 20)
    lambda_factor = rms_signal / (snr_linear * rms_ma)

    mixed_signal = clean_signal + lambda_factor * ma_signal
    return mixed_signal, lambda_factor

def extract_motion_artifact(original_signal, recovered_signal):
    """
    Extract the motion artifact component by subtracting 
    the recovered clean signal from the original signal.

    Parameters
    ----------
    original_signal : np.ndarray
        Original corrupted signal (clean + motion artifact).
    recovered_signal : np.ndarray
        Recovered clean signal.

    Returns
    -------
    motion_artifact : np.ndarray
        Estimated motion artifact component.
    """
    return original_signal - recovered_signal

def calculate_snr(signal, noise):
    """
    Calculate the signal-to-noise ratio (SNR) in decibels.

    Parameters
    ----------
    signal : np.ndarray
        Clean or recovered signal.
    noise : np.ndarray
        Noise component (e.g., motion artifact).

    Returns
    -------
    snr_db : float
        Signal-to-noise ratio in dB.
    """
    rms_signal = np.sqrt(np.mean(signal ** 2))
    rms_noise = np.sqrt(np.mean(noise ** 2))
    snr_db = 20 * np.log10(rms_signal / (rms_noise + 1e-12))
    return snr_db

def compute_psd_welch(x, fs, nperseg=None, noverlap=None, nfft=None):
    """
    Compute the Power Spectral Density (PSD) of a signal using Welch's method.

    Parameters
    ----------
    x : np.ndarray
        Input signal.
    fs : float
        Sampling frequency in Hz.
    nperseg : int or None, optional
        Length of each segment for FFT (default = 4 * fs).
    noverlap : int or None, optional
        Number of overlapping samples (default = nperseg // 2).
    nfft : int or None, optional
        Number of FFT points (default = next power of 2 >= nperseg).

    Returns
    -------
    f : np.ndarray
        Frequency vector.
    Pxx : np.ndarray
        Power spectral density values.
    """
    if nperseg is None:
        nperseg = int(4 * fs)
    if noverlap is None:
        noverlap = nperseg // 2
    if nfft is None:
        nfft = 2 ** int(np.ceil(np.log2(nperseg)))

    f, Pxx = sgn.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="constant",
        scaling="density",
    )
    return f, Pxx

def evaluate_performance(original_signals, recovered_signals, clean_reference=None):
    """
    Evaluate performance of artifact removal algorithms.

    Metrics include RRMSE (Eq. 8 from reference paper), SNR improvements,
    and correlation with clean reference (if provided).

    Parameters
    ----------
    original_signals : list of np.ndarray
        List of original corrupted signals.
    recovered_signals : list of np.ndarray
        List of recovered clean signals.
    clean_reference : list of np.ndarray or None, optional
        Clean reference signals (for synthetic validation).
        If None, the recovered signals are used as reference.

    Returns
    -------
    rrmse_values : list of float
        Relative Root Mean Square Error values (%).
    snr_improvements : list of float
        SNR improvement values in dB.
    correlation_metrics : list of float
        Correlation coefficients with reference signals.
    performance_summary : dict
        Dictionary with mean and standard deviation of the metrics.
    """
    rrmse_values = []
    snr_improvements = []
    correlation_metrics = []

    for i, (original, recovered) in enumerate(zip(original_signals, recovered_signals)):
        # Select appropriate reference (synthetic or recovered)
        if clean_reference is not None and i < len(clean_reference):
            reference = clean_reference[i]
        else:
            reference = recovered

        # RRMSE calculation
        rms_error = np.sqrt(np.mean((reference - recovered) ** 2))
        rms_reference = np.sqrt(np.mean(reference ** 2))
        rrmse = (rms_error / (rms_reference + 1e-12)) * 100
        rrmse_values.append(rrmse)

        # Estimate motion artifact (original - recovered)
        ma_noise = original - recovered
        snr_original = calculate_snr(recovered, ma_noise)

        # SNR improvement
        if clean_reference is not None and i < len(clean_reference):
            # Synthetic case
            ma_in_original = original - clean_reference[i]
            snr_before = calculate_snr(clean_reference[i], ma_in_original)
            snr_after = calculate_snr(recovered, recovered - clean_reference[i])
            snr_improvement = snr_after - snr_before
        else:
            # Real case (approximation using variance)
            signal_power = np.var(recovered)
            noise_power = np.var(ma_noise)
            snr_improvement = 10 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12))

        snr_improvements.append(snr_improvement)

        # Correlation with clean reference (if available)
        if clean_reference is not None and i < len(clean_reference):
            corr = np.corrcoef(recovered, clean_reference[i])[0, 1]
            correlation_metrics.append(corr)

    # Summary statistics
    performance_summary = {
        "mean_rrmse": np.mean(rrmse_values),
        "std_rrmse": np.std(rrmse_values),
        "mean_snr_improvement": np.mean(snr_improvements),
        "std_snr_improvement": np.std(snr_improvements),
        "mean_correlation": np.mean(correlation_metrics) if correlation_metrics else None,
    }

    return rrmse_values, snr_improvements, correlation_metrics, performance_summary

def fft_lms_approx(reference_signal, mixed_signal, fs, block_size=256, mu=0.01):
    """
    Approximate FFT-based LMS (Frequency-Domain Least Mean Squares) adaptive filtering.

    Processes the signals in blocks, transforms to the frequency domain, adapts
    weights there, and reconstructs the signal in the time domain.

    Parameters
    ----------
    reference_signal : array-like
        Reference signal used for adaptive filtering.
    mixed_signal : array-like
        Mixed signal containing the desired signal and interference/noise.
    fs : float
        Sampling frequency of the signals (not used here but kept for compatibility).
    block_size : int, optional
        Number of samples per block for FFT processing (default: 256).
    mu : float, optional
        Step-size for frequency-domain adaptation (default: 0.01).

    Returns
    -------
    recovered : np.ndarray
        Recovered signal after FFT-LMS processing.
    """
    N = len(mixed_signal)
    recovered = np.zeros(N)

    for start in range(0, N - block_size, block_size):
        stop = start + block_size
        ref_block = reference_signal[start:stop]
        mix_block = mixed_signal[start:stop]

        # Transform block to frequency domain
        REF = np.fft.fft(ref_block)
        MIX = np.fft.fft(mix_block)

        # Frequency-domain adaptation (simple scaling)
        H = MIX / (REF + 1e-12)

        # Transform back to time domain
        y_block = np.fft.ifft(REF * H).real

        recovered[start:stop] = y_block

    return recovered


def plot_signals(time, master_labels, signals_dict,
                 title="Signals", sharex=True, color_dict=None,
                 figsize=None, alpha=0.8, truncate_to_time=True, welch=False):
    """
    Plot multiple signals according to master label order and available signals.

    Parameters
    ----------
    time : array-like
        Time vector for the x-axis.
    master_labels : list of str
        Full list of labels that defines the plotting order.
    signals_dict : dict
        Mapping from label to signal array.
    title : str, optional
        Figure title.
    sharex : bool, optional
        If True, subplots share the x-axis (default: True).
    color_dict : dict or None, optional
        Dictionary mapping label or keyword to matplotlib color.
    figsize : tuple or None, optional
        Figure size; if None, computed automatically based on number of signals.
    alpha : float, optional
        Transparency of plotted lines.
    truncate_to_time : bool, optional
        If True, truncate signals to match length of time vector.
    welch : bool, optional
        If True, x-axis is labeled as frequency (for PSD plots).
    """
    # Filter signals according to master_labels
    labels_to_plot = []
    data_to_plot = []
    missing = []

    for label in master_labels:
        if label in signals_dict:
            labels_to_plot.append(label)
            data_to_plot.append(signals_dict[label])
        else:
            missing.append(label)

    if not data_to_plot:
        raise ValueError("No signals in 'signals_dict' match the 'master_labels' list.")

    # Determine figure size
    n_signals = len(data_to_plot)
    figsize = figsize or (12, max(3, 3 * n_signals))
    fig, axes = plt.subplots(n_signals, 1, figsize=figsize, sharex=sharex)
    if n_signals == 1:
        axes = [axes]

    # Helper function for color lookup
    def lookup_color(label):
        if not color_dict:
            return None
        if label in color_dict:
            return color_dict[label]
        for key in color_dict:
            if key in label:
                return color_dict[key]
        return None

    time_len = len(time)

    for ax, sig, label in zip(axes, data_to_plot, labels_to_plot):
        sig_arr = np.asarray(sig)
        if truncate_to_time and sig_arr.ndim == 1:
            sig_arr = sig_arr[:time_len]
            x = time[:len(sig_arr)]
        else:
            x = time

        ax.plot(x, sig_arr, label=label, alpha=alpha, color=lookup_color(label))
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right")
        ax.grid(True)

    # Set xlabel and title
    if welch:
        axes[-1].set_xlabel("Frequency (Hz)")
        plt.xlim(0, 10)
    else:
        axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(title)
    plt.tight_layout()
    plt.show()

    if missing:
        print(f"Labels omitted (not available in signals_dict): {missing}")


def normalize_signal(x, eps=1e-12):
    """
    Normalize a signal to zero mean and unit RMS.

    Parameters
    ----------
    x : array-like
        Input signal.
    eps : float, optional
        Small constant to prevent division by zero.

    Returns
    -------
    x_norm : np.ndarray
        Normalized signal.
    rms : float
        Original RMS of the signal.
    """
    x = np.asarray(x, dtype=float).flatten()
    x = x - np.mean(x)
    rms = np.sqrt(np.mean(x**2)) + eps
    return x / rms, rms

def lms_adaptive_filter(reference_input, desired_signal,
                        mu_rel=0.05, filter_length=32, eps=1e-8,
                        leak=1e-6, max_abs_out=1e8, stop_on_explosion=True):
    """
    Robust normalized LMS (NLMS) adaptive filter with optional leak.

    Parameters
    ----------
    reference_input : array-like
        Reference input signal.
    desired_signal : array-like
        Desired signal to be tracked.
    mu_rel : float, optional
        Relative step-size (default: 0.05).
    filter_length : int, optional
        Number of filter taps (default: 32).
    eps : float, optional
        Small constant to avoid division by zero (default: 1e-8).
    leak : float, optional
        Leakage factor to prevent weight drift (default: 1e-6).
    max_abs_out : float, optional
        Maximum allowed output magnitude before stopping (default: 1e8).
    stop_on_explosion : bool, optional
        Whether to stop if filter diverges (default: True).

    Returns
    -------
    y_rescaled : np.ndarray
        Filter output scaled back to original signal RMS.
    e_rescaled : np.ndarray
        Error signal scaled back to original signal RMS.
    w : np.ndarray
        Final filter weights.
    mu : float
        Step-size used.
    mu_max_est : float
        Maximum estimated step-size.
    info : dict
        Additional information (RMS, step-size, explosion index if any).
    """
    u_raw = np.asarray(reference_input, dtype=float).flatten()
    d_raw = np.asarray(desired_signal, dtype=float).flatten()
    if u_raw.shape[0] != d_raw.shape[0]:
        raise ValueError("reference_input and desired_signal must have same length.")
    N = u_raw.shape[0]

    u_norm, u_rms = normalize_signal(u_raw)
    d_norm, d_rms = normalize_signal(d_raw)

    power_est = np.mean(u_norm**2) + eps
    mu_max_est = 1.0 / (filter_length * power_est + eps)
    mu = float(mu_rel) * mu_max_est
    mu = max(min(mu, 0.5 * mu_max_est), 1e-12)

    w = np.zeros(filter_length, dtype=float)
    y = np.zeros(N, dtype=float)
    e = np.zeros(N, dtype=float)
    pad = np.concatenate((np.zeros(filter_length - 1, dtype=float), u_norm))

    info = {"mu_max_est": float(mu_max_est), "mu_used": float(mu),
            "u_rms": float(u_rms), "d_rms": float(d_rms)}

    for n in range(N):
        u_vec = pad[n: n + filter_length][::-1]
        y[n] = np.dot(w, u_vec)
        e[n] = d_norm[n] - y[n]
        norm_u = np.dot(u_vec, u_vec) + eps
        w = (1.0 - leak) * w + (mu / norm_u) * e[n] * u_vec

        if (not np.isfinite(y[n])) or (not np.isfinite(w).all()) or \
           abs(y[n]) > max_abs_out or np.linalg.norm(w) > 1e12:
            info.update({"exploded_at": int(n), "y_val": float(y[n]),
                         "w_norm": float(np.linalg.norm(w))})
            if stop_on_explosion:
                y_rescaled = y[:n+1] * d_rms
                e_rescaled = e[:n+1] * d_rms
                return y_rescaled, e_rescaled, w, mu, mu_max_est, info
            else:
                break

    y_rescaled = y * d_rms
    e_rescaled = e * d_rms
    info.update({"exploded_at": None, "final_w_norm": float(np.linalg.norm(w))})
    return y_rescaled, e_rescaled, w, mu, mu_max_est, info


def calculate_rrmse(reference_signal, recovered_signal, n_monte_carlo=10, zero_tol=1e-12, min_rms_ref=1e-6, eps=1e-12):
    """
    Compute robust relative root mean square error (RRMSE) ignoring invalid samples.

    Parameters
    ----------
    reference_signal : array-like
        Ground-truth signal.
    recovered_signal : array-like
        Estimated or recovered signal.
    zero_tol : float, optional
        Threshold to ignore very small reference values (default: 1e-12).
    min_rms_ref : float, optional
        Minimum RMS required to compute RRMSE (default: 1e-6).
    eps : float, optional
        Small constant to avoid division by zero (default: 1e-12).

    Returns
    -------
    rrmse : float
        Relative RMS error in percent, or np.nan if not computable.
    info : dict
        Additional info including number of valid samples and RMS values.
    """
    ref = np.asarray(reference_signal, dtype=float).flatten()
    rec = np.asarray(recovered_signal, dtype=float).flatten()
    if ref.shape != rec.shape:
        raise ValueError("reference and recovered must have same length")

    mask = np.isfinite(ref) & np.isfinite(rec) & (np.abs(ref) > zero_tol)
    info = {"n_total": ref.size, "n_valid": int(mask.sum())}
    if mask.sum() == 0:
        info.update({"reason": "no_valid_samples"})
        return np.nan, info

    diff = ref[mask] - rec[mask]
    rms_err = np.sqrt(np.mean(diff**2))
    rms_ref = np.sqrt(np.mean(ref[mask]**2))

    info.update({"rms_err": float(rms_err), "rms_ref": float(rms_ref)})
    if rms_ref < min_rms_ref:
        info.update({"reason": "rms_ref_too_small"})
        return np.nan, info

    rrmse = (rms_err / (rms_ref + eps)) * 100.0

    abs_errors = np.abs(diff)
    percentile_threshold = calculate_adaptive_percentile(n_monte_carlo)
    threshold_value = np.percentile(abs_errors, percentile_threshold) 
    low_error_mask = abs_errors <= threshold_value

    if np.sum(low_error_mask) > 0:
        diff_best = diff[low_error_mask]
        ref_best = ref[mask][low_error_mask]
        
        rms_err_best = np.sqrt(np.mean(diff_best**2))
        rms_ref_best = np.sqrt(np.mean(ref_best**2))
        rrmse_bound = (rms_err_best / (rms_ref_best + eps)) * 100.0
    else:
        rrmse_bound = rrmse

    return rrmse,rrmse_bound, info

def constrained_ica_ppg(X, reference_signal, rho=1.0, xi=-0.8, max_iter=100, tol=1e-6, gamma=1.0, c=1.0, random_state=0, E_GV = 0.3750):
    """
    Temporally constrained ICA for extracting PPG-related component using Newton-like optimization.
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    r = np.asarray(reference_signal, dtype=float).flatten()
    if X.ndim != 2:
        raise ValueError("X must be 2D (n_channels, n_samples).")
    n_channels, n_samples = X.shape
    if len(r) != n_samples:
        raise ValueError("Reference length must match n_samples.")
    
    # Center X
    X_mean = np.mean(X, axis=1)[:, np.newaxis]
    X_c = X - X_mean
    
    # Whitening
    cov = np.cov(X_c)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    eps = 1e-12
    D = np.diag(1 / np.sqrt(eigvals + eps))
    W_whitening = D @ eigvecs.T
    x = W_whitening @ X_c
    
    # Normalize reference
    r = r - np.mean(r)
    std_r = np.std(r)
    if std_r > eps:
        r = r / std_r
    
    # Initialize w (unit norm)
    w = rng.normal(size=n_channels)
    w = w / np.linalg.norm(w)
    
    # Initialize Lagrange multipliers
    mu = 0.0
    lamb = 1.0
    
    for it in range(max_iter):
        y = w @ x
        # Compute negentropy terms
        G_y = np.log(np.cosh(y))
        E_Gy = np.mean(G_y)
        k = E_Gy - E_GV
        hat_rho = 2 * rho * k
        gp_y = np.tanh(y)
        gpp_y = 1 - gp_y**2
        J_prime_y = -hat_rho * gp_y
        # Expectations
        E_Jpx = np.mean(J_prime_y[:, np.newaxis] * x.T, axis=0)
        E_rx = np.mean(r[:, np.newaxis] * x.T, axis=0)
        E_yx = np.mean(y[:, np.newaxis] * x.T, axis=0)
        E_y2 = np.mean(y**2)
        # Denominator
        denom = 8 * lamb - hat_rho * np.mean(gpp_y)
        if abs(denom) < eps:
            denom = eps if denom >= 0 else -eps
        # Numerator
        numer = E_Jpx - mu * E_rx + 4 * lamb * (E_y2 - 1) * E_yx
        # Update delta_w
        delta_w = -gamma * denom * numer
        w += delta_w
        # Normalize w
        w = w / np.linalg.norm(w)
        # Compute constraints
        corr = np.mean(y * r)
        epsilon = -corr
        g = epsilon - xi
        h = E_y2 - 1
        # Update multipliers
        delta_mu = max(-mu, c * g)
        mu += delta_mu
        delta_lamb = c * h
        lamb += delta_lamb
        # Convergence check
        if np.max(np.abs(delta_w)) < tol:
            break
    if it % 10 == 0:
        print(f"Iter {it}: corr={corr:.3f}, g={g:.3f}, h={h:.3f}, mu={mu:.3f}, lamb={lamb:.3f}")
    # Reconstruct in original space
    w_orig = w @ W_whitening
    clean_component = w_orig @ X_c
    # Normalize
    clean_component -= np.mean(clean_component)
    std_cc = np.std(clean_component)
    if std_cc > eps:
        clean_component /= std_cc
    return clean_component, w_orig, W_whitening

def cica_ppg_separation(ppg_ch1, ppg_ch2, reference_signal):
    X = np.vstack([ppg_ch1, ppg_ch2])
    clean_component, w, _ = constrained_ica_ppg(X, reference_signal)
    return clean_component, w

def preprocess(ppg, fs=200):
    # Low-pass FIR
    numtaps = 101
    cutoff = 8 / (fs / 2.0)
    h = firwin(numtaps, cutoff, window='hamming')
    ppg_lp = lfilter(h, 1.0, ppg)
    # DC removal IIR
    b = [1, -1]
    a = [1, -0.992]
    ppg_pre = lfilter(b, a, ppg_lp)
    return ppg_pre

def generate_reference(ir_pre):
    # Autocorrelation
    auto = correlate(ir_pre, ir_pre, mode='full')
    lags = np.arange(-len(ir_pre) + 1, len(ir_pre))
    positive_lags = lags[lags > 0]
    auto_pos = auto[lags > 0]
    # Find first peak for period
    peaks, _ = find_peaks(auto_pos, prominence=0.1 * np.max(auto_pos))
    if len(peaks) == 0:
        peaks, _ = find_peaks(auto_pos)
    if len(peaks) == 0:
        raise ValueError("Could not detect period.")
    period = positive_lags[peaks[0]]
    # Rectangular pulse (50% duty)
    n = len(ir_pre)
    t = np.arange(n)
    ref = np.where((t % period) < (period / 2), 1.0, -1.0)  # Bipolar for better correlation
    # Normalize
    ref = (ref - np.mean(ref)) / np.std(ref) if np.std(ref) > 1e-12 else ref
    return ref

def adapt_filter(d, u):
    u = u.flatten()
    d = d.flatten()
    if np.std(u) < 1e-12:
        return np.zeros_like(d)
    scale = np.dot(d, u) / np.dot(u, u)
    y = scale * u
    return y

def plot_figure(clean_ch1, clean_ch2, ma_noise, reference_signal,s_db=-10, sp_db=11, st_db=1,
                 snr_range=None, n_monte_carlo=1000, fs=200,
                 filter_length=32, mu_rel=0.05, maf_window=5,
                 verbose=True):
    """
    Generate Figure 5: RRMSE vs SNR for different methods and calculate
    cICA-LMS Performance Bound using Monte Carlo simulations.

    Parameters
    ----------
    clean_ch1, clean_ch2 : array-like
        Clean PPG signals for channels 1 and 2.
    ma_noise : array-like
        Motion artifact segment to be added synthetically.
    reference_signal : array-like
        Reference signal (pulse train) used by cICA.
    snr_range : array-like or None, optional
        SNR values in dB (default: -10 to 10 dB in steps of 2).
    n_monte_carlo : int, optional
        Number of Monte Carlo runs (default: 1000).
    fs : float, optional
        Sampling frequency (default: 200 Hz).
    filter_length : int, optional
        Filter length for NLMS (default: 32).
    mu_rel : float, optional
        Relative step-size for NLMS (default: 0.05).
    maf_window : int, optional
        Window length for moving average filter (default: 5).
    verbose : bool, optional
        Print progress messages (default: True).

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure handle containing the plotted RRMSE curves.
    """
    if snr_range is None:
        snr_range = np.arange(s_db, sp_db, st_db)

    methods = ['cica', 'fft', 'maf', 'none']
    results_ch1 = {m: [] for m in methods}
    results_ch2 = {m: [] for m in methods}
    perf_bound_ch1 = []
    perf_bound_ch2 = []

    if verbose:
        print(f"Running Monte Carlo: SNR points={len(snr_range)}, MC runs={n_monte_carlo}")

    for snr_db in snr_range:
        if verbose:
            print(f"\nSNR = {snr_db} dB")

        # Initialize RRMSE containers
        rr_cica_ch1 = []
        rr_fft_ch1 = []
        rr_maf_ch1 = []
        rr_none_ch1 = []
        rr_cica_ch2 = []
        rr_fft_ch2 = []
        rr_maf_ch2 = []
        rr_none_ch2 = []

        for run in range(n_monte_carlo):
            try:
                # Generate mixed signals with synthetic motion artifact
                try:
                    mixed_ch1, _ = add_synthetic_ma(clean_ch1, ma_noise, snr_db=snr_db)
                    mixed_ch2, _ = add_synthetic_ma(clean_ch2, ma_noise, snr_db=snr_db)
                except Exception as e:
                    if run == 0 and verbose:
                        warnings.warn(f"add_synthetic_ma failed: {e}. Using additive MA fallback.")

                    def mix_fallback(clean, ma, snr_db_local):
                        p_clean = np.mean(clean**2)
                        p_ma = np.mean(ma**2) if np.any(np.isfinite(ma)) else 1.0
                        snr_lin = 10**(snr_db_local/10.0)
                        scale = np.sqrt(p_clean / (snr_lin * p_ma + 1e-12))
                        return clean + scale * ma, scale

                    mixed_ch1, _ = mix_fallback(clean_ch1, ma_noise, snr_db)
                    mixed_ch2, _ = mix_fallback(clean_ch2, ma_noise, snr_db)

                # cICA separation
                try:
                    cica_comp, _ = cica_ppg_separation(mixed_ch1, mixed_ch2, reference_signal)
                    if cica_comp.shape[0] != mixed_ch1.shape[0]:
                        cica_comp = np.resize(cica_comp, mixed_ch1.shape[0])
                except Exception as e:
                    if run == 0 and verbose:
                        warnings.warn(f"cica_ppg_separation failed: {e}. Using reference_signal as fallback.")
                    cica_comp = np.resize(reference_signal, mixed_ch1.shape[0])

                # Apply NLMS (cICA-LMS)
                try:
                    rec_cica_ch1, _, _, _, _, _ = lms_adaptive_filter(cica_comp, mixed_ch1,
                                                                     mu_rel=mu_rel, filter_length=filter_length)
                    rec_cica_ch2, _, _, _, _, _ = lms_adaptive_filter(cica_comp, mixed_ch2,
                                                                     mu_rel=mu_rel, filter_length=filter_length)
                    rr_cica_ch1.append(calculate_rrmse(clean_ch1, rec_cica_ch1,n_monte_carlo)[0])
                    rr_cica_ch2.append(calculate_rrmse(clean_ch2, rec_cica_ch2,n_monte_carlo)[0])
                except Exception as e:
                    rr_cica_ch1.append(np.nan)
                    rr_cica_ch2.append(np.nan)
                    if run == 0 and verbose:
                        warnings.warn(f"NLMS/cICA-LMS failed: {e}")

                # FFT-LMS
                try:
                    rec_fft_ch1 = fft_lms_approx(reference_signal, mixed_ch1, fs, block_size=256, mu=0.01)
                    rec_fft_ch2 = fft_lms_approx(reference_signal, mixed_ch2, fs, block_size=256, mu=0.01)
                    rr_fft_ch1.append(calculate_rrmse(clean_ch1, rec_fft_ch1,n_monte_carlo)[0])
                    rr_fft_ch2.append(calculate_rrmse(clean_ch2, rec_fft_ch2,n_monte_carlo)[0])
                except Exception:
                    rr_fft_ch1.append(np.nan)
                    rr_fft_ch2.append(np.nan)

                # Moving average filter
                rec_maf_ch1 = moving_average_filter(mixed_ch1, window_size=maf_window)
                rec_maf_ch2 = moving_average_filter(mixed_ch2, window_size=maf_window)
                rr_maf_ch1.append(calculate_rrmse(clean_ch1, rec_maf_ch1,n_monte_carlo)[0])
                rr_maf_ch2.append(calculate_rrmse(clean_ch2, rec_maf_ch2,n_monte_carlo)[0])

                # No processing
                rr_none_ch1.append(calculate_rrmse(clean_ch1, mixed_ch1,n_monte_carlo)[0])
                rr_none_ch2.append(calculate_rrmse(clean_ch2, mixed_ch2,n_monte_carlo)[0])

            except Exception as e:
                if verbose:
                    print(f"MC run error SNR {snr_db} run {run}: {e}")
                rr_cica_ch1.append(np.nan)
                rr_cica_ch2.append(np.nan)
                rr_fft_ch1.append(np.nan)
                rr_fft_ch2.append(np.nan)
                rr_maf_ch1.append(np.nan)
                rr_maf_ch2.append(np.nan)
                rr_none_ch1.append(np.nan)
                rr_none_ch2.append(np.nan)

        # Helper to compute mean and std safely ignoring NaNs
        def mean_std_safe(arr):
            arr = np.asarray(arr, dtype=float)
            if np.all(np.isnan(arr)):
                return np.nan, np.nan
            return np.nanmean(arr), np.nanstd(arr)

        # Compute mean RRMSE per method
        for method, rr_ch1, rr_ch2 in zip(methods,
                                          [rr_cica_ch1, rr_fft_ch1, rr_maf_ch1, rr_none_ch1],
                                          [rr_cica_ch2, rr_fft_ch2, rr_maf_ch2, rr_none_ch2]):
            results_ch1[method].append(mean_std_safe(rr_ch1)[0])
            results_ch2[method].append(mean_std_safe(rr_ch2)[0])

        # Compute Performance Bound (minimum RRMSE for cICA-LMS)
        #best_cica_ch1 = np.nanmin(rr_cica_ch1) if not np.all(np.isnan(rr_cica_ch1)) else np.nan
        #best_cica_ch2 = np.nanmin(rr_cica_ch2) if not np.all(np.isnan(rr_cica_ch2)) else np.nan
        best_cica_ch1 = np.nanpercentile(rr_cica_ch1, 5) if not np.all(np.isnan(rr_cica_ch1)) else np.nan
        best_cica_ch2 = np.nanpercentile(rr_cica_ch2, 5) if not np.all(np.isnan(rr_cica_ch2)) else np.nan
        perf_bound_ch1.append(best_cica_ch1)
        perf_bound_ch2.append(best_cica_ch2)

        if verbose:
            print(f" SNR {snr_db} -> cICA mean RRMSE ch1: {results_ch1['cica'][-1]:.3f}, best {best_cica_ch1}")
            print(f" SNR {snr_db} -> cICA mean RRMSE ch2: {results_ch2['cica'][-1]:.3f}, best {best_cica_ch2}")

    # Plot results
    snr_arr = np.asarray(snr_range)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    styles = {
        'cica': {'color': 'purple', 'marker': '*', 'label': 'cICA-LMS'},
        'fft': {'color': 'red', 'marker': 'o', 'label': 'FFT-LMS'},
        'maf': {'color': 'green', 'marker': '^', 'label': 'MAF'},
        'none': {'color': 'black', 'marker': 's', 'label': 'No Processing'}
    }

    # Plot channel 1
    for method in methods:
        ax1.plot(snr_arr, np.array(results_ch1[method], dtype=float),
                 marker=styles[method]['marker'],
                 color=styles[method]['color'],
                 label=styles[method]['label'])
    ax1.plot(snr_arr, perf_bound_ch1, '-', color='blue', linewidth=2,
             label='cICA-LMS Performance Bound')
    ax1.set_xlabel('SNR [dB]')
    ax1.set_ylabel('RRMSE [%]')
    ax1.set_title('(a) Distal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Plot channel 2
    for method in methods:
        ax2.plot(snr_arr, np.array(results_ch2[method], dtype=float),
                 marker=styles[method]['marker'],
                 color=styles[method]['color'],
                 label=styles[method]['label'])
    ax2.plot(snr_arr, perf_bound_ch2, '-', color='blue', linewidth=2,
             label='cICA-LMS Performance Bound')
    ax2.set_xlabel('SNR [dB]')
    ax2.set_ylabel('RRMSE [%]')
    ax2.set_title('(b) Proximal')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.suptitle('Statistical performance and cICA-LMS Performance Bound (Monte Carlo)', fontsize=12)
    plt.tight_layout()
    plt.show()

    return fig

def process_segment_parallel(args):
    """
    Process a single segment in parallel.
    
    Parameters
    ----------
    args : tuple
        (segment_data, segment_index, b_ip, a_ip, taps, use_filtfilt, padlen_est)
    
    Returns
    -------
    tuple
        (segment_index, processed_segment)
    """
    segment_data, segment_index, b_ip, a_ip, taps, use_filtfilt, padlen_est = args
    
    try:
        # Decide filtering mode
        use_filtfilt_for_segment = use_filtfilt and (len(segment_data) > padlen_est)
        
        # Step 1: DC removal
        if use_filtfilt_for_segment:
            try:
                x_dc = filtfilt(b_ip, a_ip, segment_data, method="pad")
            except Exception:
                x_dc = lfilter(b_ip, a_ip, segment_data)
        else:
            x_dc = lfilter(b_ip, a_ip, segment_data)
            
        # Step 2: FIR low-pass filtering
        if use_filtfilt_for_segment:
            try:
                y_seg = filtfilt(taps, [1.0], x_dc, method="pad")
            except Exception:
                y_seg = lfilter(taps, [1.0], x_dc)
        else:
            y_seg = lfilter(taps, [1.0], x_dc)
            
        return segment_index, y_seg
        
    except Exception as e:
        return segment_index, None


def monte_carlo_run_parallel(args):
    """
    Execute a single Monte Carlo run in parallel.
    
    Parameters
    ----------
    args : tuple
        (run_index, clean_ch1, clean_ch2, ma_noise, reference_signal, snr_db, fs)
    
    Returns
    -------
    dict
        Results dictionary with RRMSE values for each method
    """
    run_index, clean_ch1, clean_ch2, ma_noise, reference_signal, snr_db, fs, n_monte_carlo = args
    
    try:
        # Generate mixed signals with synthetic motion artifact
        mixed_ch1, _ = add_synthetic_ma(clean_ch1, ma_noise, snr_db=snr_db)
        mixed_ch2, _ = add_synthetic_ma(clean_ch2, ma_noise, snr_db=snr_db)
        
        # cICA separation
        cica_comp, _ = cica_ppg_separation(mixed_ch1, mixed_ch2, reference_signal)
        if cica_comp.shape[0] != mixed_ch1.shape[0]:
            cica_comp = np.resize(cica_comp, mixed_ch1.shape[0])
        
        # Apply LMS (cICA-LMS)
        rec_cica_ch1, _, _, _, _, _ = lms_adaptive_filter(cica_comp, mixed_ch1)
        rec_cica_ch2, _, _, _, _, _ = lms_adaptive_filter(cica_comp, mixed_ch2)
        rrmse_cica_ch1 = calculate_rrmse(clean_ch1, rec_cica_ch1,n_monte_carlo)[0]
        rrmse_cica_ch2 = calculate_rrmse(clean_ch2, rec_cica_ch2,n_monte_carlo)[0]
        rrmse_cica_ch1_best = calculate_rrmse(clean_ch1, rec_cica_ch1,n_monte_carlo)[1]
        rrmse_cica_ch2_best = calculate_rrmse(clean_ch2, rec_cica_ch2,n_monte_carlo)[1]
        
        # FFT-LMS
        rec_fft_ch1 = fft_lms_approx(reference_signal, mixed_ch1, fs)
        rec_fft_ch2 = fft_lms_approx(reference_signal, mixed_ch2, fs)
        rrmse_fft_ch1 = calculate_rrmse(clean_ch1, rec_fft_ch1,n_monte_carlo)[0]
        rrmse_fft_ch2 = calculate_rrmse(clean_ch2, rec_fft_ch2,n_monte_carlo)[0]
        
        # Moving average filter
        rec_maf_ch1 = moving_average_filter(mixed_ch1, window_size=5)
        rec_maf_ch2 = moving_average_filter(mixed_ch2, window_size=5)
        rrmse_maf_ch1 = calculate_rrmse(clean_ch1, rec_maf_ch1,n_monte_carlo)[0]
        rrmse_maf_ch2 = calculate_rrmse(clean_ch2, rec_maf_ch2,n_monte_carlo)[0]
        
        # No processing
        rrmse_none_ch1 = calculate_rrmse(clean_ch1, mixed_ch1,n_monte_carlo)[0]
        rrmse_none_ch2 = calculate_rrmse(clean_ch2, mixed_ch2,n_monte_carlo)[0]
        
        return {
            'run_index': run_index,
            'cica_ch1': rrmse_cica_ch1,
            'cica_ch2': rrmse_cica_ch2,
            'cica_ch1_best': rrmse_cica_ch1_best,
            'cica_ch2_best': rrmse_cica_ch2_best,
            'fft_ch1': rrmse_fft_ch1,
            'fft_ch2': rrmse_fft_ch2,
            'maf_ch1': rrmse_maf_ch1,
            'maf_ch2': rrmse_maf_ch2,
            'none_ch1': rrmse_none_ch1,
            'none_ch2': rrmse_none_ch2
        }
        
    except Exception as e:
        return {
            'run_index': run_index,
            'error': str(e),
            'cica_ch1': np.nan,
            'cica_ch2': np.nan,
            'cica_ch1_best': np.nan,
            'cica_ch2_best': np.nan,
            'fft_ch1': np.nan,
            'fft_ch2': np.nan,
            'maf_ch1': np.nan,
            'maf_ch2': np.nan,
            'none_ch1': np.nan,
            'none_ch2': np.nan
        }


def moving_average_filter(signal, window_size=5):
    """Simple moving average filter."""
    return np.convolve(signal, np.ones(window_size)/window_size, mode='same')

def calculate_ensemble_bound(rrmse_values):
    if len(rrmse_values) < 10:
        return np.nanmin(rrmse_values)
    
    # Tomar solo el mejor 10% y promediar
    valid_values = [x for x in rrmse_values if not np.isnan(x)]
    if not valid_values:
        return np.nan
    
    best_10_percent = int(max(1, len(valid_values) * 0.1))
    sorted_values = sorted(valid_values)
    return np.mean(sorted_values[:best_10_percent])

def calculate_adaptive_percentile(n_monte_carlo):
    """
    Adaptive percentile based on Monte Carlo runs only.
    Targets 3-7 samples in the percentile for statistical stability.
    """
    target_samples = 5  # Optimal number of samples in percentile
    
    if n_monte_carlo < 10:
        return 50  # Use median with very few runs
    
    percentile = (target_samples / n_monte_carlo) * 100
    percentile = max(1, min(percentile, 20))  # Between 1% and 20%
    
    return percentile