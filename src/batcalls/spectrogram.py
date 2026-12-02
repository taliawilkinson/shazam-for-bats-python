"""Short-time Fourier transform (STFT) spectrogram in dB.

Port of: matlab_reference/compute_spectrogram_db.m
"""
import numpy as np


def periodic_hann(n):
    """MATLAB hann(n, 'periodic'): an (n+1)-point symmetric Hann with the last sample
    dropped, so the window tiles smoothly for spectral analysis."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def compute_spectrogram_db(x, fs, frame_size, hop_size):
    """Return (S_db, f, t), matching the MATLAB version.

    S_db : (frame_size // 2, n_frames)  20*log10(|FFT| + 1e-12); rows = frequency
    f    : (frame_size // 2,)           bin frequencies in Hz
    t    : (n_frames,)                  frame centre times in seconds

    Vectorised: all frames are gathered into one 2-D array with fancy indexing
    and transformed in a single FFT call (the MATLAB version loops per frame).
    """
    x = np.asarray(x, dtype=float).ravel()
    n_frames = (len(x) - frame_size) // hop_size + 1
    starts = hop_size * np.arange(n_frames)
    frames = x[starts[:, None] + np.arange(frame_size)[None, :]]      # (n_frames, frame_size)
    spectrum = np.fft.fft(frames * periodic_hann(frame_size), axis=1)
    mag = np.abs(spectrum[:, : frame_size // 2])
    S_db = 20 * np.log10(mag + 1e-12).T
    f = np.arange(frame_size // 2) * fs / frame_size
    t = (starts + frame_size / 2) / fs
    return S_db, f, t
