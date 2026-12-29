"""Local voice effects for Kokoro's 24 kHz mono output."""

import numpy as np
from scipy.fft import irfft
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import istft, stft

RATE = 24000
WINDOW = 1200
HOP = 240


def machine_pitch(_module, _inputs, pitch):
    """Flatten Kokoro's voiced pitch before synthesis, preserving unvoiced frames."""
    # Fade in across the transition from consonants to sustained vowels.
    weight = ((pitch - 70) / 60).clamp(0, 1)
    return pitch + weight * (175 - pitch)


def glados_voice(samples, *, monotone=False):
    """Blend natural consonants with a pitched, synthetic voice of the same duration."""
    if len(samples) < WINDOW:
        return samples

    settings = {"fs": RATE, "nperseg": WINDOW, "noverlap": WINDOW - HOP}
    frequencies, times, voice = stft(samples, **settings)
    power = np.abs(voice) ** 2

    # Estimate voicing from autocorrelation over the 110–340 Hz range.
    correlation = irfft(power, axis=0)
    start = RATE // 340
    lag = start + correlation[start : RATE // 110].argmax(axis=0)
    strength = correlation[lag, np.arange(len(times))] / np.maximum(
        correlation[0], 1e-12
    )
    positions = np.arange(len(samples)) / RATE
    if monotone:
        # Seven cycles of 175 Hz fit exactly in 40 ms. Spread harmonic phases
        # across the cycle to avoid the sharp peaks of an impulse train.
        period = RATE // 25
        harmonics = np.arange(1, 1 + 4200 // 175)
        bins = np.zeros(period // 2 + 1, dtype=complex)
        phases = np.pi * harmonics * (harmonics - 1) / len(harmonics)
        bins[7 * harmonics] = np.exp(1j * phases)
        excitation = np.resize(irfft(bins), len(samples)).astype(np.float32)
    else:
        # Hold one of five notes for at least 100 ms. Unvoiced frames
        # carry the last pitch so breaths don't trigger new notes.
        pitch = median_filter(RATE / lag, size=7)
        voiced_frames = np.flatnonzero(strength > 0.35)
        if not voiced_frames.size:
            return samples
        pitch = np.interp(times, times[voiced_frames], pitch[voiced_frames])
        blocks = np.arange(0, len(times), 10)
        held = np.add.reduceat(pitch, blocks) / np.diff(np.r_[blocks, len(times)])
        steps = np.clip(np.rint(4 * np.log2(held / 200)), -2, 2)
        notes = np.repeat(220 * 2 ** (steps / 4), 10)[: len(times)]
        phase = np.cumsum(np.interp(positions, times, notes)) / RATE
        # Split each pulse across adjacent samples to avoid timing jitter.
        index = np.flatnonzero(np.diff(np.floor(phase)))
        fraction = (np.floor(phase[index + 1]) - phase[index]) / (
            phase[index + 1] - phase[index]
        )
        excitation = np.zeros(len(samples), dtype=np.float32)
        excitation[index] = 1 - fraction
        excitation[index + 1] = fraction
    _, _, carrier = stft(excitation, **settings)

    # Transfer the speech spectrum to the pulse train in overlapping bands.
    def envelope(spectrum_power):
        return np.sqrt(gaussian_filter1d(spectrum_power, sigma=6, axis=0))

    synthetic = (
        carrier * envelope(power) / np.maximum(envelope(np.abs(carrier) ** 2), 1e-8)
    )
    # Suppress the pulse train’s DC component and low-frequency rumble.
    synthetic[frequencies < 80] = 0
    # Keep sibilants and unvoiced sounds clear.
    if monotone:
        # Leave weakly periodic consonants alone and switch quickly at attacks.
        voiced = gaussian_filter1d(np.clip((strength - 0.22) / 0.30, 0, 1), 0.6)
        blend = voiced * np.clip((3600 - frequencies[:, None]) / 2000, 0, 1)
    else:
        voiced = gaussian_filter1d(np.clip((strength - 0.08) / 0.23, 0, 1), 1)
        blend = voiced * np.clip((7200 - frequencies[:, None]) / 2500, 0, 1)
    mixed = voice * (1 - blend) + synthetic * blend
    _, output = istft(mixed, **settings)
    output = output[: len(samples)]
    if not monotone:
        # Reserve the metallic modulation and reflection for the melodic voice.
        shimmer = np.sin(2 * np.pi * 37 * positions)
        output *= 1 + 0.25 * np.interp(positions, times, voiced) * shimmer
        output[408:] += 0.12 * output[:-408]
    scale = np.linalg.norm(samples) / max(np.linalg.norm(output), 1e-8)
    scale = min(scale, 0.96 / max(np.max(np.abs(output)), 1e-8))
    return (output * scale).astype(np.float32)
