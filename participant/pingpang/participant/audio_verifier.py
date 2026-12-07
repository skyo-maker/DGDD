"""NB24: 10 kHz zero-phase Butterworth + 1 ms envelope + 64-Mel lightweight CNN acoustic verifier
with audio-visual cross-correlation auto-calibration and fail-safe mute gate (>50 ms desync)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from typing import Any, Sequence
import wave

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F

AUDIO_CLASSES = ("bounce", "racket_hit", "noise_other")


@dataclass(frozen=True)
class SyncReport:
    """Result of cross-correlating visual proposals against 1 ms audio onset envelope."""

    is_muted: bool
    reason: str
    offset_ms: float
    sync_snr: float
    clutter_rate_hz: float
    low_sr_degraded: bool


@dataclass(frozen=True)
class AudioCandidateScore:
    """Per-candidate acoustic verification output (delta=0.0 whenever muted)."""

    is_muted: bool
    has_onset_support: bool
    acoustic_bounce_prob: float
    acoustic_hit_prob: float
    peak_onset_z: float
    score_delta: float


def _to_mono_float(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    if arr.size == 0:
        return arr
    max_abs = float(np.max(np.abs(arr)))
    if np.issubdtype(np.asarray(waveform).dtype, np.integer) or max_abs > 1.5:
        arr = arr / max(32768.0, max_abs)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def highpass_10khz(
    waveform: np.ndarray,
    sr: int,
    cutoff_hz: float = 10000.0,
    order: int = 5,
) -> tuple[np.ndarray, bool]:
    """NB24: 5th-order zero-phase Butterworth high-pass filter (safe for low SR / short clips)."""
    wav = _to_mono_float(waveform)
    if wav.size < 32 or sr <= 0:
        return wav, True
    nyq = 0.5 * float(sr)
    low_sr = float(cutoff_hz) >= nyq * 0.92
    eff_cut = min(float(cutoff_hz), nyq * 0.85)
    wn = float(np.clip(eff_cut / max(1.0, nyq), 0.01, 0.98))
    sos = signal.butter(int(order), wn, btype="highpass", output="sos")
    # sosfiltfilt requires len > 3 * (2*sections + 1)
    padlen = min(len(wav) - 1, 3 * (2 * sos.shape[0] + 1))
    if len(wav) <= 18:
        return signal.sosfilt(sos, wav).astype(np.float32), low_sr
    filtered = signal.sosfiltfilt(sos, wav, padlen=padlen)
    return filtered.astype(np.float32), low_sr


def compute_1ms_envelope(filtered_wav: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1 ms hop RMS envelope and positive onset strength."""
    wav = np.asarray(filtered_wav, dtype=np.float32).reshape(-1)
    if wav.size == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    hop = max(1, int(round(sr * 0.001)))
    win = max(hop, int(round(sr * 0.002)))
    n_steps = max(1, int(np.floor((wav.size - 1) / hop)) + 1)
    sq = wav.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    idx0 = np.arange(n_steps) * hop
    idx1 = np.minimum(wav.size, idx0 + win)
    counts = np.maximum(1, idx1 - idx0)
    rms = np.sqrt(np.maximum(0.0, (csum[idx1] - csum[idx0]) / counts)).astype(np.float32)

    med = float(np.median(rms)) if rms.size else 0.0
    mad = float(np.median(np.abs(rms - med))) * 1.4826 if rms.size else 0.0
    scale = max(mad, float(np.std(rms)) * 0.25, 1e-6)
    z_env = np.maximum(0.0, (rms - med) / scale).astype(np.float32)

    diff = np.diff(z_env, prepend=z_env[:1])
    onset = np.maximum(0.0, 0.55 * z_env + 0.45 * np.maximum(0.0, diff)).astype(np.float32)
    return rms, onset


@lru_cache(maxsize=16)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 200.0, fmax: float | None = None) -> np.ndarray:
    if fmax is None or fmax > 0.5 * sr:
        fmax = 0.5 * float(sr)

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(float(hz_to_mel(fmin)), float(hz_to_mel(fmax)), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            for k in range(max(0, f_l), min(n_freqs, f_c)):
                fb[m - 1, k] = (k - f_l) / float(f_c - f_l)
        if f_r > f_c:
            for k in range(max(0, f_c), min(n_freqs, f_r)):
                fb[m - 1, k] = (f_r - k) / float(f_r - f_c)
        if 0 <= f_c < n_freqs and fb[m - 1].sum() == 0.0:
            fb[m - 1, f_c] = 1.0
    return fb


def extract_mel_patch(
    waveform: np.ndarray,
    sr: int,
    center_sec: float,
    window_ms: float = 80.0,
    n_mels: int = 64,
    n_fft: int = 512,
    hop_length: int = 64,
) -> np.ndarray:
    """Extract normalized `(1, 64, T)` log-Mel spectrogram centered on ``center_sec``."""
    wav = _to_mono_float(waveform)
    target_len = max(n_fft, int(round(sr * (window_ms * 0.001))))
    center_idx = int(round(center_sec * sr))
    start = center_idx - target_len // 2
    seg = np.zeros(target_len, dtype=np.float32)
    s1 = max(0, start)
    s2 = min(wav.size, start + target_len)
    if s2 > s1:
        seg[s1 - start:s1 - start + (s2 - s1)] = wav[s1:s2]

    _, _, zxx = signal.stft(
        seg,
        fs=float(sr),
        nperseg=min(n_fft, target_len),
        noverlap=max(0, min(n_fft, target_len) - hop_length),
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    power = (np.abs(zxx) ** 2).astype(np.float32)
    fb = _mel_filterbank(int(sr), n_fft, n_mels)
    mel = np.matmul(fb, power)
    log_mel = np.log(np.maximum(mel, 1e-8)).astype(np.float32)
    mu = float(log_mel.mean())
    sd = float(log_mel.std()) + 1e-5
    log_mel = (log_mel - mu) / sd
    return log_mel[None, :, :]


def augment_audio_degradation(
    waveform: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    snr_white_db: float = 10.0,
    snr_speech_db: float = 0.0,
    reverb_dist_m: float = 8.0,
) -> np.ndarray:
    """NB24 mandatory degradation: 10 dB white noise + 0 dB speech band + 8 m reverb RIR."""
    wav = _to_mono_float(waveform).astype(np.float64)
    if wav.size < 16 or sr <= 0:
        return wav.astype(np.float32)

    # 1. Room impulse response simulating 8 m court propagation + early/late reverb tail
    delay_s = min(int(0.05 * sr), int(round((reverb_dist_m / 343.0) * sr)))
    rir_len = min(int(0.18 * sr), max(32, delay_s + int(0.08 * sr)))
    t_rir = np.arange(rir_len, dtype=np.float64) / float(sr)
    rir = rng.normal(0.0, 1.0, size=rir_len) * np.exp(-t_rir / 0.032) * 0.25
    if 0 <= delay_s < rir_len:
        rir[delay_s] += 1.0
    rir /= np.sqrt(np.sum(rir ** 2)) + 1e-8
    rev = signal.fftconvolve(wav, rir, mode="full")[:wav.size]

    sig_pow = float(np.mean(rev ** 2)) + 1e-8

    # 2. Additive 10 dB white noise
    white = rng.normal(0.0, 1.0, size=wav.size)
    white_scale = np.sqrt(sig_pow / (10.0 ** (snr_white_db / 10.0))) / (np.std(white) + 1e-8)

    # 3. Additive 0 dB simulated speech/hall babble (band-limited 250-3500 Hz amplitude-modulated noise)
    raw_babble = rng.normal(0.0, 1.0, size=wav.size)
    nyq = 0.5 * float(sr)
    lo = min(0.8, 250.0 / max(1.0, nyq))
    hi = min(0.95, 3500.0 / max(1.0, nyq))
    if hi > lo + 0.02:
        sos_sp = signal.butter(3, [lo, hi], btype="bandpass", output="sos")
        speech_like = signal.sosfilt(sos_sp, raw_babble)
    else:
        speech_like = raw_babble
    t_axis = np.arange(wav.size, dtype=np.float64) / float(sr)
    speech_like = speech_like * (0.6 + 0.4 * np.sin(2.0 * np.pi * 4.2 * t_axis + rng.uniform(0, 6.28)))
    sp_scale = np.sqrt(sig_pow / (10.0 ** (snr_speech_db / 10.0))) / (np.std(speech_like) + 1e-8)

    out = rev + white * white_scale + speech_like * sp_scale
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class AcousticContactCNN(nn.Module):
    """NB24: Ultra-lightweight 64-Mel depthwise-separable 2D CNN (<5 ms CPU)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.block1 = self._dw_block(16, 32, stride=2)
        self.block2 = self._dw_block(32, 48, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    @staticmethod
    def _dw_block(in_c: int, out_c: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.GELU(),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.head(self.block2(self.block1(self.stem(mel))))


class AudioVisualSyncGate:
    """NB24: Cross-correlate visual proposals with 1 ms high-pass envelope and auto-mute on mismatch."""

    def __init__(
        self,
        max_offset_ms: float = 50.0,
        max_search_ms: float = 250.0,
        min_sync_snr: float = 2.2,
        max_clutter_rate_hz: float = 18.0,
        match_window_ms: float = 20.0,
    ):
        self.max_offset_ms = float(max_offset_ms)
        self.max_search_ms = float(max_search_ms)
        self.min_sync_snr = float(min_sync_snr)
        self.max_clutter_rate_hz = float(max_clutter_rate_hz)
        self.match_window_ms = float(match_window_ms)

    def estimate_sync(
        self,
        visual_times_sec: Sequence[float],
        onset_env_1ms: np.ndarray,
    ) -> SyncReport:
        if onset_env_1ms is None or onset_env_1ms.size < 40 or not visual_times_sec:
            return SyncReport(True, "missing_audio_or_visual", 0.0, 0.0, 0.0, False)

        # Clutter rate check: multi-table hall noise triggers frequent peaks above Z=3.5
        dur_sec = max(0.25, float(onset_env_1ms.size) * 0.001)
        peaks, _ = signal.find_peaks(onset_env_1ms, height=3.2, distance=18)
        clutter_rate = float(len(peaks) / dur_sec)
        if clutter_rate > self.max_clutter_rate_hz:
            return SyncReport(True, "multi_table_clutter", 0.0, 0.0, clutter_rate, False)

        vis_ms = np.zeros(onset_env_1ms.size, dtype=np.float32)
        for ts in visual_times_sec:
            idx = int(round(float(ts) * 1000.0))
            if 0 <= idx < vis_ms.size:
                vis_ms[idx] += 1.0
        if float(vis_ms.sum()) < 0.5:
            return SyncReport(True, "visual_out_of_audio_bounds", 0.0, 0.0, clutter_rate, False)

        # Smooth visual impulses with sigma=6 ms Gaussian kernel
        k_half = 18
        kx = np.arange(-k_half, k_half + 1, dtype=np.float32)
        kern = np.exp(-0.5 * (kx / 6.0) ** 2)
        vis_smooth = np.convolve(vis_ms, kern, mode="same")

        max_lag = int(min(round(self.max_search_ms), max(5, onset_env_1ms.size // 2 - 2)))
        lags = np.arange(-max_lag, max_lag + 1, dtype=int)
        corrs = np.zeros(len(lags), dtype=np.float32)
        v_norm = np.linalg.norm(vis_smooth) + 1e-6
        a_norm = np.linalg.norm(onset_env_1ms) + 1e-6

        for li, lag in enumerate(lags):
            # lag = audio_ms - visual_ms > 0 means audio is delayed relative to video
            if lag >= 0:
                v_slice = vis_smooth[:onset_env_1ms.size - lag]
                a_slice = onset_env_1ms[lag:]
            else:
                v_slice = vis_smooth[-lag:]
                a_slice = onset_env_1ms[:onset_env_1ms.size + lag]
            if v_slice.size > 0:
                corrs[li] = float(np.dot(v_slice, a_slice) / (v_norm * a_norm))

        best_idx = int(np.argmax(corrs))
        best_lag_ms = float(lags[best_idx])
        best_val = float(corrs[best_idx])

        sidelobe_mask = np.abs(lags - best_lag_ms) > 25.0
        sidelobes = corrs[sidelobe_mask] if np.any(sidelobe_mask) else corrs
        base_med = float(np.median(sidelobes))
        base_sd = float(np.std(sidelobes)) + 1e-6
        sync_snr = float((best_val - base_med) / base_sd)

        if abs(best_lag_ms) > self.max_offset_ms:
            return SyncReport(True, "desync_exceeds_50ms", best_lag_ms, sync_snr, clutter_rate, False)
        if best_val <= 1e-4 or sync_snr < self.min_sync_snr:
            return SyncReport(True, "low_sync_snr", best_lag_ms, sync_snr, clutter_rate, False)

        return SyncReport(False, "synced", best_lag_ms, sync_snr, clutter_rate, False)


def try_extract_audio_from_video(video_path: str | Path) -> tuple[np.ndarray, int] | None:
    """Safely read sidecar `.wav` (or extract via ffmpeg if present); return None if unavailable."""
    vp = Path(video_path)
    wav_cand = vp.with_suffix(".wav")
    if wav_cand.is_file():
        try:
            with wave.open(str(wav_cand), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            dtype = np.int16 if sw == 2 else (np.int32 if sw == 4 else np.uint8)
            arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
            if sw == 1:
                arr = (arr - 128.0) / 128.0
            elif sw == 2:
                arr = arr / 32768.0
            else:
                arr = arr / 2147483648.0
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            return arr, int(sr)
        except Exception:
            return None

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None and vp.is_file():
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-v", "error", "-i", str(vp), "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le", "-"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) >= 64:
                arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                return arr, 44100
        except Exception:
            return None
    return None


class AudioVerifier:
    """NB24: End-to-end CPU/PyTorch acoustic contact verifier with automatic fail-safe mute."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        cutoff_hz: float = 10000.0,
        max_offset_ms: float = 50.0,
        match_window_ms: float = 20.0,
        min_sync_snr: float = 2.2,
    ):
        self.cutoff_hz = float(cutoff_hz)
        self.sync_gate = AudioVisualSyncGate(
            max_offset_ms=max_offset_ms,
            match_window_ms=match_window_ms,
            min_sync_snr=min_sync_snr,
        )
        self.model: AcousticContactCNN | None = None
        if weights_path is not None and Path(weights_path).is_file():
            self.load_weights(weights_path)

    def load_weights(self, weights_path: str | Path) -> None:
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model = AcousticContactCNN(num_classes=3)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        model.eval()
        self.model = model

    @torch.inference_mode()
    def verify_candidates(
        self,
        visual_times_sec: Sequence[float],
        audio_track: tuple[np.ndarray, int] | None,
    ) -> tuple[SyncReport, list[AudioCandidateScore]]:
        n_cand = len(visual_times_sec)
        if audio_track is None or n_cand == 0:
            rep = SyncReport(True, "no_audio_track", 0.0, 0.0, 0.0, False)
            return rep, [AudioCandidateScore(True, False, 0.0, 0.0, 0.0, 0.0) for _ in range(n_cand)]

        wav, sr = audio_track
        wav_mono = _to_mono_float(wav)
        if wav_mono.size < max(64, int(0.05 * sr)):
            rep = SyncReport(True, "audio_too_short", 0.0, 0.0, 0.0, True)
            return rep, [AudioCandidateScore(True, False, 0.0, 0.0, 0.0, 0.0) for _ in range(n_cand)]

        hp_wav, low_sr = highpass_10khz(wav_mono, int(sr), cutoff_hz=self.cutoff_hz)
        _, onset_env = compute_1ms_envelope(hp_wav, int(sr))
        rep = self.sync_gate.estimate_sync(visual_times_sec, onset_env)
        rep = SyncReport(rep.is_muted, rep.reason, rep.offset_ms, rep.sync_snr, rep.clutter_rate_hz, low_sr)

        if rep.is_muted:
            return rep, [AudioCandidateScore(True, False, 0.0, 0.0, 0.0, 0.0) for _ in range(n_cand)]

        half_w_ms = int(round(self.sync_gate.match_window_ms))
        out: list[AudioCandidateScore] = []
        mel_patches: list[np.ndarray] = []
        peak_info: list[tuple[float, float, bool]] = []

        for ts in visual_times_sec:
            # Compensate audio timestamp with calibrated offset_ms
            center_ms = float(ts) * 1000.0 + rep.offset_ms
            i0 = max(0, int(round(center_ms)) - half_w_ms)
            i1 = min(onset_env.size, int(round(center_ms)) + half_w_ms + 1)
            if i1 > i0:
                seg_env = onset_env[i0:i1]
                local_rel = int(np.argmax(seg_env))
                peak_z = float(seg_env[local_rel])
                peak_sec = float(i0 + local_rel) * 0.001
            else:
                peak_z = 0.0
                peak_sec = float(ts)
            has_support = peak_z >= 2.2
            peak_info.append((peak_z, peak_sec, has_support))
            if self.model is not None:
                mel_patches.append(extract_mel_patch(wav_mono, int(sr), peak_sec))

        cnn_probs = None
        if self.model is not None and mel_patches:
            batch = torch.from_numpy(np.stack(mel_patches, axis=0)).float()
            logits = self.model(batch)
            cnn_probs = torch.softmax(logits, dim=-1).cpu().numpy()

        for idx, (peak_z, _, has_support) in enumerate(peak_info):
            if cnn_probs is not None:
                b_prob = float(cnn_probs[idx, 0])
                h_prob = float(cnn_probs[idx, 1])
                delta = (2.5 * (b_prob - h_prob)) if has_support else -0.5
            else:
                b_prob = float(np.clip(peak_z / 6.0, 0.0, 1.0)) if has_support else 0.0
                h_prob = 0.0
                delta = float(np.clip(0.35 * (peak_z - 1.5), -0.5, 2.0)) if has_support else -0.4
            out.append(AudioCandidateScore(False, has_support, b_prob, h_prob, peak_z, float(delta)))

        return rep, out
