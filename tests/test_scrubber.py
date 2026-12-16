"""Tests for narrowband sanitization and coarsened metadata."""

from __future__ import annotations

import numpy as np

from conftest import RecordingFactory
from mariphony_vault.sanitizer.acoustic_scrubber import (
    AcousticScrubConfig,
    scrub_audio,
)


def test_explicit_tonal_notch_preserves_separate_biological_call(
    make_recording: RecordingFactory,
) -> None:
    """A persistent machinery tone is attenuated without removing a call."""
    audio_path, asset, _, _ = make_recording()
    del audio_path
    sample_rate = int(asset.hardware.sample_rate_hz)
    time_s = np.arange(sample_rate * 4, dtype=np.float64) / sample_rate
    call = (time_s >= 1.0) & (time_s <= 1.4)
    samples = np.column_stack(
        (
            0.5 * np.sin(2.0 * np.pi * 440.0 * time_s)
            + 0.15 * np.sin(2.0 * np.pi * 900.0 * time_s) * call,
            0.5 * np.sin(2.0 * np.pi * 440.0 * time_s)
            + 0.15 * np.sin(2.0 * np.pi * 900.0 * time_s) * call,
            0.5 * np.sin(2.0 * np.pi * 440.0 * time_s)
            + 0.15 * np.sin(2.0 * np.pi * 900.0 * time_s) * call,
        )
    )
    result = scrub_audio(
        samples,
        sample_rate,
        asset,
        AcousticScrubConfig(
            tonal_frequencies_hz=[440.0],
            auto_detect_tonals=False,
            coordinate_grid_deg=0.1,
            timestamp_grid_s=86_400.0,
        ),
    )

    settled = slice(sample_rate, sample_rate * 3)
    before_fft = np.fft.rfft(samples[settled, 0])
    after_fft = np.fft.rfft(result.samples[settled, 0])
    frequencies = np.fft.rfftfreq(len(samples[settled, 0]), 1.0 / sample_rate)
    machinery_bin = int(np.argmin(np.abs(frequencies - 440.0)))
    attenuation_db = 20.0 * np.log10(
        abs(before_fft[machinery_bin]) / max(abs(after_fft[machinery_bin]), 1e-12)
    )
    assert attenuation_db > 25.0

    call_window = slice(sample_rate, round(1.4 * sample_rate))
    call_frequencies = np.fft.rfftfreq(
        len(samples[call_window, 0]),
        1.0 / sample_rate,
    )
    call_bin = int(np.argmin(np.abs(call_frequencies - 900.0)))
    before_call = abs(np.fft.rfft(samples[call_window, 0])[call_bin])
    after_call = abs(np.fft.rfft(result.samples[call_window, 0])[call_bin])
    assert after_call > before_call * 0.75
    assert result.notched_frequencies_hz == (440.0,)
    assert result.sanitized_deployment.latitude_deg != asset.deployment.latitude_deg
    assert result.sanitized_deployment.deployment_start <= asset.deployment.deployment_start


def test_trench_depth_coarsening_clamps_to_spec_limit(
    make_recording: RecordingFactory,
) -> None:
    """Coarsening seafloor depth near 11,000 m must not exceed spec Meters upper bound."""
    _, asset, _, _ = make_recording()
    sample_rate = int(asset.hardware.sample_rate_hz)
    deep_dep = asset.deployment.model_copy(
        update={"sensor_depth_m": 10_850.0, "seafloor_depth_m": 10_950.0}
    )
    deep_asset = asset.model_copy(update={"deployment": deep_dep})
    samples = np.zeros((sample_rate, 3), dtype=np.float64)
    result = scrub_audio(
        samples,
        sample_rate,
        deep_asset,
        AcousticScrubConfig(tonal_frequencies_hz=[], auto_detect_tonals=False, depth_grid_m=300.0),
    )
    assert result.sanitized_deployment.seafloor_depth_m == 11_000.0
