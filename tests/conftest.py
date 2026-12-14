"""Reusable synthetic acoustic recording fixtures."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf
from mariphony_spec.schemas.deployment import (
    DeploymentMetadata,
    PlatformType,
    SeabedSubstrateType,
)
from mariphony_spec.schemas.recording import (
    PrivacySanitizationStatus,
    RecordingAsset,
)
from mariphony_spec.schemas.sensors import (
    CalibrationCurve,
    SensorChannelType,
    SensorHardwareMetadata,
)
from pytest import fixture

RecordingFixture = tuple[Path, RecordingAsset, list[CalibrationCurve], np.ndarray]
RecordingFactory = Callable[..., RecordingFixture]


@fixture
def make_recording(tmp_path: Path) -> RecordingFactory:
    """Create a checksummed multichannel WAV and matching EOV metadata."""

    def factory(
        *,
        filename: str = "synthetic.wav",
        channels: tuple[SensorChannelType, ...] = (
            SensorChannelType.HYDROPHONE_PRESSURE,
            SensorChannelType.VECTOR_PARTICLE_VELOCITY_X,
            SensorChannelType.GEOPHONE_SUBSTRATE_Z,
        ),
        sample_rate_hz: int = 4096,
        duration_s: float = 4.0,
    ) -> RecordingFixture:
        sample_count = round(sample_rate_hz * duration_s)
        time_s = np.arange(sample_count, dtype=np.float64) / sample_rate_hz
        samples = np.zeros((sample_count, len(channels)), dtype=np.float64)
        for channel_index in range(len(channels)):
            samples[:, channel_index] = (
                0.3 * np.sin(2.0 * np.pi * 440.0 * time_s)
                + 0.08
                * np.sin(2.0 * np.pi * 900.0 * time_s)
                * ((time_s >= 1.0) & (time_s <= 1.4))
            )
        audio_path = tmp_path / filename
        sf.write(audio_path, samples, sample_rate_hz, subtype="PCM_16")
        checksum = hashlib.sha256(audio_path.read_bytes()).hexdigest()

        deployment = DeploymentMetadata(
            latitude_deg=47.15,
            longitude_deg=-123.05,
            sensor_depth_m=5.0,
            seafloor_depth_m=25.0,
            seabed_substrate_type=SeabedSubstrateType.SAND,
            platform_type=PlatformType.FIXED_MOORING,
            deployment_start=datetime(2024, 1, 1, tzinfo=UTC),
            deployment_end=datetime(2024, 1, 1, tzinfo=UTC)
            + timedelta(seconds=duration_s),
        )
        hardware = SensorHardwareMetadata(
            sensor_id="synthetic-array-01",
            model="test-array",
            adc_bit_depth=16,
            sample_rate_hz=float(sample_rate_hz),
            gain_db=0.0,
            duty_cycle=1.0,
            self_noise_floor_db=-100.0,
            supports_synchronized_channels=True,
        )
        asset = RecordingAsset(
            deployment=deployment,
            hardware=hardware,
            file_uri=audio_path.resolve().as_uri(),
            checksum_sha256=checksum,
            duration_s=duration_s,
            bit_depth=16,
            channels=list(channels),
            privacy_status=PrivacySanitizationStatus.RAW,
            stac_bbox=(-123.1, 47.1, -123.0, 47.2),
        )
        curves = [
            CalibrationCurve(
                channel_type=channel,
                frequency_hz=[10.0, float(sample_rate_hz / 2)],
                sensitivity_db=[-180.0, -180.0],
                calibration_date=datetime(2023, 1, 1, tzinfo=UTC).date(),
                method="synthetic reference calibration",
                uncertainty_db=0.5,
            )
            for channel in channels
        ]
        return audio_path, asset, curves, samples

    return factory
