"""Portable SQLAlchemy persistence for mystery-sound evidence and review.

The table definitions use SQLAlchemy's generic JSON, string, and integer
types, so the same store can target SQLite for local work or PostgreSQL for a
shared atlas. Expert votes are stored as one review per reviewer and consensus
is derived transactionally from the current vote set.
"""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal, cast

from mariphony_spec.ontology.loader import is_valid_code
from mariphony_spec.schemas.recording import AcousticAnnotation, RecordingAsset
from mariphony_spec.schemas.sensors import CalibrationCurve
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import (
    JSON,
    URL,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine, RowMapping


class ExpertReview(BaseModel):
    """One expert's proposed resolution of a provisional sound."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    reviewer_id: str = Field(min_length=1, max_length=128)
    proposed_code: str = Field(min_length=1, max_length=128)
    confidence_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1, max_length=2000)
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("proposed_code")
    @classmethod
    def validate_proposed_code(cls, value: str) -> str:
        """Only accept known ontology targets for expert consensus."""
        if not is_valid_code(value):
            raise ValueError(f"unregistered acoustic code: {value}")
        return value


class MysteryAnnotationRecord(BaseModel):
    """Annotation plus evidence links, expert votes, and consensus state."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    annotation_id: str
    recording_id: str = Field(min_length=1, max_length=128)
    annotation: AcousticAnnotation
    visual_camera_frame_uris: list[AnyUrl] = Field(default_factory=list)
    edna_voucher_ids: list[str] = Field(default_factory=list)
    expert_reviews: list[ExpertReview] = Field(default_factory=list)
    consensus_status: Literal["pending", "consensus_reached"] = "pending"
    consensus_code: str | None = None
    revision: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class MysteryAnnotationCreate(BaseModel):
    """Input shape for creating a provisional mystery annotation."""

    model_config = ConfigDict(extra="forbid")

    recording_id: str = Field(min_length=1, max_length=128)
    annotation: AcousticAnnotation
    visual_camera_frame_uris: list[AnyUrl] = Field(default_factory=list)
    edna_voucher_ids: list[str] = Field(default_factory=list)


class MysteryAnnotationUpdate(BaseModel):
    """Replace annotation details and evidence without discarding expert votes."""

    model_config = ConfigDict(extra="forbid")

    annotation: AcousticAnnotation
    visual_camera_frame_uris: list[AnyUrl]
    edna_voucher_ids: list[str]


class RecordingCatalogEntry(BaseModel):
    """Persistent locator and metadata for one ingested Zarr recording."""

    model_config = ConfigDict(extra="forbid")

    recording_id: str = Field(min_length=1, max_length=128)
    zarr_path: str
    item_path: str
    metadata_path: str
    recording_asset: RecordingAsset
    calibration_curves: list[CalibrationCurve]
    sample_rate_hz: float = Field(gt=0.0)
    sample_count: int = Field(gt=0)


class MysteryDatabase:
    """SQLite/PostgreSQL-ready mystery annotation repository."""

    def __init__(
        self,
        database_url: str | URL,
        *,
        consensus_threshold: int = 2,
    ) -> None:
        if consensus_threshold < 2:
            raise ValueError("consensus_threshold must be at least two reviewers")
        connection_args: dict[str, object] = {}
        if str(database_url).startswith("sqlite"):
            connection_args["check_same_thread"] = False
        self.engine: Engine = create_engine(
            database_url,
            connect_args=connection_args,
            pool_pre_ping=True,
        )
        self.consensus_threshold = consensus_threshold
        metadata = MetaData()
        self.annotations = Table(
            "mystery_annotations",
            metadata,
            Column("annotation_id", String(36), primary_key=True),
            Column("recording_id", String(128), nullable=False, index=True),
            Column("annotation_json", JSON, nullable=False),
            Column("visual_evidence_json", JSON, nullable=False),
            Column("edna_vouchers_json", JSON, nullable=False),
            Column("expert_reviews_json", JSON, nullable=False),
            Column("consensus_status", String(32), nullable=False),
            Column("consensus_code", String(128), nullable=True),
            Column("revision", Integer, nullable=False),
            Column("created_at", DateTime(timezone=True), nullable=False),
            Column("updated_at", DateTime(timezone=True), nullable=False),
        )
        self.recordings = Table(
            "recordings",
            metadata,
            Column("recording_id", String(128), primary_key=True),
            Column("zarr_path", String(4096), nullable=False),
            Column("item_path", String(4096), nullable=False),
            Column("metadata_path", String(4096), nullable=False),
            Column("recording_asset_json", JSON, nullable=False),
            Column("calibration_curves_json", JSON, nullable=False),
            Column("sample_rate_hz", Float, nullable=False),
            Column("sample_count", Integer, nullable=False),
            Column("created_at", DateTime(timezone=True), nullable=False),
        )
        Index(
            "ix_mystery_recording_updated",
            self.annotations.c.recording_id,
            self.annotations.c.updated_at,
        )
        metadata.create_all(self.engine)

    def register_recording(self, entry: RecordingCatalogEntry) -> RecordingCatalogEntry:
        """Insert a completed recording after its Zarr and STAC files exist."""
        with self.engine.begin() as connection:
            connection.execute(
                insert(self.recordings).values(
                    recording_id=entry.recording_id,
                    zarr_path=entry.zarr_path,
                    item_path=entry.item_path,
                    metadata_path=entry.metadata_path,
                    recording_asset_json=entry.recording_asset.model_dump(mode="json"),
                    calibration_curves_json=[
                        curve.model_dump(mode="json") for curve in entry.calibration_curves
                    ],
                    sample_rate_hz=entry.sample_rate_hz,
                    sample_count=entry.sample_count,
                    created_at=datetime.now(UTC),
                )
            )
        return entry

    def get_recording(self, recording_id: str) -> RecordingCatalogEntry | None:
        """Read a registered recording by ID."""
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.recordings).where(self.recordings.c.recording_id == recording_id)
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            return None
        return RecordingCatalogEntry(
            recording_id=str(row["recording_id"]),
            zarr_path=str(row["zarr_path"]),
            item_path=str(row["item_path"]),
            metadata_path=str(row["metadata_path"]),
            recording_asset=RecordingAsset.model_validate(row["recording_asset_json"]),
            calibration_curves=[
                CalibrationCurve.model_validate(value) for value in row["calibration_curves_json"]
            ],
            sample_rate_hz=float(row["sample_rate_hz"]),
            sample_count=int(row["sample_count"]),
        )

    def list_recordings(self, *, limit: int = 100) -> list[RecordingCatalogEntry]:
        """List recently registered recordings."""
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    select(self.recordings)
                    .order_by(self.recordings.c.created_at.desc())
                    .limit(limit)
                )
                .mappings()
                .all()
            )
        return [
            RecordingCatalogEntry(
                recording_id=str(row["recording_id"]),
                zarr_path=str(row["zarr_path"]),
                item_path=str(row["item_path"]),
                metadata_path=str(row["metadata_path"]),
                recording_asset=RecordingAsset.model_validate(row["recording_asset_json"]),
                calibration_curves=[
                    CalibrationCurve.model_validate(value)
                    for value in row["calibration_curves_json"]
                ],
                sample_rate_hz=float(row["sample_rate_hz"]),
                sample_count=int(row["sample_count"]),
            )
            for row in rows
        ]

    def create(self, payload: MysteryAnnotationCreate) -> MysteryAnnotationRecord:
        """Insert a provisional annotation and its linked evidence."""
        _require_mystery_code(payload.annotation)
        now = datetime.now(UTC)
        record_id = str(uuid.uuid4())
        values = {
            "annotation_id": record_id,
            "recording_id": payload.recording_id,
            "annotation_json": payload.annotation.model_dump(mode="json"),
            "visual_evidence_json": [str(uri) for uri in payload.visual_camera_frame_uris],
            "edna_vouchers_json": payload.edna_voucher_ids,
            "expert_reviews_json": [],
            "consensus_status": "pending",
            "consensus_code": None,
            "revision": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self.engine.begin() as connection:
            connection.execute(insert(self.annotations).values(**values))
            row = (
                connection.execute(
                    select(self.annotations).where(self.annotations.c.annotation_id == record_id)
                )
                .mappings()
                .one()
            )
        return _row_to_record(row)

    def get(self, annotation_id: str) -> MysteryAnnotationRecord | None:
        """Read one annotation by its stable ID."""
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.annotations).where(
                        self.annotations.c.annotation_id == annotation_id
                    )
                )
                .mappings()
                .one_or_none()
            )
        return _row_to_record(row) if row is not None else None

    def list(
        self,
        *,
        recording_id: str | None = None,
        limit: int = 100,
    ) -> list[MysteryAnnotationRecord]:
        """List recent annotations, optionally filtered by recording."""
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        statement = select(self.annotations)
        if recording_id is not None:
            statement = statement.where(self.annotations.c.recording_id == recording_id)
        statement = statement.order_by(self.annotations.c.updated_at.desc()).limit(limit)
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [_row_to_record(row) for row in rows]

    def update(
        self,
        annotation_id: str,
        payload: MysteryAnnotationUpdate,
    ) -> MysteryAnnotationRecord | None:
        """Replace annotation content/evidence and increment the revision."""
        _require_mystery_code(payload.annotation)
        with self.engine.begin() as connection:
            current = (
                connection.execute(
                    select(self.annotations)
                    .where(self.annotations.c.annotation_id == annotation_id)
                    .with_for_update()
                )
                .mappings()
                .one_or_none()
            )
            if current is None:
                return None
            now = datetime.now(UTC)
            code_changed = _annotation_code(
                AcousticAnnotation.model_validate(current["annotation_json"])
            ) != _annotation_code(payload.annotation)
            reviews_json = [] if code_changed else current["expert_reviews_json"]
            status = "pending" if code_changed else current["consensus_status"]
            consensus_code = None if code_changed else current["consensus_code"]
            connection.execute(
                update(self.annotations)
                .where(self.annotations.c.annotation_id == annotation_id)
                .values(
                    annotation_json=payload.annotation.model_dump(mode="json"),
                    visual_evidence_json=[str(uri) for uri in payload.visual_camera_frame_uris],
                    edna_vouchers_json=payload.edna_voucher_ids,
                    expert_reviews_json=reviews_json,
                    consensus_status=status,
                    consensus_code=consensus_code,
                    revision=int(current["revision"]) + 1,
                    updated_at=now,
                )
            )
            updated = (
                connection.execute(
                    select(self.annotations).where(
                        self.annotations.c.annotation_id == annotation_id
                    )
                )
                .mappings()
                .one()
            )
        return _row_to_record(updated)

    def delete(self, annotation_id: str) -> bool:
        """Delete an annotation and return whether one row was removed."""
        with self.engine.begin() as connection:
            result = connection.execute(
                delete(self.annotations).where(self.annotations.c.annotation_id == annotation_id)
            )
        return result.rowcount == 1

    def add_review(
        self,
        annotation_id: str,
        review: ExpertReview,
    ) -> MysteryAnnotationRecord | None:
        """Upsert one review per expert and recompute consensus atomically."""
        with self.engine.begin() as connection:
            current = (
                connection.execute(
                    select(self.annotations)
                    .where(self.annotations.c.annotation_id == annotation_id)
                    .with_for_update()
                )
                .mappings()
                .one_or_none()
            )
            if current is None:
                return None
            reviews = [
                ExpertReview.model_validate(value)
                for value in current["expert_reviews_json"]
                if value["reviewer_id"] != review.reviewer_id
            ]
            reviews.append(review)
            consensus_code = _consensus_code(reviews, self.consensus_threshold)
            now = datetime.now(UTC)
            connection.execute(
                update(self.annotations)
                .where(self.annotations.c.annotation_id == annotation_id)
                .values(
                    expert_reviews_json=[item.model_dump(mode="json") for item in reviews],
                    consensus_status=(
                        "consensus_reached" if consensus_code is not None else "pending"
                    ),
                    consensus_code=consensus_code,
                    revision=int(current["revision"]) + 1,
                    updated_at=now,
                )
            )
            updated = (
                connection.execute(
                    select(self.annotations).where(
                        self.annotations.c.annotation_id == annotation_id
                    )
                )
                .mappings()
                .one()
            )
        return _row_to_record(updated)

    def close(self) -> None:
        """Release database connections and the connection pool."""
        self.engine.dispose()


def _require_mystery_code(annotation: AcousticAnnotation) -> None:
    """Require a registered provisional biological mystery sound code."""
    code = annotation.sound_code or annotation.taxon_id
    if code is None or not code.startswith("BIO.MYSTERY.") or not is_valid_code(code):
        raise ValueError("mystery annotations require a registered BIO.MYSTERY.* code")


def _annotation_code(annotation: AcousticAnnotation) -> str:
    """Return the ontology code from a validated annotation."""
    code = annotation.sound_code or annotation.taxon_id
    if code is None:
        raise ValueError("annotation has no ontology code")
    return cast(str, code)


def _consensus_code(
    reviews: Sequence[ExpertReview],
    minimum_votes: int,
) -> str | None:
    """Return a unique, strict-majority expert code when threshold is met."""
    if not reviews:
        return None
    counts = Counter(review.proposed_code for review in reviews)
    ordered = counts.most_common()
    winner, votes = ordered[0]
    required_votes = max(minimum_votes, len(reviews) // 2 + 1)
    tied = len(ordered) > 1 and ordered[1][1] == votes
    return winner if votes >= required_votes and not tied else None


def _row_to_record(row: RowMapping | Mapping[str, object]) -> MysteryAnnotationRecord:
    """Validate a SQLAlchemy row mapping as the public API record."""
    values = dict(row)
    return MysteryAnnotationRecord(
        annotation_id=str(values["annotation_id"]),
        recording_id=str(values["recording_id"]),
        annotation=AcousticAnnotation.model_validate(values["annotation_json"]),
        visual_camera_frame_uris=[AnyUrl(value) for value in values["visual_evidence_json"]],
        edna_voucher_ids=list(values["edna_vouchers_json"]),
        expert_reviews=[
            ExpertReview.model_validate(value) for value in values["expert_reviews_json"]
        ],
        consensus_status=values["consensus_status"],
        consensus_code=values["consensus_code"],
        revision=int(values["revision"]),
        created_at=_as_utc(values["created_at"]),
        updated_at=_as_utc(values["updated_at"]),
    )


def _as_utc(value: datetime) -> datetime:
    """Normalize SQLite's timezone-naive timestamps to UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
