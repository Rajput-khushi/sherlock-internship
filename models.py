"""
Shared Pydantic schemas for all inbound webhook-style events.

These are intentionally flat, JSON-friendly models so they can be posted
directly to /webhook, pushed onto the internal asyncio.Queue by mock_data.py,
or replayed from a log file for testing.
"""

from datetime import datetime, timezone
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BaseEvent(BaseModel):
    meeting_id: str
    timestamp: datetime = Field(default_factory=_utcnow)


class ParticipantJoined(BaseEvent):
    """Also reused to represent a mid-call display name change: if the
    participant_id already exists, fusion_engine treats this as an update
    rather than a new join."""
    event_type: Literal["ParticipantJoined"] = "ParticipantJoined"
    participant_id: str
    display_name: str
    email: Optional[str] = None


class WebcamToggled(BaseEvent):
    event_type: Literal["WebcamToggled"] = "WebcamToggled"
    participant_id: str
    webcam_on: bool


class ScreenShareToggled(BaseEvent):
    event_type: Literal["ScreenShareToggled"] = "ScreenShareToggled"
    participant_id: str
    screen_share_on: bool


class TranscriptUtterance(BaseEvent):
    event_type: Literal["TranscriptUtterance"] = "TranscriptUtterance"
    participant_id: str
    text: str
    duration_seconds: float


class MeetingMetadata(BaseEvent):
    event_type: Literal["MeetingMetadata"] = "MeetingMetadata"
    scheduled_start: datetime
    candidate_name: str
    candidate_email: str
    interviewer_emails: List[str] = Field(default_factory=list)


IncomingEvent = Union[
    ParticipantJoined,
    WebcamToggled,
    ScreenShareToggled,
    TranscriptUtterance,
    MeetingMetadata,
]

EVENT_MODELS = {
    "ParticipantJoined": ParticipantJoined,
    "WebcamToggled": WebcamToggled,
    "ScreenShareToggled": ScreenShareToggled,
    "TranscriptUtterance": TranscriptUtterance,
    "MeetingMetadata": MeetingMetadata,
}