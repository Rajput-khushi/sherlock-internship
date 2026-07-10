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


class AudioFeatures(BaseEvent):
    """
    Simulated per-utterance audio analysis.

    In production these values would come from a real-time audio pipeline
    (e.g. pyannote.audio, WebRTC VAD, librosa feature extraction).
    For the prototype we simulate them alongside each TranscriptUtterance.

    Why each feature matters for candidate identification:
      pitch_variance  — candidates show higher vocal stress / nervousness
      speech_rate_wpm — candidates slow down when thinking through answers
      silence_ratio   — candidates pause more before answering (processing time)
      energy_db       — candidates sit closer to mic, higher average energy
      filler_rate     — candidates use more fillers ("um", "uh") under pressure
    """
    event_type: Literal["AudioFeatures"] = "AudioFeatures"
    participant_id: str
    pitch_variance: float        # Hz std-dev; candidates ~25-45, interviewers ~10-20
    speech_rate_wpm: float       # words/min; candidates ~110-140, interviewers ~150-180
    silence_ratio: float         # 0.0-1.0 fraction of turn spent silent/pausing
    energy_db: float             # dBFS; candidates closer to mic → higher e.g. -18 to -12
    filler_rate: float           # fillers per minute; candidates ~4-8, others ~1-3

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

class CalendarInvite(BaseEvent):
    """
    Simulates data available from Google Calendar / Outlook webhook
    before the meeting starts. In production this would be fetched via
    the Calendar API when the meeting link is created.

    Gives the system pre-meeting signal:
      - Confirmed candidate email from calendar RSVP
      - Role being interviewed for (context for LLM explanation)
      - Interviewer list from invite attendees
    """
    event_type: Literal["CalendarInvite"] = "CalendarInvite"
    candidate_email: str
    candidate_name: str
    role_applied_for: str
    interviewer_emails: List[str] = Field(default_factory=list)
    meeting_link: Optional[str] = None
    rsvp_status: Literal["accepted", "tentative", "pending"] = "accepted"


IncomingEvent = Union[
    ParticipantJoined,
    WebcamToggled,
    ScreenShareToggled,
    AudioFeatures,
    TranscriptUtterance,
    MeetingMetadata,
    CalendarInvite,
]

EVENT_MODELS = {
    "ParticipantJoined": ParticipantJoined,
    "WebcamToggled": WebcamToggled,
    "ScreenShareToggled": ScreenShareToggled,
    "AudioFeatures":       AudioFeatures,
    "TranscriptUtterance": TranscriptUtterance,
    "MeetingMetadata": MeetingMetadata,
    "CalendarInvite": CalendarInvite,
}