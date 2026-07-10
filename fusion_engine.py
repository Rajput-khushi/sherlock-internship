"""
FusionEngine — real-time weighted signal fusion for candidate identification.

Signal weights
──────────────
  Name Match       25 %  — fuzzy compare display_name vs candidate_name / email
  Role (LLM)       40 %  — fraction of utterances classified as "Candidate Answer"
                            (with heavy penalty if they're on the interviewer list)
  Behavioural      20 %  — webcam ON, screen share OFF, joined within 2 min of start
  Speaking Dur.    15 %  — cumulative speaking seconds / total call seconds

Normalisation
─────────────
Raw weighted scores are normalised so all participants sum to 100 %.
If the top normalised score < 0.60 the verdict is "Uncertain / Ambiguous".

Thread safety
─────────────
All state is mutated only inside the single-consumer event_consumer coroutine
in main.py, so no explicit locking is needed.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Dict, List, Optional

import llm_client
from models import (
    AudioFeatures,
    CalendarInvite,
    MeetingMetadata,
    ParticipantJoined,
    ScreenShareToggled,
    TranscriptUtterance,
    WebcamToggled,
)

logger = logging.getLogger("sherlock.fusion_engine")

WEIGHTS = {
    "name_match":       0.22,
    "role":             0.35,
    "behavioural":      0.18,
    "speaking_duration":0.13,  
    "audio":            0.12,
}

CONFIDENCE_THRESHOLD = 0.50
JOIN_WINDOW_SECONDS = 120          # "on time" if joined within 2 min of scheduled start
EXPLANATION_COOLDOWN = 30.0        # only re-ask the LLM for a new explanation every N seconds


# ── per-participant state ─────────────────────────────────────────────────────

@dataclass
class ParticipantState:
    participant_id: str
    display_name: str
    email: Optional[str] = None

    # Behavioural
    webcam_on: bool = False
    screen_share_on: bool = False
    joined_at: Optional[datetime] = None
    joined_on_time: bool = False

    # Speaking duration
    speaking_seconds: float = 0.0

    # Audio features (running averages across utterances)
    audio_sample_count: int = 0
    avg_pitch_variance: float = 0.0
    avg_speech_rate_wpm: float = 0.0
    avg_silence_ratio: float = 0.0
    avg_energy_db: float = 0.0
    avg_filler_rate: float = 0.0
    audio_score: float = 0.0

    # Role (LLM-derived)
    utterance_labels: List[str] = field(default_factory=list)

    # Latest signal sub-scores (0.0 – 1.0 each)
    name_match_score: float = 0.0
    role_score: float = 0.0
    behavioural_score: float = 0.0
    speaking_duration_score: float = 0.0

    # Final weighted raw score
    raw_score: float = 0.0
    normalised_score: float = 0.0


# ── helpers ───────────────────────────────────────────────────────────────────

def _similarity(a: str, b: str) -> float:
    """Case-insensitive SequenceMatcher ratio — good enough for name fuzzy-match."""
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _name_match_score(
    display_name: str,
    email: Optional[str],
    candidate_name: str,
    candidate_email: str,
) -> float:
    """
    Returns 0.0 – 1.0.

    Strategy:
      • If email == candidate_email                          → 1.0  (exact)
      • If display_name fuzzy-matches candidate_name ≥ 0.80 → 0.9
      • If first token of display_name in candidate_name    → 0.6
      • Linear falloff below 0.80 similarity                → ratio
      • If email domain matches @ourcompany / interviewer   → 0.0 (not the candidate)
    """
    if email and email.strip().lower() == candidate_email.strip().lower():
        return 1.0

    ratio = max(
        _similarity(display_name, candidate_name),
        _similarity(display_name, candidate_email.split("@")[0].replace(".", " ")),
    )

    first_token = display_name.strip().split()[0].lower()
    candidate_tokens = re.split(r"[\s._]", candidate_name.lower())
    token_hit = first_token in candidate_tokens

    if ratio >= 0.80:
        return min(1.0, 0.9 + (ratio - 0.80))
    if token_hit:
        return max(0.6, ratio)
    return ratio


def _role_score(
    labels: List[str],
    participant_id: str,
    interviewer_emails: List[str],
    email: Optional[str],
) -> float:
    """
    Fraction of utterances labelled "Candidate Answer".

    Penalty: if the participant's email is on the interviewer list, cap at 0.05
    regardless of labels (handles edge case where an interviewer asks a
    rhetorical self-answering question and the LLM mislabels it).
    """
    if not labels:
        return 0.0

    is_interviewer = email and email.strip().lower() in [
        e.strip().lower() for e in interviewer_emails
    ]
    if is_interviewer:
        return 0.05   # hard penalty

    candidate_turns = labels.count("Candidate Answer")
    return candidate_turns / len(labels)


def _behavioural_score(
    webcam_on: bool,
    screen_share_on: bool,
    joined_on_time: bool,
) -> float:
    """
    Three independent binary sub-signals, each worth a fixed share of 1.0:
      webcam ON        → +0.50   (10% of total = 0.50 of 20% bucket)
      screen share OFF → +0.25   (5 % of total = 0.25 of 20% bucket)
      joined on time   → +0.25   (5 % of total = 0.25 of 20% bucket)
    """
    score = 0.0
    if webcam_on:
        score += 0.50
    if not screen_share_on:
        score += 0.25
    if joined_on_time:
        score += 0.25
    return score


def _speaking_duration_score(
    speaking_seconds: float,
    total_call_seconds: float,
) -> float:
    """Cumulative speaking time / total elapsed call time, capped at 1.0."""
    if total_call_seconds <= 0:
        return 0.0
    return min(1.0, speaking_seconds / max(1.0, total_call_seconds))

def _audio_score(
    avg_pitch_variance: float,
    avg_speech_rate_wpm: float,
    avg_silence_ratio: float,
    avg_energy_db: float,
    avg_filler_rate: float,
    sample_count: int,
    interviewer_emails: list,
    email: str | None,
) -> float:
    """
    Composite audio signal score — returns 0.0 to 1.0.

    Candidate acoustic profile vs interviewer profile:

      pitch_variance  high  → candidate (nervous/stressed)
      speech_rate_wpm low   → candidate (thinking through answers)
      silence_ratio   high  → candidate (more thinking pauses)
      energy_db       high  → candidate (closer to mic)
      filler_rate     high  → candidate (more um/uh under pressure)

    Each sub-signal is scored 0-1 via a sigmoid-like clamp, then averaged.
    Returns 0.0 until we have at least 2 samples (avoid cold-start noise).

    Interviewer penalty: same hard cap as role signal.
    """
    if sample_count < 2:
        return 0.0

    is_interviewer = email and email.strip().lower() in [
        e.strip().lower() for e in interviewer_emails
    ]
    if is_interviewer:
        return 0.05

    def _clamp(val, low, high):
        """Linear rescale val from [low, high] → [0, 1], clipped."""
        return max(0.0, min(1.0, (val - low) / (high - low)))

    # Higher pitch variance → more candidate-like
    s_pitch    = _clamp(avg_pitch_variance,  8.0,  45.0)

    # Lower WPM → more candidate-like (invert the scale)
    s_rate     = _clamp(165.0 - avg_speech_rate_wpm, 0.0, 55.0)

    # Higher silence ratio → more candidate-like
    s_silence  = _clamp(avg_silence_ratio,  0.05, 0.40)

    # Higher (less negative) energy → more candidate-like
    s_energy   = _clamp(avg_energy_db + 30, 0.0,  18.0)

    # Higher filler rate → more candidate-like
    s_filler   = _clamp(avg_filler_rate,    1.0,   8.0)

    return round((s_pitch + s_rate + s_silence + s_energy + s_filler) / 5.0, 4)


# ── fusion engine ─────────────────────────────────────────────────────────────

class FusionEngine:

    def __init__(self):
        self._participants: Dict[str, ParticipantState] = {}
        self._metadata: Optional[MeetingMetadata] = None
        self._call_start: Optional[datetime] = None

        self._last_explanation: str = ""
        self._last_explanation_time: float = 0.0
        self._explanation_lock = asyncio.Lock()

        # Boot the LLM worker task as soon as the event loop is available.
        # Called here so the import of fusion_engine alone doesn't require
        # an event loop; main.py boots us inside an async context.
        llm_client.ensure_worker_running()

    # ── event dispatch ────────────────────────────────────────────────────────

    async def process_event(self, event) -> Optional[dict]:
        """
        Route the event to the appropriate handler, recompute scores, and
        return the current full snapshot dict (broadcast to dashboard).
        Returns None only if we haven't received MeetingMetadata yet.
        """
        if isinstance(event, MeetingMetadata):
            await self._handle_metadata(event)
        elif isinstance(event, ParticipantJoined):
            await self._handle_joined(event)
        elif isinstance(event, WebcamToggled):
            self._handle_webcam(event)
        elif isinstance(event, ScreenShareToggled):
            self._handle_screenshare(event)
        elif isinstance(event, TranscriptUtterance):
            await self._handle_utterance(event)
        elif isinstance(event, AudioFeatures):
            self._handle_audio(event)
        elif isinstance(event, CalendarInvite):
            self._handle_calendar(event)

        return self.snapshot()

    # ── individual handlers ───────────────────────────────────────────────────

    async def _handle_metadata(self, event: MeetingMetadata):
        self._metadata = event
        self._call_start = event.timestamp
        logger.info(
            f"[Meta] Candidate: {event.candidate_name} <{event.candidate_email}> | "
            f"Interviewers: {event.interviewer_emails}"
        )

    async def _handle_calendar(self, event):
        """
        Pre-meeting calendar signal — boosts confidence before anyone speaks.
        Stores confirmed candidate email so name-match has an anchor
        even if metadata arrives late or has a typo.
        """
        if self._metadata is None:
            # Calendar arrived before MeetingMetadata — pre-populate
            from models import MeetingMetadata
            from datetime import timezone
            self._metadata = MeetingMetadata(
                meeting_id=event.meeting_id,
                scheduled_start=event.timestamp,
                candidate_name=event.candidate_name,
                candidate_email=event.candidate_email,
                interviewer_emails=event.interviewer_emails,
            )
            logger.info(
                f"[Calendar] Pre-populated metadata from invite: "
                f"{event.candidate_email} for {event.role_applied_for}"
            )
        else:
            # Merge — calendar email takes priority (more reliable than
            # manually entered metadata)
            self._metadata.candidate_email = event.candidate_email
            logger.info(
                f"[Calendar] Confirmed candidate email: {event.candidate_email}"
            )
        self._recalculate_all()

    async def _handle_joined(self, event: ParticipantJoined):
        pid = event.participant_id
        existing = self._participants.get(pid)

        if existing:
            old_name = existing.display_name
            existing.display_name = event.display_name
            if event.email:
                existing.email = event.email
            logger.info(
                f"[Join/Rename] {pid}: {old_name!r} → {event.display_name!r}"
            )
        else:
            ps = ParticipantState(
                participant_id=pid,
                display_name=event.display_name,
                email=event.email,
                joined_at=event.timestamp,
            )
            if self._metadata:
                delta = abs(
                    (event.timestamp - self._metadata.scheduled_start).total_seconds()
                )
                ps.joined_on_time = delta <= JOIN_WINDOW_SECONDS
            self._participants[pid] = ps
            logger.info(
                f"[Join] {event.display_name!r} ({pid}) | on-time={ps.joined_on_time}"
            )
            if self._call_start is None:
                self._call_start = event.timestamp

        self._recalculate_all()

    def _handle_webcam(self, event: WebcamToggled):
        if event.participant_id in self._participants:
            self._participants[event.participant_id].webcam_on = event.webcam_on
            self._recalculate_all()

    def _handle_screenshare(self, event: ScreenShareToggled):
        if event.participant_id in self._participants:
            self._participants[event.participant_id].screen_share_on = event.screen_share_on
            self._recalculate_all()

    async def _handle_utterance(self, event: TranscriptUtterance):
        pid = event.participant_id
        if pid not in self._participants:
            # Utterance arrived before ParticipantJoined (possible in real calls)
            self._participants[pid] = ParticipantState(
                participant_id=pid,
                display_name=f"Unknown-{pid[:6]}",
                joined_at=event.timestamp,
            )

        ps = self._participants[pid]
        ps.speaking_seconds += event.duration_seconds

        # Fire-and-don't-await classification so it goes through the queue;
        # the callback patches the label in when the worker resolves it.
        asyncio.create_task(
            self._classify_and_patch(pid, event.text)
        )

    def _handle_audio(self, event: AudioFeatures):
        pid = event.participant_id
        if pid not in self._participants:
            return   # no state yet — utterance will create it

        ps = self._participants[pid]
        n  = ps.audio_sample_count

        # Incremental running average — O(1), no list needed
        def _update(old_avg, new_val):
            return (old_avg * n + new_val) / (n + 1)

        ps.avg_pitch_variance  = _update(ps.avg_pitch_variance,  event.pitch_variance)
        ps.avg_speech_rate_wpm = _update(ps.avg_speech_rate_wpm, event.speech_rate_wpm)
        ps.avg_silence_ratio   = _update(ps.avg_silence_ratio,   event.silence_ratio)
        ps.avg_energy_db       = _update(ps.avg_energy_db,       event.energy_db)
        ps.avg_filler_rate     = _update(ps.avg_filler_rate,     event.filler_rate)
        ps.audio_sample_count  = n + 1

        logger.debug(
            f"[Audio] {pid} sample#{n+1} "
            f"pitch={event.pitch_variance:.1f} "
            f"wpm={event.speech_rate_wpm:.0f} "
            f"silence={event.silence_ratio:.2f}"
        )
        self._recalculate_all()

    async def _classify_and_patch(self, pid: str, text: str):
        """
        Offloads utterance classification to the LLM worker queue.
        When the label arrives it patches the participant state and
        triggers a recalculation.
        """
        label = await llm_client.classify_utterance(text)
        if pid in self._participants:
            self._participants[pid].utterance_labels.append(label)
            logger.debug(f"[Classify] {pid}: {text[:60]!r} → {label}")
            self._recalculate_all()

    # ── scoring ───────────────────────────────────────────────────────────────

    def _recalculate_all(self):
        if not self._metadata:
            return

        total_seconds = self._total_call_seconds()
        all_raw: Dict[str, float] = {}

        for pid, ps in self._participants.items():
            ps.name_match_score = _name_match_score(
                ps.display_name,
                ps.email,
                self._metadata.candidate_name,
                self._metadata.candidate_email,
            )
            ps.role_score = _role_score(
                ps.utterance_labels,
                pid,
                self._metadata.interviewer_emails,
                ps.email,
            )
            ps.behavioural_score = _behavioural_score(
                ps.webcam_on,
                ps.screen_share_on,
                ps.joined_on_time,
            )
            ps.speaking_duration_score = _speaking_duration_score(
                ps.speaking_seconds,
                total_seconds,
            )

            ps.audio_score = _audio_score(
                ps.avg_pitch_variance,
                ps.avg_speech_rate_wpm,
                ps.avg_silence_ratio,
                ps.avg_energy_db,
                ps.avg_filler_rate,
                ps.audio_sample_count,
                self._metadata.interviewer_emails if self._metadata else [],
                ps.email,
            )
            ps.raw_score = (
                WEIGHTS["name_match"]       * ps.name_match_score
                + WEIGHTS["role"]           * ps.role_score
                + WEIGHTS["behavioural"]    * ps.behavioural_score
                + WEIGHTS["speaking_duration"] * ps.speaking_duration_score
                + WEIGHTS["audio"]          * ps.audio_score
            )
            all_raw[pid] = ps.raw_score

        # Normalise so scores sum to 1.0
        total_raw = sum(all_raw.values())
        for pid, ps in self._participants.items():
            ps.normalised_score = (
                all_raw[pid] / total_raw if total_raw > 0 else 0.0
            )

    def _total_call_seconds(self) -> float:
        if self._call_start is None:
            return 1.0
        return max(1.0, (datetime.now(timezone.utc) - self._call_start).total_seconds())

    # ── explanation (throttled) ───────────────────────────────────────────────

    async def _maybe_refresh_explanation(self, top_pid: str) -> str:
        """
        Only fires a new Groq call if more than EXPLANATION_COOLDOWN seconds
        have passed since the last one.  Returns the current explanation string.
        """
        import time
        now = time.monotonic()
        if now - self._last_explanation_time < EXPLANATION_COOLDOWN:
            return self._last_explanation

        async with self._explanation_lock:
            # Re-check inside lock to prevent stampede
            if time.monotonic() - self._last_explanation_time < EXPLANATION_COOLDOWN:
                return self._last_explanation

            scores = {
                pid: {
                    "raw": ps.raw_score,
                    "normalised": ps.normalised_score,
                }
                for pid, ps in self._participants.items()
            }
            signals = {
                pid: {
                    "name_match": ps.name_match_score,
                    "role": ps.role_score,
                    "behavioural": ps.behavioural_score,
                    "speaking_duration": ps.speaking_duration_score,
                    "webcam_on": ps.webcam_on,
                    "screen_share_off": not ps.screen_share_on,
                    "joined_on_time": ps.joined_on_time,
                    "utterance_labels": ps.utterance_labels[-10:],
                }
                for pid, ps in self._participants.items()
            }
            explanation = await llm_client.generate_explanation(
                top_participant=self._participants[top_pid].display_name,
                scores=scores,
                signals=signals,
            )
            self._last_explanation = explanation
            self._last_explanation_time = time.monotonic()
            return explanation

    # ── snapshot ──────────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """
        Serialise current state into the dict that gets broadcast over the
        WebSocket and returned from GET /state.
        """
        if not self._participants:
            return {"type": "state", "participants": [], "verdict": None}

        sorted_ps = sorted(
            self._participants.values(),
            key=lambda p: p.normalised_score,
            reverse=True,
        )
        top = sorted_ps[0]

        if top.normalised_score >= CONFIDENCE_THRESHOLD:
            verdict_label = "Identified"
            verdict_name = top.display_name
            # Schedule an explanation refresh (non-blocking)
            asyncio.create_task(self._refresh_explanation_task(top.participant_id))
        else:
            verdict_label = "Uncertain / Ambiguous"
            verdict_name = None

        participants_out = []
        for ps in sorted_ps:
            participants_out.append({
                "participant_id": ps.participant_id,
                "display_name": ps.display_name,
                "email": ps.email,
                "normalised_score": round(ps.normalised_score, 4),
                "raw_score": round(ps.raw_score, 4),
                "signals": {
                    "name_match":        round(ps.name_match_score, 4),
                    "role":              round(ps.role_score, 4),
                    "behavioural":       round(ps.behavioural_score, 4),
                    "speaking_duration": round(ps.speaking_duration_score, 4),
                    "audio":             round(ps.audio_score, 4),
                    "audio_samples":     ps.audio_sample_count,
                    "avg_pitch_variance":  round(ps.avg_pitch_variance, 1), 
                    "avg_speech_rate_wpm": round(ps.avg_speech_rate_wpm, 1),
                    "avg_silence_ratio":   round(ps.avg_silence_ratio, 3),
                    "webcam_on":         ps.webcam_on,
                    "screen_share_on":   ps.screen_share_on,
                    "joined_on_time":    ps.joined_on_time,
                    "speaking_seconds":  round(ps.speaking_seconds, 1),
                    "utterance_labels":  ps.utterance_labels[-5:],
                },
            })

        return {
            "type": "state",
            "call_elapsed_seconds": round(self._total_call_seconds()),
            "participants": participants_out,
            "verdict": {
                "label": verdict_label,
                "candidate_display_name": verdict_name,
                "confidence": round(top.normalised_score, 4),
                "explanation": self._last_explanation,
            },
        }

    async def _refresh_explanation_task(self, top_pid: str):
        """Thin async wrapper called from create_task so snapshot() stays sync."""
        try:
            await self._maybe_refresh_explanation(top_pid)
        except Exception:
            logger.exception("[Explain] Background explanation refresh failed.")