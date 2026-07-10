"""
Simulates a realistic 4-participant interview call.

Each TranscriptUtterance is now paired with an AudioFeatures event that
carries simulated acoustic features. In production these would come from
a real-time audio processing pipeline (WebRTC + pyannote.audio / librosa).

Candidate audio profile   : high pitch variance, slow speech, more pauses,
                            high mic energy, more fillers
Interviewer audio profile : steady pitch, faster speech, fewer pauses
Observer audio profile    : near-zero signal (barely speaks)
"""

import asyncio
import logging
import random
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("sherlock.mock_data")

MEETING_ID     = "mtg-001"
CANDIDATE_NAME  = "Jordan Lee"
CANDIDATE_EMAIL = "jordan.lee@candidatemail.com"
INTERVIEWER_EMAILS = [
    "priya.sharma@ourcompany.com",
    "sam.okafor@ourcompany.com",
]

PARTICIPANTS = {
    "p-interviewer-1": {
        "display_name": "Priya Sharma",
        "email": "priya.sharma@ourcompany.com",
    },
    "p-interviewer-2": {
        "display_name": "Sam Okafor",
        "email": "sam.okafor@ourcompany.com",
    },
    "p-candidate": {
        "display_name": "J. Lee",          # renamed mid-call to Jordan Lee
        "email": CANDIDATE_EMAIL,
    },
    "p-observer": {
        "display_name": "Anon Observer",
        "email": "guest-2201@meet.example.com",
    },
}

INTERVIEWER_QUESTIONS = [
    "Can you walk me through how you'd design a rate limiter for a public API?",
    "Tell me about a time you disagreed with a teammate on a technical decision.",
    "How would you debug a memory leak in a long-running Python service?",
    "What's the tradeoff between consistency and availability in distributed systems?",
    "Why are you interested in working with us?",
]

CANDIDATE_ANSWERS = [
    "Sure — I'd start with a token bucket sitting in front of the gateway, "
    "backed by Redis so it works across multiple instances.",
    "In my last role I disagreed with a teammate about using a queue versus "
    "direct calls, so we prototyped both and measured latency.",
    "I'd start by taking a heap snapshot, then diff it against a baseline to "
    "see which objects are accumulating unexpectedly.",
    "It really depends on the use case — for this kind of system I'd lean "
    "toward availability with eventual consistency.",
    "I've followed your engineering blog for a while and I like how much "
    "ownership individual engineers seem to get here.",
]

OBSERVER_LINES = [
    "Sorry, just here to observe — I won't be speaking much.",
]


# ── Audio feature generators ──────────────────────────────────────────────────
# Each returns a dict matching AudioFeatures fields (excluding event envelope).
# Values are drawn from realistic distributions per role.

def _candidate_audio() -> dict:
    """Nervous, thoughtful, close-to-mic candidate profile."""
    return {
        "pitch_variance": round(random.gauss(35, 5), 2),    # high — vocal stress
        "speech_rate_wpm": round(random.gauss(125, 10), 1), # slow — thinking
        "silence_ratio": round(random.uniform(0.20, 0.35), 3), # more pauses
        "energy_db": round(random.gauss(-14, 2), 1),        # high — close mic
        "filler_rate": round(random.gauss(6.0, 1.5), 2),    # more "um"/"uh"
    }

def _interviewer_audio() -> dict:
    """Confident, faster-paced interviewer profile."""
    return {
        "pitch_variance": round(random.gauss(14, 3), 2),    # low — confident
        "speech_rate_wpm": round(random.gauss(165, 12), 1), # fast — practiced
        "silence_ratio": round(random.uniform(0.05, 0.12), 3), # few pauses
        "energy_db": round(random.gauss(-22, 3), 1),        # lower — farther mic
        "filler_rate": round(random.gauss(1.5, 0.5), 2),    # few fillers
    }

def _observer_audio() -> dict:
    """Near-silent observer — minimal acoustic signal."""
    return {
        "pitch_variance": round(random.gauss(10, 2), 2),
        "speech_rate_wpm": round(random.gauss(150, 8), 1),
        "silence_ratio": round(random.uniform(0.40, 0.60), 3), # lots of silence
        "energy_db": round(random.gauss(-30, 3), 1),           # very low energy
        "filler_rate": round(random.gauss(1.0, 0.3), 2),
    }

AUDIO_PROFILE = {
    "p-interviewer-1": _interviewer_audio,
    "p-interviewer-2": _interviewer_audio,
    "p-candidate":     _candidate_audio,
    "p-observer":      _observer_audio,
}


async def _send_utterance_with_audio(
    queue: asyncio.Queue,
    participant_id: str,
    text: str,
    duration_seconds: float,
):
    """
    Pushes a TranscriptUtterance immediately followed by an AudioFeatures
    event for the same participant. The fusion engine processes them
    independently but they arrive in order so audio always follows transcript.
    """
    await queue.put({
        "event_type": "TranscriptUtterance",
        "meeting_id": MEETING_ID,
        "participant_id": participant_id,
        "text": text,
        "duration_seconds": duration_seconds,
    })

    audio_fn = AUDIO_PROFILE.get(participant_id, _observer_audio)
    audio_data = audio_fn()
    await queue.put({
        "event_type": "AudioFeatures",
        "meeting_id": MEETING_ID,
        "participant_id": participant_id,
        **audio_data,
    })


async def simulate(queue: asyncio.Queue):
    scheduled_start = datetime.now(timezone.utc) - timedelta(seconds=20)

    # 0. Calendar pre-signal (arrives before meeting starts)
    await queue.put({
        "event_type": "CalendarInvite",
        "meeting_id": MEETING_ID,
        "candidate_email": CANDIDATE_EMAIL,
        "candidate_name": CANDIDATE_NAME,
        "role_applied_for": "Senior Backend Engineer",
        "interviewer_emails": INTERVIEWER_EMAILS,
        "meeting_link": "https://meet.google.com/abc-defg-hij",
        "rsvp_status": "accepted",
    })
    await asyncio.sleep(1)
    
    # 1. Meeting metadata
    await queue.put({
        "event_type": "MeetingMetadata",
        "meeting_id": MEETING_ID,
        "scheduled_start": scheduled_start.isoformat(),
        "candidate_name": CANDIDATE_NAME,
        "candidate_email": CANDIDATE_EMAIL,
        "interviewer_emails": INTERVIEWER_EMAILS,
    })
    await asyncio.sleep(2)

    # 2. Participants join
    for pid in ["p-interviewer-1", "p-interviewer-2", "p-observer", "p-candidate"]:
        info = PARTICIPANTS[pid]
        await queue.put({
            "event_type": "ParticipantJoined",
            "meeting_id": MEETING_ID,
            "participant_id": pid,
            "display_name": info["display_name"],
            "email": info["email"],
        })
        await asyncio.sleep(random.uniform(3, 5))

    # 3. Webcams on
    for pid in ["p-interviewer-1", "p-interviewer-2", "p-candidate"]:
        await queue.put({
            "event_type": "WebcamToggled",
            "meeting_id": MEETING_ID,
            "participant_id": pid,
            "webcam_on": True,
        })
        await asyncio.sleep(random.uniform(2, 4))

    # 4. Screen share (interviewer shares then stops)
    await queue.put({
        "event_type": "ScreenShareToggled",
        "meeting_id": MEETING_ID,
        "participant_id": "p-interviewer-1",
        "screen_share_on": True,
    })
    await asyncio.sleep(random.uniform(3, 5))
    await queue.put({
        "event_type": "ScreenShareToggled",
        "meeting_id": MEETING_ID,
        "participant_id": "p-interviewer-1",
        "screen_share_on": False,
    })
    await asyncio.sleep(random.uniform(3, 5))

    # 5. Main interview loop
    for i in range(len(INTERVIEWER_QUESTIONS)):
        asker = "p-interviewer-1" if i % 2 == 0 else "p-interviewer-2"

        # Interviewer asks
        await _send_utterance_with_audio(
            queue, asker,
            INTERVIEWER_QUESTIONS[i],
            round(random.uniform(6, 12), 1),
        )
        await asyncio.sleep(random.uniform(3, 5))

        # Candidate answers
        await _send_utterance_with_audio(
            queue, "p-candidate",
            CANDIDATE_ANSWERS[i],
            round(random.uniform(18, 35), 1),
        )
        await asyncio.sleep(random.uniform(3, 5))

        # Mid-call rename at question 3
        if i == 2:
            await queue.put({
                "event_type": "ParticipantJoined",
                "meeting_id": MEETING_ID,
                "participant_id": "p-candidate",
                "display_name": "Jordan Lee",
                "email": CANDIDATE_EMAIL,
            })
            await asyncio.sleep(random.uniform(2, 4))

        # Observer speaks once
        if i == 1:
            await _send_utterance_with_audio(
                queue, "p-observer",
                OBSERVER_LINES[0],
                3.0,
            )
            await asyncio.sleep(random.uniform(3, 5))

    # 6. Idle heartbeat — keeps signals flowing after script ends
    logger.info("Scripted scenario complete — looping idle chatter.")
    while True:
        await asyncio.sleep(random.uniform(4, 6))
        speaker = random.choice(["p-interviewer-2", "p-candidate"])
        text = random.choice(
            CANDIDATE_ANSWERS if speaker == "p-candidate"
            else INTERVIEWER_QUESTIONS
        )
        dur = round(random.uniform(5, 25), 1)
        await _send_utterance_with_audio(queue, speaker, text, dur)


async def simulate_noisy(queue: asyncio.Queue):
    """
    Hard-mode scenario for evaluation:
      - Candidate joins with WRONG display name ("Alex")
      - Metadata has a TYPO in candidate name ("Jordon Lee" not "Jordan Lee")
      - 2 silent observers join
      - Candidate joins 4 minutes LATE
      - Interviewer gives long answers (role signal stress test)
    System should still identify correctly via email + audio + role signals.
    """
    scheduled_start = datetime.now(timezone.utc) - timedelta(minutes=6)

    await queue.put({
        "event_type": "MeetingMetadata",
        "meeting_id": "mtg-noisy-001",
        "scheduled_start": scheduled_start.isoformat(),
        "candidate_name": "Jordon Lee",          # intentional typo
        "candidate_email": CANDIDATE_EMAIL,       # email is correct
        "interviewer_emails": INTERVIEWER_EMAILS,
    })
    await asyncio.sleep(2)

    # Interviewers join first
    for pid in ["p-interviewer-1", "p-interviewer-2"]:
        info = PARTICIPANTS[pid]
        await queue.put({
            "event_type": "ParticipantJoined",
            "meeting_id": "mtg-noisy-001",
            "participant_id": pid,
            "display_name": info["display_name"],
            "email": info["email"],
        })
        await asyncio.sleep(2)

    # 2 silent observers
    for i in range(2):
        await queue.put({
            "event_type": "ParticipantJoined",
            "meeting_id": "mtg-noisy-001",
            "participant_id": f"p-observer-{i}",
            "display_name": f"Observer {i+1}",
            "email": f"observer{i+1}@meet.example.com",
        })
        await asyncio.sleep(2)

    # Candidate joins LATE with wrong name
    await asyncio.sleep(10)
    await queue.put({
        "event_type": "ParticipantJoined",
        "meeting_id": "mtg-noisy-001",
        "participant_id": "p-candidate",
        "display_name": "Alex",              # wrong name — stress test
        "email": CANDIDATE_EMAIL,            # but email is correct
    })
    await asyncio.sleep(3)

    # Webcams
    for pid in ["p-interviewer-1", "p-candidate"]:
        await queue.put({
            "event_type": "WebcamToggled",
            "meeting_id": "mtg-noisy-001",
            "participant_id": pid,
            "webcam_on": True,
        })
        await asyncio.sleep(2)

    # Interview turns — interviewer gives long answers (stress test role signal)
    noisy_turns = [
        ("p-interviewer-1",
         "So what we typically look for is someone who can think through "
         "distributed systems tradeoffs — can you walk me through rate limiting?",
         10.0),
        ("p-candidate",
         "Yeah absolutely, I'd use a token bucket in Redis — each service "
         "checks the bucket before processing, and we refill at a fixed rate.",
         25.0),
        ("p-interviewer-2",
         "That's interesting, because actually we tried that approach and "
         "found that Redis latency became a bottleneck — so we ended up "
         "moving to a sliding window counter instead.",   # long answer from interviewer
         18.0),
        ("p-candidate",
         "That makes sense — sliding window is more accurate at boundaries. "
         "I'd probably use sorted sets in Redis for that.",
         20.0),
        ("p-interviewer-1",
         "Good. Tell me about a time you had to debug something really tricky.",
         8.0),
        ("p-candidate",
         "Sure — we had a memory leak in a Python service that only showed "
         "up under load. I used tracemalloc to track allocations and found "
         "that a cache was holding references longer than expected.",
         30.0),
    ]

    for pid, text, dur in noisy_turns:
        await _send_utterance_with_audio(queue, pid, text, dur)
        await asyncio.sleep(random.uniform(3, 5))

    logger.info("Noisy scenario complete.")