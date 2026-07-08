"""
Simulates a realistic 4-participant interview call, pushing events onto the
shared asyncio.Queue every 3-5 seconds to mimic a live webhook stream.

Scenario:
  - 2 interviewers (Priya, Sam)
  - 1 candidate (joins under a shortened display name, then renames
    mid-call to their full legal name — exercises the dynamic name-match
    recalculation requirement)
  - 1 silent observer (near-zero signal across every dimension)
"""

import asyncio
import logging
import random
from datetime import datetime, timedelta, timezone

logger = logging.getLogger("sherlock.mock_data")

MEETING_ID = "mtg-001"

CANDIDATE_NAME = "Jordan Lee"
CANDIDATE_EMAIL = "jordan.lee@candidatemail.com"
INTERVIEWER_EMAILS = ["priya.sharma@ourcompany.com", "sam.okafor@ourcompany.com"]

PARTICIPANTS = {
    "p-interviewer-1": {"display_name": "Priya Sharma", "email": "priya.sharma@ourcompany.com"},
    "p-interviewer-2": {"display_name": "Sam Okafor", "email": "sam.okafor@ourcompany.com"},
    "p-candidate": {"display_name": "J. Lee", "email": CANDIDATE_EMAIL},  # shortened at join
    "p-observer": {"display_name": "Anon Observer", "email": "guest-2201@meet.example.com"},
}

INTERVIEWER_QUESTIONS = [
    "Can you walk me through how you'd design a rate limiter for a public API?",
    "Tell me about a time you disagreed with a teammate on a technical decision.",
    "How would you debug a memory leak in a long-running Python service?",
    "What's the tradeoff between consistency and availability in distributed systems?",
    "Why are you interested in working with us?",
]

CANDIDATE_ANSWERS = [
    "Sure — I'd start with a token bucket sitting in front of the gateway, backed by Redis so it works across instances.",
    "In my last role I disagreed with a teammate about using a queue versus direct calls, so we prototyped both and measured latency.",
    "I'd start by taking a heap snapshot, then diff it against a baseline to see which objects are accumulating.",
    "It depends on the use case, but for this kind of system I'd lean toward availability with eventual consistency.",
    "I've followed your engineering blog for a while, and I like how much ownership individual engineers get here.",
]

OBSERVER_LINES = ["Sorry, just here to observe — I won't be speaking much."]


async def simulate(queue: asyncio.Queue):
    scheduled_start = datetime.now(timezone.utc) - timedelta(seconds=20)

    await queue.put({
        "event_type": "MeetingMetadata",
        "meeting_id": MEETING_ID,
        "scheduled_start": scheduled_start.isoformat(),
        "candidate_name": CANDIDATE_NAME,
        "candidate_email": CANDIDATE_EMAIL,
        "interviewer_emails": INTERVIEWER_EMAILS,
    })
    await asyncio.sleep(2)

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

    for pid in ["p-interviewer-1", "p-interviewer-2", "p-candidate"]:
        await queue.put({
            "event_type": "WebcamToggled",
            "meeting_id": MEETING_ID,
            "participant_id": pid,
            "webcam_on": True,
        })
        await asyncio.sleep(random.uniform(3, 5))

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

    for i in range(len(INTERVIEWER_QUESTIONS)):
        asker = "p-interviewer-1" if i % 2 == 0 else "p-interviewer-2"

        await queue.put({
            "event_type": "TranscriptUtterance",
            "meeting_id": MEETING_ID,
            "participant_id": asker,
            "text": INTERVIEWER_QUESTIONS[i],
            "duration_seconds": round(random.uniform(6, 12), 1),
        })
        await asyncio.sleep(random.uniform(3, 5))

        await queue.put({
            "event_type": "TranscriptUtterance",
            "meeting_id": MEETING_ID,
            "participant_id": "p-candidate",
            "text": CANDIDATE_ANSWERS[i],
            "duration_seconds": round(random.uniform(15, 30), 1),
        })
        await asyncio.sleep(random.uniform(3, 5))

        # Mid-call rename: "J. Lee" -> "Jordan Lee". fusion_engine must
        # recompute the name-match signal for this participant on the fly.
        if i == 2:
            await queue.put({
                "event_type": "ParticipantJoined",
                "meeting_id": MEETING_ID,
                "participant_id": "p-candidate",
                "display_name": "Jordan Lee",
                "email": CANDIDATE_EMAIL,
            })
            await asyncio.sleep(random.uniform(3, 5))

        if i == 1:
            await queue.put({
                "event_type": "TranscriptUtterance",
                "meeting_id": MEETING_ID,
                "participant_id": "p-observer",
                "text": OBSERVER_LINES[0],
                "duration_seconds": 3.0,
            })
            await asyncio.sleep(random.uniform(3, 5))

    logger.info("Scripted scenario complete — looping idle heartbeat chatter.")
    while True:
        await asyncio.sleep(random.uniform(4, 6))
        speaker = random.choice(["p-interviewer-2", "p-candidate"])
        text = random.choice(CANDIDATE_ANSWERS if speaker == "p-candidate" else INTERVIEWER_QUESTIONS)
        await queue.put({
            "event_type": "TranscriptUtterance",
            "meeting_id": MEETING_ID,
            "participant_id": speaker,
            "text": text,
            "duration_seconds": round(random.uniform(5, 20), 1),
        })