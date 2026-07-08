"""
LLM Client — abstraction layer over Groq (swappable to OpenAI).

Rate-limit / batching strategy
───────────────────────────────
Groq's free tier enforces ~30 req/min on llama-3.3-70b-versatile.
With events arriving every 3-5 s we could easily blow that if every
TranscriptUtterance fired its own classify call.

Solution: a dedicated asyncio.Queue feeds a single worker coroutine that
processes calls with a configurable inter-call delay (LLM_BATCH_WINDOW_SECONDS).
Callers await a Future that the worker resolves, so they get real results
back without any polling.  A token-bucket on top caps burst spikes.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("sherlock.llm_client")

# ── env / config ─────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_BATCH_WINDOW: float = float(os.getenv("LLM_BATCH_WINDOW_SECONDS", "1.5"))
LLM_MAX_CONCURRENT: int = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "256"))


# ── provider bootstrap ────────────────────────────────────────────────────────

def _build_groq_client():
    try:
        from groq import AsyncGroq  # type: ignore
        if not GROQ_API_KEY:
            logger.warning("GROQ_API_KEY is not set — LLM calls will fail.")
        return AsyncGroq(api_key=GROQ_API_KEY)
    except ImportError:
        logger.error("groq package not installed. Run: pip install groq")
        return None


def _build_openai_client():
    """Placeholder so the swap described in the README is trivial."""
    try:
        from openai import AsyncOpenAI  # type: ignore
        return AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
    except ImportError:
        logger.error("openai package not installed.")
        return None


def _build_client():
    if LLM_PROVIDER == "openai":
        return _build_openai_client()
    return _build_groq_client()


_client = _build_client()


# ── token-bucket rate limiter ─────────────────────────────────────────────────

class TokenBucket:
    """
    Allows up to `capacity` requests in a sliding window of `refill_every`
    seconds.  The worker calls acquire() before each LLM call; it blocks
    (sleeps) cheaply if the bucket is empty.
    """

    def __init__(self, capacity: int = 20, refill_every: float = 60.0):
        self._capacity = capacity
        self._tokens = float(capacity)
        self._refill_every = refill_every
        self._rate = capacity / refill_every          # tokens / second
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1):
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(
                self._capacity,
                self._tokens + elapsed * self._rate,
            )
            self._last = now
            if self._tokens < tokens:
                wait = (tokens - self._tokens) / self._rate
                logger.debug(f"[TokenBucket] Rate limit pause: {wait:.2f}s")
                await asyncio.sleep(wait)
                self._tokens = 0.0
            else:
                self._tokens -= tokens


_bucket = TokenBucket(capacity=25, refill_every=60.0)


# ── internal request dataclass ────────────────────────────────────────────────

@dataclass
class _LLMRequest:
    system_prompt: str
    user_prompt: str
    future: asyncio.Future = field(default_factory=asyncio.Future)
    retries_left: int = LLM_MAX_RETRIES


# ── queue + worker ────────────────────────────────────────────────────────────

_request_queue: asyncio.Queue[_LLMRequest] = asyncio.Queue()
_worker_task: Optional[asyncio.Task] = None


async def _call_provider(system: str, user: str) -> str:
    """Raw provider call — isolated so swapping provider = changing this fn."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if LLM_PROVIDER == "openai":
        resp = await _client.chat.completions.create(  # type: ignore
            model=LLM_MODEL,
            messages=messages,
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.2,
        )
    else:  # groq
        resp = await _client.chat.completions.create(  # type: ignore
            model=LLM_MODEL,
            messages=messages,
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.2,
        )
    return resp.choices[0].message.content.strip()


async def _worker():
    """
    Single async worker:
      1. Pops a request from the queue.
      2. Waits for the token bucket.
      3. Calls the provider with exponential-backoff retries.
      4. Resolves (or rejects) the caller's Future.
      5. Sleeps LLM_BATCH_WINDOW seconds before the next call so we
         naturally spread load even under burst conditions.
    """
    logger.info("[LLMWorker] Started.")
    while True:
        req: _LLMRequest = await _request_queue.get()
        try:
            await _bucket.acquire()
            for attempt in range(LLM_MAX_RETRIES):
                try:
                    result = await _call_provider(req.system_prompt, req.user_prompt)
                    if not req.future.done():
                        req.future.set_result(result)
                    break
                except Exception as exc:
                    backoff = 2 ** attempt
                    logger.warning(
                        f"[LLMWorker] Attempt {attempt + 1} failed: {exc}. "
                        f"Retrying in {backoff}s."
                    )
                    if attempt == LLM_MAX_RETRIES - 1:
                        if not req.future.done():
                            req.future.set_exception(exc)
                    else:
                        await asyncio.sleep(backoff)
        except Exception as exc:
            if not req.future.done():
                req.future.set_exception(exc)
        finally:
            _request_queue.task_done()
            await asyncio.sleep(LLM_BATCH_WINDOW)


def ensure_worker_running():
    """Called once at startup (from FusionEngine.__init__) to boot the worker."""
    global _worker_task
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _worker_task is None or _worker_task.done():
        _worker_task = loop.create_task(_worker())
        logger.info("[LLMClient] Worker task created.")


async def _enqueue(system_prompt: str, user_prompt: str) -> str:
    """Push a request and await its Future — suspends caller until worker resolves it."""
    loop = asyncio.get_running_loop()
    req = _LLMRequest(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        future=loop.create_future(),
    )
    await _request_queue.put(req)
    return await req.future


# ── public API ────────────────────────────────────────────────────────────────

_CLASSIFY_SYSTEM = """You are a speech-act classifier for technical job interviews.
Given a transcript utterance, classify it as exactly ONE of:
  • "Candidate Answer"   — the speaker is responding to a question, explaining
                           experience, or demonstrating knowledge.
  • "Interviewer Question" — the speaker is asking a question, prompting the
                             candidate, or evaluating them.
  • "Other"              — chit-chat, logistics, silence filler, or unclear.

Reply with ONLY the label and nothing else."""


async def classify_utterance(text: str) -> str:
    """
    Returns one of: 'Candidate Answer', 'Interviewer Question', 'Other'.
    Falls back to 'Other' on any error so the fusion engine can keep running.
    """
    if not text.strip():
        return "Other"
    try:
        label = await _enqueue(
            system_prompt=_CLASSIFY_SYSTEM,
            user_prompt=f'Utterance: "{text}"',
        )
        # Normalise in case the model adds punctuation or extra whitespace
        for valid in ("Candidate Answer", "Interviewer Question", "Other"):
            if valid.lower() in label.lower():
                return valid
        logger.warning(f"[classify] Unexpected label: {label!r} — defaulting to Other")
        return "Other"
    except Exception as exc:
        logger.error(f"[classify] LLM call failed: {exc}")
        return "Other"


_EXPLAIN_SYSTEM = """You are an AI assistant helping a recruiter understand why
the candidate identification system flagged a specific meeting participant as the
most likely interview candidate.

Write exactly 2 clear, plain-English sentences (no bullet points, no markdown).
Sentence 1: summarise the top 2 signals that drove the high confidence score.
Sentence 2: note any caveats or weaker signals that introduced uncertainty."""


async def generate_explanation(
    top_participant: str,
    scores: dict,
    signals: dict,
) -> str:
    """
    Generates a 2-sentence plain-English explanation for why `top_participant`
    was identified as the candidate.

    `scores`  — {participant_id: {"raw": float, "normalised": float}}
    `signals` — {participant_id: {signal_name: value, ...}}
    """
    pid_signals = signals.get(top_participant, {})
    pid_scores = scores.get(top_participant, {})

    user_prompt = (
        f"Participant identified as candidate: {top_participant}\n"
        f"Normalised confidence: {pid_scores.get('normalised', 0):.1%}\n"
        f"Signal breakdown:\n"
        f"  • Name match score   : {pid_signals.get('name_match', 0):.2f} / 1.0  (weight 25%)\n"
        f"  • Role score         : {pid_signals.get('role', 0):.2f} / 1.0  (weight 40%)\n"
        f"  • Behavioural score  : {pid_signals.get('behavioural', 0):.2f} / 1.0  (weight 20%)\n"
        f"  • Speaking duration  : {pid_signals.get('speaking_duration', 0):.2f} / 1.0  (weight 15%)\n"
        f"  • Webcam on          : {pid_signals.get('webcam_on', False)}\n"
        f"  • Screen share off   : {pid_signals.get('screen_share_off', True)}\n"
        f"  • Joined on time     : {pid_signals.get('joined_on_time', False)}\n"
        f"  • Utterance labels   : {pid_signals.get('utterance_labels', [])}\n"
    )
    try:
        return await _enqueue(
            system_prompt=_EXPLAIN_SYSTEM,
            user_prompt=user_prompt,
        )
    except Exception as exc:
        logger.error(f"[explain] LLM call failed: {exc}")
        return (
            f"{top_participant} had the strongest combined signal across name "
            "match and role classification. Some signals are still accumulating "
            "as the call progresses."
        )