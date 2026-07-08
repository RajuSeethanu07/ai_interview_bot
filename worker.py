"""
worker.py — TaraAgent LiveKit worker.

Flow:
  1. Worker registers with LiveKit Cloud and waits for interview rooms.
  2. On a job, it joins the candidate's room, loads context (resume + JD 
     , candidate profile from Mongo), and seeds session state in Redis.
  3. An AgentSession runs Gemini Live (RealtimeModel) for real-time
     bidirectional voice. Tara (the agent) interviews the candidate.
  4. Both sides' transcripts are streamed to Redis as they arrive.
  5. The interview ends when Tara calls the `end_interview` tool OR a hard
     timeout fires. The report is then generated asynchronously.

Hooks implemented (per architecture spec):
  * on_enter            — Tara greets and starts the interview.
  * transcript capture  — conversation_item_added -> Redis.
  * _end_interview      — function tool + unified shutdown path.
  * _generate_report    — post-interview report (Gemini 2.5 Pro).

Auth: Gemini Live + report both use the Google AI Studio API key only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from livekit import agents
from livekit.agents import (
    Agent,
    AgentSession,
    ChatContext,
    JobContext,
    RunContext,
    WorkerOptions,
    function_tool,
)

import gemini_live_client
import report_generator
from storage import close_stores, init_stores, mongo_store, redis_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("taraagent.worker")

# Silence very chatty third-party DEBUG logs (pymongo heartbeats, asyncio, etc.)
for _noisy in ("pymongo", "asyncio", "urllib3", "websockets", "botocore", "boto3",
               "google_genai", "httpx", "httpcore"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

MAX_DURATION = int(os.environ.get("INTERVIEW_MAX_DURATION_SECONDS", "1800"))
MAX_QUESTIONS = int(os.environ.get("INTERVIEW_MAX_QUESTIONS", "12"))
MIN_QUESTIONS = int(os.environ.get("INTERVIEW_MIN_QUESTIONS", "5"))
# Silence handling (based on candidate SPEECH activity, not finalized answers):
# nudge after N seconds with no speech, end if silence continues past the end
# threshold. A long/continuous answer keeps resetting the timer (they're speaking).
SILENCE_NUDGE_S = int(os.environ.get("SILENCE_NUDGE_SECONDS", "20"))
SILENCE_END_S = int(os.environ.get("SILENCE_END_SECONDS", "60"))
# The 3.1 Live model has no generate_reply, so Tara can't speak proactively.
# We inject these as COMPLETED user turns (turn_complete=True) straight into the
# Gemini session to trigger her greeting and her goodbye. Both are filtered out
# of the saved transcript so they never appear in the report.
KICKOFF_MESSAGE = "Hello, I'm ready to begin the interview."
GOODBYE_TRIGGER = (
    "The interview is now complete. Thank the candidate warmly for their time "
    "and responses, say this concludes the technical interview session, and say "
    "a brief goodbye. Keep it short."
)
# Texts we inject ourselves — never store these as candidate turns.
_INJECTED_TEXTS = {KICKOFF_MESSAGE, GOODBYE_TRIGGER}

# If Tara's turn contains any of these, she is concluding — end the interview
# automatically (she may speak a goodbye without calling the end_interview tool).
FAREWELL_MARKERS = (
    "have a great day", "have a wonderful day", "rest of your day",
    "hear back from us", "hear back soon",
    "all the best", "best of luck", "wish you the best",
    "this concludes", "that concludes", "concludes our interview",
    "goodbye", "take care",
)

# Q&A-phase phrases: when Tara invites the candidate's own questions. Turns
# containing these must NOT be counted as interview questions, and must NOT
# trigger farewell auto-end (she says "any other questions?" before closing).
QA_PHRASES = (
    "do you have any questions",
    "any other questions",
    "anything else you'd like to ask",
    "any questions for me",
    "questions about the role",
)

# Re-ask / clarification turns (repeat request, language enforcement). These
# are NOT new interview questions and must NOT count toward the question limit.
REASK_PHRASES = (
    "repeat your answer",
    "repeat that in english",
    "answer in english",
    "please repeat",
    "could you repeat",
    "say that again",
    "in english",
    "didn't catch",
    "did not catch",
    "come again",
    # clarification / rephrase turns — not new questions
    "could you clarify",
    "please clarify",
    "what you mean",
    "it seems like i missed",
    "i missed something",
    "i was asking",
    # silence-nudge / check-in turns — not new questions
    "still with me",
    "still there",
    "just checking in",
    "are you still there",
    "take your time",
    "when you're ready",
    "when you are ready",
    "need a moment",
    "heard my last question",
    "let me know when you're ready",
    "ready to hear",
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


import re

# Major non-Latin world scripts (Indic, CJK, Hangul, Kana, Arabic, Cyrillic,
# Hebrew, Greek, Thai). A transcript line containing ANY of these is treated as
# non-English — it is DROPPED (not saved, not shown, not scored). The interview
# runs in English only; Tara's instruction asks the candidate to answer in
# English, so only clean English lines reach the report.
_NON_LATIN = re.compile(
    "["
    "Ͱ-Ͽ"   # Greek
    "Ѐ-ӿ"   # Cyrillic
    "֐-׿"   # Hebrew
    "؀-ۿ"   # Arabic
    "ऀ-෿"   # Indic (Devanagari, Bengali, Gurmukhi, Telugu, Tamil, ...)
    "฀-๿"   # Thai
    "぀-ヿ"   # Hiragana + Katakana (Japanese)
    "㄰-㆏"   # Hangul compatibility jamo
    "㐀-䶿"   # CJK extension A
    "一-鿿"   # CJK unified (Chinese / Kanji)
    "가-힯"   # Hangul syllables (Korean)
    "]"
)


def _is_non_english(text: str) -> bool:
    """True if the line contains any non-Latin script (foreign language or ASR
    hallucination). Such lines are dropped rather than saved/translated."""
    return bool(text) and bool(_NON_LATIN.search(text))


def _structured_jd_text(job_details: dict[str, Any]) -> str:
    """Build readable JD text from the structured contest.jobDetails object."""
    if not job_details:
        return ""

    def _stringify(val: Any) -> str:
        """Safely turn a JD field into text — handles strings, and lists that may
        contain strings OR dicts (e.g. locations = [{label,value,...}, ...])."""
        if isinstance(val, list):
            items = []
            for it in val:
                if isinstance(it, str):
                    items.append(it.strip())
                elif isinstance(it, dict):
                    items.append(str(it.get("label") or it.get("value") or "").strip())
                else:
                    items.append(str(it).strip())
            return ", ".join(i for i in items if i)
        if isinstance(val, dict):
            return str(val.get("label") or val.get("value") or "").strip()
        return str(val).strip()

    parts: list[str] = []
    if job_details.get("jobTitle"):
        parts.append(f"Job Title: {_stringify(job_details['jobTitle'])}")
    for label, key in (("Experience", "experience"), ("Employment", "empType"),
                       ("Mode of Work", "modeOfWork"), ("Locations", "locations")):
        val = job_details.get(key)
        if val:
            s = _stringify(val)
            if s:
                parts.append(f"{label}: {s}")
    if job_details.get("mustHaveSkills"):
        parts.append("Must-have skills: " + _stringify(job_details["mustHaveSkills"]))
    if job_details.get("goodToHave"):
        parts.append("Good to have: " + _stringify(job_details["goodToHave"]))
    if job_details.get("shortDescription"):
        parts.append("\nDescription:\n" + str(job_details["shortDescription"]))
    return "\n".join(parts)



def _parse_job_metadata(ctx: JobContext) -> dict[str, Any]:
    """
    Read interview parameters passed via room metadata (JSON), e.g.:
      {
        "candidate_id": "...", "candidate_name": "...",
        "role_title": "...",
        "resume_s3_key": "resumes/abc.pdf",
        "jd_s3_key": "jds/xyz.pdf"
      }
    """
    raw = ""
    try:
        raw = ctx.room.metadata or ""
    except Exception:  # noqa: BLE001
        pass
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Room metadata is not valid JSON; ignoring.")
        return {}


# --------------------------------------------------------------------------- #
# The Tara interviewer agent
# --------------------------------------------------------------------------- #
class TaraInterviewer(Agent):
    def __init__(self, *, instructions: str, session_id: str, candidate_name: str,
                 max_questions: int = MAX_QUESTIONS, chat_ctx: ChatContext | None = None):
        super().__init__(instructions=instructions, chat_ctx=chat_ctx)
        self._session_id = session_id
        self._candidate_name = candidate_name
        self._max_questions = max_questions
        self.question_count = 0
        self._tara_turns = 0
        self._ending = False
        self.end_requested = asyncio.Event()
        self.end_reason = "completed"
        # Final-question handling: when the max-th question is asked we DON'T end
        # immediately — we wait for the candidate to answer it, then end.
        self._final_asked = False
        self._final_end_task: asyncio.Task | None = None
        # True once Tara has delivered a closing/goodbye — used to drop any
        # duplicate goodbye turn and to skip injecting a second closing.
        self.said_farewell = False
        # Last time the candidate was SPEAKING (monotonic) — for the silence
        # watchdog. Updated on user_state_changed == "speaking".
        self.last_speech_ts = time.monotonic()
        # True while the candidate is actively speaking — the watchdog must
        # NEVER nudge mid-answer, even for a long continuous monologue.
        self.user_speaking = False

    # ---- hard question-count enforcement --------------------------------
    def note_tara_turn(self, text: str) -> None:
        """Called per Tara utterance. Counts questions; force-ends at the cap."""
        if self._ending:
            return
        self._tara_turns += 1
        lower = text.lower()

        # Q&A phase = Tara inviting the candidate's own questions. Don't let it
        # trigger farewell auto-end and don't count it as an interview question.
        is_qa_phase = any(p in lower for p in QA_PHRASES)
        # Re-ask/clarification (repeat request, "answer in English") — not a new
        # question; must not count toward the limit.
        is_reask = any(p in lower for p in REASK_PHRASES)

        # Auto-end when Tara delivers a goodbye/closing (she may speak it without
        # calling the end_interview tool). Skip the greeting turn + Q&A phase.
        if self._tara_turns > 1 and not is_qa_phase:
            if any(m in lower for m in FAREWELL_MARKERS):
                logger.info("Farewell detected in Tara's turn; ending interview.")
                self.said_farewell = True
                asyncio.create_task(self._force_end("completed"))
                return

        # The first Tara turn is always the greeting + self-introduction prompt,
        # so it counts as question 1 even if phrased without a '?'. After that, a
        # turn counts as a question when it has a '?' AND is not the Q&A invite
        # or a re-ask/clarification turn.
        is_question = self._tara_turns == 1 or ("?" in text and not is_qa_phase and not is_reask)
        if is_question:
            self.question_count += 1
            logger.info("Question %d/%d (session=%s)",
                        self.question_count, self._max_questions, self._session_id)
            if self.question_count == self._max_questions:
                # Final question asked — wait for the candidate to answer it,
                # then end (handled in note_candidate_turn). Do NOT end now.
                self._final_asked = True
                logger.info("Final question asked; awaiting candidate's answer before ending.")
            elif self.question_count > self._max_questions:
                # Overshoot backstop — she asked beyond the cap without concluding.
                asyncio.create_task(self._force_end("question_limit"))

    def note_candidate_turn(self) -> None:
        """Called per candidate utterance. After the final question is asked, the
        candidate's answer to it triggers the end — debounced so multi-chunk
        answers finish before we conclude."""
        if self._ending or not self._final_asked:
            return
        if self._final_end_task and not self._final_end_task.done():
            self._final_end_task.cancel()  # more of the answer arrived → wait again
        self._final_end_task = asyncio.create_task(self._end_after_final_answer())

    async def _end_after_final_answer(self) -> None:
        try:
            await asyncio.sleep(4)  # let the final answer settle (chunks stop)
        except asyncio.CancelledError:
            return
        logger.info("Final answer received; ending interview (question_limit).")
        await self._force_end("question_limit")

    async def _force_end(self, reason: str) -> None:
        if self._ending:
            return
        self._ending = True
        self.end_reason = reason
        logger.info("Forcing end (%s) at %d questions (session=%s)",
                    reason, self.question_count, self._session_id)
        await mongo_store.save_audit(f"interview_end_{reason}", session_id=self._session_id,
                                     questions=self.question_count)
        # NOTE: 3.1 Live has no generate_reply, so we don't script a closing line
        # here. Gemini typically delivers its own wrap-up turn before this fires.
        self.end_requested.set()

    # ---- on_enter hook: Tara starts the conversation --------------------
    async def on_enter(self) -> None:
        logger.info("Tara entering room for session %s", self._session_id)
        await redis_store.update_state(self._session_id, status="in_progress")
        await mongo_store.save_audit("interview_started", session_id=self._session_id)
        # No generate_reply on the 3.1 Live model. The seeded KICKOFF_MESSAGE in
        # the agent's initial chat_ctx makes Gemini produce the first turn
        # (greeting + self-intro), guided by the system instruction.

    # ---- function tool: end the interview -------------------------------
    @function_tool()
    async def end_interview(self, ctx: RunContext, reason: str = "completed") -> str:
        """Call this when the interview is complete or the candidate asks to stop.

        Args:
            reason: short reason the interview is ending.
        """
        logger.info("end_interview tool called (session=%s reason=%s)", self._session_id, reason)
        if self._ending:
            return "Interview already ending."
        self._ending = True
        self.end_reason = reason or "completed"
        # 3.1 Live has no generate_reply; Gemini delivers its goodbye as the same
        # turn that calls this tool. We just signal end.
        self.end_requested.set()
        return "Interview ended."


# --------------------------------------------------------------------------- #
# Transcript capture
# --------------------------------------------------------------------------- #
def _wire_transcript_capture(
    session: AgentSession, session_id: str, agent: "TaraInterviewer", room
) -> None:
    """Persist every finalized utterance (both sides) to Redis; count questions;
    publish the text to the room so the candidate's UI can display it live."""

    async def _publish_line(role: str, text: str) -> None:
        try:
            payload = json.dumps({"type": "transcript", "role": role, "text": text})
            await room.local_participant.publish_data(
                payload.encode("utf-8"), reliable=True, topic="transcript"
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to publish transcript line.")

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:  # ev.item is a chat message
        try:
            item = ev.item
            role = getattr(item, "role", "")
            text = getattr(item, "text_content", None)
            if callable(text):
                text = text()
            if not text:
                content = getattr(item, "content", None)
                if isinstance(content, list):
                    text = " ".join(str(c) for c in content if isinstance(c, str))
                else:
                    text = str(content or "")
            mapped = "tara" if role == "assistant" else "candidate"
            clean = (text or "").strip()
            # Drop our injected trigger turns — they are not real candidate turns.
            if mapped == "candidate" and clean in _INJECTED_TEXTS:
                return
            # Drop non-English candidate lines (foreign language or ASR
            # hallucination) — don't save, don't show, don't score. Tara asks
            # the candidate to answer in English (per her instruction).
            if mapped == "candidate" and _is_non_english(clean):
                logger.info("Dropped non-English candidate line: %r", clean[:60])
                return
            # Drop extra Tara turns after the closing: Gemini often emits the
            # goodbye as two fragments ("...That concludes our" + "Thank you,
            # Narayan,"). Once Tara has delivered a farewell, skip ANY further
            # Tara turn (keyword or not) so the report shows one closing block.
            if clean and mapped == "tara" and agent.said_farewell:
                logger.info("Dropped extra Tara turn after farewell.")
                return
            if clean:
                # Any real utterance (candidate answer or Tara question) is
                # activity — restart the silence clock so it counts only true
                # dead air after the last thing said.
                agent.last_speech_ts = time.monotonic()
                asyncio.create_task(redis_store.append_transcript(session_id, mapped, clean))
                asyncio.create_task(_publish_line(mapped, clean))
                if mapped == "tara":
                    agent.note_tara_turn(clean)       # question count / farewell
                else:
                    agent.note_candidate_turn()        # ends after final answer
        except Exception:  # noqa: BLE001
            logger.exception("Failed to capture transcript item.")

    # Reset the silence timer on ANY conversation activity, so it only advances
    # during TRUE dead air (Tara finished speaking AND the candidate is not
    # speaking). Resets on:
    #   - candidate speaking (user_state == speaking)
    #   - any agent state change (Tara speaking/thinking/just-finished her turn)
    # This prevents false nudges during Tara's own (long) greeting/question and
    # never counts a long candidate answer as silence.
    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        # Reset on speaking (candidate talking) AND listening (candidate just
        # STOPPED talking — a long answer must not eat the silence budget; the
        # 20s clock should start only AFTER they finish, not when they began).
        state = getattr(ev, "new_state", None)
        agent.user_speaking = (state == "speaking")
        if state in ("speaking", "listening"):
            agent.last_speech_ts = time.monotonic()

    # THE reliable "candidate is talking right now" signal. The Gemini Live
    # plugin does NOT flip user_state to "speaking" during a normal answer — it
    # only emits input_speech_started when interrupting Tara. But it DOES stream
    # interim candidate transcription (is_final=False) as the candidate speaks,
    # surfaced here as user_input_transcribed. Reset the silence clock on every
    # chunk so a long or slow-starting answer is never mistaken for dead air.
    @session.on("user_input_transcribed")
    def _on_user_transcribed(ev) -> None:
        agent.last_speech_ts = time.monotonic()
        agent.user_speaking = not getattr(ev, "is_final", False)

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:
        agent.last_speech_ts = time.monotonic()

    # Best-effort: persist Gemini Live session-resumption handle if surfaced.
    @session.on("session_resumption_updated")
    def _on_resume(ev) -> None:
        token = getattr(ev, "handle", None) or getattr(ev, "token", None)
        if token:
            asyncio.create_task(redis_store.set_resume_token(session_id, str(token)))


# --------------------------------------------------------------------------- #
# Context loaders (JD + resume from structured DB collections)
# --------------------------------------------------------------------------- #
def _structured_resume_text(prof: dict[str, Any]) -> str:
    """Build readable resume text from structured jobSeekerProfile fields."""
    parts: list[str] = []
    if prof.get("name"):
        parts.append(f"Name: {prof['name']}")
    if prof.get("total_experience"):
        parts.append(f"Total Experience: {prof['total_experience']} years")
    if prof.get("skills"):
        parts.append("Skills: " + ", ".join(prof["skills"]))
    if prof.get("summary"):
        parts.append("Summary: " + prof["summary"])
    work = prof.get("work_experience") or []
    if work:
        lines = []
        for w in work:
            role = w.get("role", "")
            comp = w.get("company", "")
            start, end = w.get("start", ""), w.get("end", "")
            span = f" ({start} to {end})" if (start or end) else ""
            lines.append(f"- {role} at {comp}{span}".strip())
        parts.append("Work Experience:\n" + "\n".join(lines))
    return "\n".join(parts)


async def _load_jd(contest_id: str, session_id: str) -> dict[str, Any]:
    """JD from the contests collection (structured jobDetails). No S3."""
    if not contest_id:
        return {}
    contest = await mongo_store.get_contest_jd(contest_id)
    if not contest:
        logger.warning("No contest doc for contestId=%s", contest_id)
        await mongo_store.save_audit("contest_not_found", session_id=session_id,
                                     level="warning", contestId=contest_id)
        return {}
    job_details = contest.get("job_details", {}) or {}
    return {
        "role_title": contest.get("job_title", ""),
        "job_description": _structured_jd_text(job_details),
        "primary_skills": job_details.get("mustHaveSkills", []) or [],
        "secondary_skills": job_details.get("goodToHave", []) or [],
    }


async def _load_resume(js_id: str, session_id: str) -> dict[str, Any]:
    """Candidate context from jobSeekerProfile (structured). No S3/PDF."""
    if not js_id:
        return {}
    prof = await mongo_store.get_jobseeker_profile(js_id)
    if not prof:
        logger.warning("No jobSeekerProfile for jsId=%s", js_id)
        await mongo_store.save_audit("profile_not_found", session_id=session_id,
                                     level="warning", jsId=js_id)
        return {}
    return {
        "candidate_name": prof.get("name", ""),
        "resume_text": _structured_resume_text(prof),
    }


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
async def entrypoint(ctx: JobContext) -> None:
    # Connect to LiveKit and open datastores CONCURRENTLY (Mongo Atlas srv
    # connect alone can take many seconds; don't pay for it sequentially).
    t_boot = time.perf_counter()
    await asyncio.gather(ctx.connect(), init_stores())
    logger.info("connect+init_stores took %.2fs", time.perf_counter() - t_boot)

    session_id = ctx.room.name
    meta = _parse_job_metadata(ctx)

    # ---- Inputs: the three IDs drive all context lookups ----------------
    contest_id = meta.get("contestId", "")
    js_id = meta.get("jsId", "")
    recruiter_id = meta.get("recruiterId", "")

    logger.info(
        "Job room=%s contestId=%s jsId=%s recruiterId=%s",
        session_id, contest_id, js_id, recruiter_id,
    )

    # Require all three IDs — without them there is no JD/resume context and no
    # way to key the report. Abort cleanly rather than run a context-less interview.
    if not contest_id or not js_id or not recruiter_id:
        logger.error("Missing required IDs in room metadata — aborting job.")
        await mongo_store.save_audit("missing_ids", session_id=session_id, level="error")
        ctx.shutdown()
        return

    # ---- Load JD + resume CONCURRENTLY; blocking S3/PDF work runs in
    #      threads so it never freezes the event loop. Whole step is bounded
    #      by CONTEXT_LOAD_TIMEOUT so Tara always starts quickly.
    t0 = time.perf_counter()
    jd_res, cv_res = await asyncio.gather(
        _load_jd(contest_id, session_id),
        _load_resume(js_id, session_id),
        return_exceptions=True,
    )
    if isinstance(jd_res, Exception):
        logger.exception("JD load failed", exc_info=jd_res)
        jd_res = {}
    if isinstance(cv_res, Exception):
        logger.exception("Resume load failed", exc_info=cv_res)
        cv_res = {}

    role_title = jd_res.get("role_title") or "the role"
    job_description = jd_res.get("job_description") or ""
    primary_skills = jd_res.get("primary_skills") or []
    secondary_skills = jd_res.get("secondary_skills") or []
    candidate_name = cv_res.get("candidate_name") or "the candidate"
    resume_text = cv_res.get("resume_text") or ""
    logger.info("Context loaded in %.2fs (session=%s)", time.perf_counter() - t0, session_id)

    # ---- Seed session state in Redis ------------------------------------
    await redis_store.set_state(
        session_id,
        {
            "session_id": session_id,
            "contest_id": contest_id,
            "js_id": js_id,
            "recruiter_id": recruiter_id,
            "candidate_name": candidate_name,
            "role_title": role_title,
            "status": "starting",
            "started_at": _utcnow(),
        },
    )

    # ---- Build Gemini Live model + Tara agent ---------------------------
    instructions = gemini_live_client.build_system_instruction(
        candidate_name=candidate_name,
        role_title=role_title,
        job_description=job_description,
        resume_text=resume_text,
        max_questions=MAX_QUESTIONS,
        min_questions=MIN_QUESTIONS,
    )
    resume_handle = await redis_store.get_resume_token(session_id)
    realtime_model = gemini_live_client.create_realtime_model(
        instructions, resume_handle=resume_handle
    )

    agent = TaraInterviewer(
        instructions=instructions,
        session_id=session_id,
        candidate_name=candidate_name,
        max_questions=MAX_QUESTIONS,
    )
    # allow_interruptions: candidate speaking cuts off Tara (barge-in).
    # min_interruption_duration low so even a quick start-of-answer interrupts.
    session = AgentSession(
        llm=realtime_model,
        allow_interruptions=True,
        min_interruption_duration=0.15,  # stop faster when candidate starts speaking
    )
    _wire_transcript_capture(session, session_id, agent, ctx.room)

    # Report generation is registered as a SHUTDOWN CALLBACK. LiveKit awaits
    # shutdown callbacks (up to shutdown_process_timeout=120s), so the slow
    # Gemini 2.5 Pro report always completes + saves — even when the candidate
    # leaving triggers an immediate job shutdown.
    report_state = {"done": False}

    async def _report_callback() -> None:
        if report_state["done"]:
            return
        report_state["done"] = True
        # This callback runs on a DIFFERENT event loop than the job. Rebind the
        # Redis + Mongo clients to THIS loop, else motor/redis raise
        # "Future attached to a different loop" and the report is lost.
        try:
            await redis_store.reconnect()
            await mongo_store.reconnect()
        except Exception:  # noqa: BLE001
            logger.exception("Store reconnect (report loop) failed.")
        try:
            await report_generator.generate_report(
                session_id,
                contest_id=contest_id,
                js_id=js_id,
                recruiter_id=recruiter_id,
                candidate_name=candidate_name,
                role_title=role_title,
                job_description=job_description,
                resume_text=resume_text,
                primary_skills=primary_skills,
                secondary_skills=secondary_skills,
                end_reason=agent.end_reason,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Report generation crashed.")
            await mongo_store.save_audit("report_crashed", session_id=session_id, level="error")
        finally:
            await close_stores()

    ctx.add_shutdown_callback(_report_callback)

    # If the candidate leaves (closes tab / clicks "End interview"), end now.
    @ctx.room.on("participant_disconnected")
    def _on_candidate_left(participant) -> None:  # noqa: ANN001
        if not agent.end_requested.is_set():
            logger.info("Candidate left (%s); ending interview.",
                        getattr(participant, "identity", "?"))
            agent.end_reason = "candidate_left"
            agent._ending = True
            agent.end_requested.set()

    t_start = time.perf_counter()
    await session.start(agent=agent, room=ctx.room)
    logger.info("session.start (Gemini Live connect) took %.2fs (session=%s)",
                time.perf_counter() - t_start, session_id)

    # Kick off Tara's greeting + self-intro by injecting a completed user turn
    # (3.1 has no generate_reply — see gemini_live_client patch). The `settle`
    # delay lets Gemini's setup handshake finish, else the turn is dropped.
    greeted = await gemini_live_client.send_completed_user_turn(
        realtime_model, KICKOFF_MESSAGE, settle=float(os.environ.get("GREETING_SETTLE_S", "3"))
    )
    if not greeted:
        logger.warning("Greeting trigger failed; Tara may not speak first.")
        await mongo_store.save_audit("greeting_trigger_failed", session_id=session_id, level="warning")

    # Reset the silence timer after the greeting (don't count connect/greeting time).
    agent.last_speech_ts = time.monotonic()

    # ---- Silence watchdog (speech-activity based) ----------------------------
    # Nudges the candidate after SILENCE_NUDGE_S of no speech; ends after
    # SILENCE_END_S. Resets whenever the candidate speaks (user_state_changed ==
    # "speaking"), so a long continuous answer never counts as silence.
    async def _silence_watchdog() -> None:
        nudged = False
        while not agent.end_requested.is_set():
            await asyncio.sleep(3)
            if agent._ending:
                return
            # Candidate is talking right now (even a long monologue) — never
            # nudge; keep the clock pinned to now.
            if agent.user_speaking:
                agent.last_speech_ts = time.monotonic()
                nudged = False
                continue
            idle = time.monotonic() - agent.last_speech_ts
            if idle < SILENCE_NUDGE_S:
                nudged = False          # candidate spoke recently → allow future nudge
            elif not nudged and idle >= SILENCE_NUDGE_S:
                nudged = True
                logger.info("No speech for %.0fs; nudging.", idle)
                await gemini_live_client.send_completed_user_turn(
                    realtime_model,
                    "[SYSTEM: The candidate has been silent for a while — they may "
                    "still be thinking or mid-answer.] In ONE short, gentle sentence, "
                    "check whether they are still there and want to continue. Do NOT "
                    "ask a new question and do NOT move on to the next topic — keep "
                    "your CURRENT question open and let them finish their answer.",
                    timeout=5,
                )
                # Count the next nudge / end-timeout from the nudge itself, not
                # from the last utterance (else it could re-fire almost at once).
                agent.last_speech_ts = time.monotonic()
            elif idle >= SILENCE_END_S:
                logger.info("No speech for %.0fs; ending interview.", idle)
                agent.end_reason = "candidate_silent"
                agent._ending = True
                agent.end_requested.set()
                return

    watchdog_task = asyncio.create_task(_silence_watchdog())

    # ---- Wait for end: tool call / question cap / candidate-left / silence / timeout ----
    try:
        await asyncio.wait_for(agent.end_requested.wait(), timeout=MAX_DURATION)
    except asyncio.TimeoutError:
        agent.end_reason = "timeout"
        logger.info("Interview hit hard timeout for session %s", session_id)
        await mongo_store.save_audit("interview_timeout", session_id=session_id, level="warning")

    watchdog_task.cancel()

    # End immediately once a goodbye/closing has been given.
    if agent.end_reason in ("candidate_left", "completed", "candidate_silent") or agent.said_farewell:
        # Goodbye already delivered, or candidate is gone/silent — end right away.
        # (said_farewell guards against injecting a 2nd closing on top of one
        # Tara already spoke.)
        await asyncio.sleep(0.5)
    else:  # question_limit or timeout — Tara hasn't said goodbye yet.
        # Inject a brief closing, give it a moment, then end promptly.
        await gemini_live_client.send_completed_user_turn(
            realtime_model, GOODBYE_TRIGGER, timeout=6
        )
        await asyncio.sleep(2)

    await redis_store.update_state(
        session_id, status="ended", end_reason=agent.end_reason, ended_at=_utcnow()
    )
    await mongo_store.save_audit("interview_ended", session_id=session_id, reason=agent.end_reason)

    # Close the session + leave the room so the candidate sees the thank-you
    # screen now. ctx.shutdown() then runs _report_callback (report saved there).
    try:
        await session.aclose()
    except Exception:  # noqa: BLE001
        logger.exception("Error closing AgentSession.")
    try:
        await ctx.room.disconnect()
    except Exception:  # noqa: BLE001
        logger.exception("Error disconnecting room.")

    ctx.shutdown()  # synchronous in this version — do NOT await


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Explicit dispatch: the worker registers under this agent_name, and the
    # token server requests it for every interview room it creates. This
    # guarantees the agent is dispatched to API-created rooms (automatic
    # dispatch is unreliable for pre-created rooms).
    # shutdown_process_timeout gives the post-interview report (Gemini 2.5 Pro)
    # enough time to finish + save before the job process is killed.
    agents.cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="tara-interviewer",
            shutdown_process_timeout=120,
        )
    )
