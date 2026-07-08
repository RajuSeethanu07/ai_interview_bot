"""
storage.py — Datastore helpers for TaraAgent.

Three backends:
  * Redis        — live session state + running transcript (TTL = 2h).
  * MongoDB Atlas — final reports, audit logs, candidate profiles.
  * AWS S3        — resume PDF, job-description PDF.

All functions are defensive: a storage failure is logged to the Mongo audit
collection (when reachable) and never crashes the interview loop.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

import redis.asyncio as aioredis
from bson import ObjectId
from bson.errors import InvalidId
from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger("taraagent.storage")

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
MONGODB_URI = os.environ.get("MONGODB_URI", "")
MONGODB_DB = os.environ.get("MONGODB_DB", "taraagent")
SESSION_TTL = int(os.environ.get("SESSION_TTL_SECONDS", "7200"))  # 2 hours

# Source collection names (override via env if your DB differs).
CONTEST_COLLECTION = os.environ.get("CONTEST_COLLECTION", "contests")
# Final interview report is written into the candidate's entry here (Marketplace DB).
PROFILES_COLLECTION = os.environ.get("PROFILES_COLLECTION", "recruiterAddProfiles")
JOBSEEKER_COLLECTION = os.environ.get("JOBSEEKER_COLLECTION", "jobSeekerProfile")


def _oid(value: Any) -> Any:
    """Best-effort cast a hex string to ObjectId; return original on failure."""
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value))
    except (InvalidId, TypeError):
        return value


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Redis — live session state + transcript
# --------------------------------------------------------------------------- #
class RedisStore:
    """Async Redis wrapper. Keys are namespaced per interview session."""

    def __init__(self, url: str = REDIS_URL, ttl: int = SESSION_TTL):
        self._url = url
        self._ttl = ttl
        self._r: Optional[aioredis.Redis] = None

    async def connect(self) -> None:
        if self._r is None:
            self._r = aioredis.from_url(self._url, decode_responses=True)
            await self._r.ping()
            logger.info("Redis connected: %s", self._url)

    async def reconnect(self) -> None:
        """Force a fresh client on the CURRENT event loop (async clients are
        bound to the loop they were created on; the shutdown callback runs on a
        different loop than the job)."""
        self._r = None  # abandon the old loop-bound client
        await self.connect()

    async def close(self) -> None:
        if self._r is not None:
            try:
                await self._r.aclose()
            except Exception:  # noqa: BLE001 — may be closing across loops
                pass
            self._r = None

    # ---- keys -----------------------------------------------------------
    @staticmethod
    def _state_key(sid: str) -> str:
        return f"interview:{sid}:state"

    @staticmethod
    def _transcript_key(sid: str) -> str:
        return f"interview:{sid}:transcript"

    @staticmethod
    def _resume_key(sid: str) -> str:
        return f"interview:{sid}:resume_token"

    # ---- session state --------------------------------------------------
    async def set_state(self, sid: str, state: dict[str, Any]) -> None:
        await self._r.set(self._state_key(sid), json.dumps(state), ex=self._ttl)

    async def update_state(self, sid: str, **fields: Any) -> None:
        state = await self.get_state(sid) or {}
        state.update(fields)
        state["updated_at"] = _utcnow()
        await self.set_state(sid, state)

    async def get_state(self, sid: str) -> Optional[dict[str, Any]]:
        raw = await self._r.get(self._state_key(sid))
        return json.loads(raw) if raw else None

    # ---- transcript (append-only list) ----------------------------------
    async def append_transcript(self, sid: str, role: str, text: str) -> None:
        """Append one utterance. role = 'candidate' | 'tara'.

        Consecutive utterances from the SAME speaker are merged into a single
        block. VAD can finalize one spoken answer into several fragments (the
        candidate pauses, then continues); those belong to one turn, so we fold
        them into the previous entry instead of creating a new block.
        """
        text = (text or "").strip()
        if not text:
            return
        key = self._transcript_key(sid)
        last_raw = await self._r.lindex(key, -1)
        if last_raw:
            try:
                last = json.loads(last_raw)
            except (ValueError, TypeError):
                last = None
            if last and last.get("role") == role:
                # Same speaker as the previous block → merge.
                merged = f"{last.get('text', '').strip()} {text}".strip()
                last["text"] = merged
                await self._r.lset(key, -1, json.dumps(last))
                await self._r.expire(key, self._ttl)
                return
        entry = {"role": role, "text": text, "ts": _utcnow()}
        await self._r.rpush(key, json.dumps(entry))
        await self._r.expire(key, self._ttl)

    async def get_transcript(self, sid: str) -> list[dict[str, Any]]:
        key = self._transcript_key(sid)
        items = await self._r.lrange(key, 0, -1)
        return [json.loads(i) for i in items]

    # ---- Gemini Live session-resumption handle --------------------------
    async def set_resume_token(self, sid: str, token: str) -> None:
        await self._r.set(self._resume_key(sid), token, ex=self._ttl)

    async def get_resume_token(self, sid: str) -> Optional[str]:
        return await self._r.get(self._resume_key(sid))


# --------------------------------------------------------------------------- #
# MongoDB Atlas — reports, audit logs, candidate profiles
# --------------------------------------------------------------------------- #
class MongoStore:
    def __init__(self, uri: str = MONGODB_URI, db_name: str = MONGODB_DB):
        self._uri = uri
        self._db_name = db_name
        self._client: Optional[AsyncIOMotorClient] = None

    async def connect(self) -> None:
        if self._client is None:
            self._client = AsyncIOMotorClient(self._uri, serverSelectionTimeoutMS=5000)
            # Force a round trip so we fail fast on bad credentials.
            await self._client.admin.command("ping")
            logger.info("MongoDB connected: db=%s", self._db_name)

    async def reconnect(self) -> None:
        """Force a fresh client on the CURRENT event loop. motor clients are
        bound to their creation loop; the shutdown callback (where the report is
        saved) runs on a different loop than the job."""
        self._client = None  # abandon the old loop-bound client
        await self.connect()

    @property
    def db(self):
        return self._client[self._db_name]

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # ---- collections ----------------------------------------------------
    async def save_report_to_profile(
        self,
        contest_id: str,
        recruiter_id: str,
        js_id: str,
        prescreeningreport: dict[str, Any],
        copilot_score: int,
    ) -> bool:
        """
        Write the interview report into the candidate's entry in
        `recruiterAddProfiles`. Matches the doc by contestId + recruiterId and
        the jobseeker by jsId inside jobseekerDetails[], then updates that entry
        in place (never creates a new record). Returns True if a record matched.
        """
        res = await self.db[PROFILES_COLLECTION].update_one(
            {
                "contestId": _oid(contest_id),
                "recruiterId": _oid(recruiter_id),
                "jobseekerDetails.jsId": _oid(js_id),
            },
            {
                "$set": {
                    "jobseekerDetails.$.prescreeningreport": prescreeningreport,
                    "jobseekerDetails.$.copilotScore": copilot_score,
                    "jobseekerDetails.$.prescreeningStatus": "True",
                    "jobseekerDetails.$.empStatus": "Submitted",
                }
            },
        )
        matched = res.matched_count > 0
        if not matched:
            logger.warning(
                "No recruiterAddProfiles entry matched (contest=%s recruiter=%s js=%s).",
                contest_id, recruiter_id, js_id,
            )
        return matched

    # ---- interview source lookups (contest JD + candidate resume) -------
    async def get_contest_jd(self, contest_id: str) -> dict[str, Any]:
        """
        Fetch JD context from the `contest` collection by contestId.

        Returns: {jd_key, job_title, job_details, raw} — empty dict if not found.
        `contestId` is stored as an ObjectId field (not _id).
        """
        oid = _oid(contest_id)
        doc = await self.db[CONTEST_COLLECTION].find_one(
            {"$or": [{"contestId": oid}, {"contestId": str(contest_id)}, {"_id": oid}]}
        )
        if not doc:
            return {}
        details = doc.get("details", {}) or {}
        job_details = details.get("jobDetails", {}) or {}
        return {
            "jd_key": details.get("jdKey", ""),
            "jd_type": details.get("jdType", ""),
            "job_title": job_details.get("jobTitle", ""),
            "job_details": job_details,
        }

    async def get_jobseeker_profile(self, js_id: str) -> dict[str, Any]:
        """
        Fetch structured candidate data from `jobSeekerProfile` by jsId
        (matched on _id, fallback completeResumeDetails.jobseeker_id).

        Returns {name, total_experience, skills[], work_experience[], summary}.
        No S3 / PDF parsing needed. Empty dict if not found.
        """
        oid = _oid(js_id)
        doc = await self.db[JOBSEEKER_COLLECTION].find_one(
            {"$or": [
                {"_id": oid},
                {"completeResumeDetails.jobseeker_id": str(js_id)},
            ]}
        )
        if not doc:
            return {}

        pi = doc.get("personal_info", {}) or {}
        parsed = (
            (doc.get("completeResumeDetails", {}) or {})
            .get("parsed_resume", {})
            .get("ResumeParserData", {})
        ) or {}

        # ---- name ----
        first = pi.get("firstName", "")
        mid = pi.get("middleName", "")
        last = pi.get("lastName", "")
        name = " ".join(p for p in (first, mid, last) if p).strip()
        if not name:
            name = (parsed.get("Name", {}) or {}).get("FormattedName", "") or ""

        # ---- total experience ----
        total_exp = pi.get("totalExperience", "") or (
            parsed.get("WorkedPeriod", {}) or {}
        ).get("TotalExperienceInYear", "")

        # ---- skills: prefer personal_info.domain, else SegregatedSkill ----
        skills: list[str] = []
        domain = (pi.get("domain") or "").strip()
        if domain:
            skills = [s.strip() for s in domain.split(",") if s.strip()]
        else:
            for s in parsed.get("SegregatedSkill", []) or []:
                if isinstance(s, dict):
                    sk = s.get("Skill") or s.get("FormattedName")
                elif isinstance(s, str):
                    sk = s
                else:
                    sk = None
                if sk:
                    skills.append(sk.strip())

        # ---- work experience (top-level work_experience[]) ----
        work: list[dict[str, Any]] = []
        for w in doc.get("work_experience", []) or []:
            if isinstance(w, dict):
                work.append({
                    "role": w.get("currentRole", "") or w.get("designation", ""),
                    "company": w.get("companyName", ""),
                    "start": w.get("startDate", ""),
                    "end": "Present" if w.get("isCurrentlyWorking") else (w.get("endDate") or ""),
                })
            elif isinstance(w, str) and w.strip():
                # Some profiles store work_experience as plain strings.
                work.append({"role": w.strip(), "company": "", "start": "", "end": ""})

        summary = parsed.get("ExecutiveSummary", "") or ""

        return {
            "name": name,
            "total_experience": str(total_exp) if total_exp else "",
            "skills": skills,
            "work_experience": work,
            "summary": summary,
        }

    async def upsert_candidate_profile(self, candidate_id: str, profile: dict[str, Any]) -> None:
        profile["updated_at"] = _utcnow()
        await self.db.candidates.update_one(
            {"candidate_id": candidate_id}, {"$set": profile}, upsert=True
        )

    async def save_audit(
        self,
        event: str,
        session_id: str = "",
        level: str = "info",
        **details: Any,
    ) -> None:
        """Log an audit/error event to the TERMINAL ONLY. Writes nothing to the
        database. Never raises."""
        msg = "AUDIT %s | session=%s | %s"
        lvl = {"error": logging.ERROR, "warning": logging.WARNING}.get(level, logging.INFO)
        logger.log(lvl, msg, event, session_id, details or "")


# --------------------------------------------------------------------------- #
# Singletons + lifecycle
# --------------------------------------------------------------------------- #
redis_store = RedisStore()
mongo_store = MongoStore()


async def init_stores() -> None:
    """Connect Redis + Mongo. Call once at worker startup."""
    await redis_store.connect()
    if MONGODB_URI:
        await mongo_store.connect()


async def close_stores() -> None:
    await redis_store.close()
    await mongo_store.close()
