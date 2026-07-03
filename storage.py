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
# Final interview report is saved here (Marketplace DB).
REPORTS_COLLECTION = os.environ.get("REPORTS_COLLECTION", "aiInterview")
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

    async def close(self) -> None:
        if self._r is not None:
            await self._r.aclose()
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
        """Append one utterance. role = 'candidate' | 'tara'."""
        if not text or not text.strip():
            return
        entry = {"role": role, "text": text.strip(), "ts": _utcnow()}
        key = self._transcript_key(sid)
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

    @property
    def db(self):
        return self._client[self._db_name]

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # ---- collections ----------------------------------------------------
    async def save_report(self, report: dict[str, Any]) -> str:
        """
        Upsert one report per (js_id, contest_id): a re-interview UPDATES the
        existing document instead of creating a new one. created_at is kept from
        the first run; updated_at is refreshed each time. If js_id/contest_id are
        missing (e.g. a playground run), fall back to a plain insert.

        Safety guard: a FAILED report (report is None / has an error) will NOT
        overwrite an existing SUCCESSFUL report — a broken re-run can't erase a
        good one. A successful report always replaces the previous.
        """
        now = datetime.now(timezone.utc)
        coll = self.db[REPORTS_COLLECTION]
        js_id = report.get("js_id")
        contest_id = report.get("contest_id")

        if js_id and contest_id:
            key = {"js_id": js_id, "contest_id": contest_id}
            is_failure = report.get("report") is None or bool(report.get("error"))

            if is_failure:
                existing = await coll.find_one(key)
                # If a GOOD report already exists, keep it — don't clobber it.
                if existing and existing.get("report") is not None and not existing.get("error"):
                    logger.warning(
                        "Skipping failed report save; keeping existing good report (js_id=%s).",
                        js_id,
                    )
                    return str(existing["_id"])

            report.pop("created_at", None)  # don't overwrite original created_at
            report["updated_at"] = now
            res = await coll.update_one(
                key,
                {"$set": report, "$setOnInsert": {"created_at": now}},
                upsert=True,
            )
            if res.upserted_id:
                return str(res.upserted_id)
            existing = await coll.find_one(key, {"_id": 1})
            return str(existing["_id"]) if existing else ""

        # No stable key -> keep old behavior (new doc each time).
        report.setdefault("created_at", now)
        res = await coll.insert_one(report)
        return str(res.inserted_id)

    async def get_candidate_profile(self, candidate_id: str) -> Optional[dict[str, Any]]:
        return await self.db.candidates.find_one({"candidate_id": candidate_id})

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
                sk = s.get("Skill") or s.get("FormattedName")
                if sk:
                    skills.append(sk.strip())

        # ---- work experience (top-level work_experience[]) ----
        work: list[dict[str, Any]] = []
        for w in doc.get("work_experience", []) or []:
            work.append({
                "role": w.get("currentRole", "") or w.get("designation", ""),
                "company": w.get("companyName", ""),
                "start": w.get("startDate", ""),
                "end": "Present" if w.get("isCurrentlyWorking") else (w.get("endDate") or ""),
            })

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
