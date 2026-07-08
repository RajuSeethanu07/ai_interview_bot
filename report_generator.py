"""
report_generator.py — Post-interview report generation.

Runs AFTER the interview ends. Reads the stored transcript (text only — the
audio is never re-sent) from Redis and asks Gemini 2.5 Pro to evaluate the
candidate. Python then assembles the `prescreeningreport` and writes it into the
candidate's entry in Marketplace.recruiterAddProfiles (jobseekerDetails[].
prescreeningreport + copilotScore = overall_score*10). detailed_qa is stored
without the per-answer score/keywords.

Auth: Google AI Studio API key only (google-genai SDK). NOT Vertex AI.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from google import genai
from google.genai import types

from storage import mongo_store, redis_store

logger = logging.getLogger("taraagent.report")

REPORT_MODEL = os.environ.get("GEMINI_REPORT_MODEL", "gemini-2.5-pro")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
INTERVIEWER_NAME = os.environ.get("INTERVIEWER_NAME", "Tara (Senior Technical Interviewer)")


# --------------------------------------------------------------------------- #
# Gemini output schema — the JUDGMENT parts only.
# Python computes statistics and assembles the final doc.
# --------------------------------------------------------------------------- #
_SKILL_RATING = {
    "type": "object",
    "properties": {
        "skill": {"type": "string"},
        "rating": {"type": "integer", "description": "0-10 (0 = no evidence / not discussed)."},
    },
    "required": ["skill", "rating"],
}

EVAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overall_evaluation": {"type": "string", "description": "Paragraph summarizing performance."},
        "recommendation": {
            "type": "string",
            "enum": ["Strong Hire", "Hire", "Lean Hire", "No Hire", "Strong No Hire"],
        },
        "key_strengths": {"type": "array", "items": {"type": "string"}},
        "areas_for_improvement": {"type": "array", "items": {"type": "string"}},
        "communication": {
            "type": "string",
            "description": "Communication rating 0-10 as a string, e.g. '1.5'.",
        },
        "comment": {"type": "string", "description": "Final hiring recommendation comment."},
        "primarySkillsRatings": {"type": "array", "items": _SKILL_RATING},
        "secondarySkillsRatings": {"type": "array", "items": _SKILL_RATING},
        "detailed_qa": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Tara's question, verbatim."},
                    "answer": {"type": "string", "description": "Candidate's answer, verbatim."},
                    "score": {"type": "integer", "description": "0-10 rating of the answer."},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question", "answer", "score", "keywords"],
            },
        },
    },
    "required": [
        "overall_evaluation",
        "recommendation",
        "key_strengths",
        "areas_for_improvement",
        "communication",
        "comment",
        "primarySkillsRatings",
        "secondarySkillsRatings",
        "detailed_qa",
    ],
}

EVAL_SYSTEM_PROMPT = """You are Tara, a Senior Technical Interviewer at Hiringhood,
writing a post-interview evaluation from the interview transcript.

IMPORTANT — the transcript is AUTOMATED speech-to-text of a spoken interview. It
WILL contain transcription errors, mis-heard words, missing punctuation, and
fragmented phrasing that the candidate did NOT actually make. Score based on the
candidate's evident KNOWLEDGE and INTENT, not on transcription artifacts:
- Do NOT penalize a technical answer just because the wording looks broken/garbled
  — infer what they clearly meant and judge the substance.
- Only score low when the CONTENT is genuinely weak, wrong, or absent — not when
  the text merely reads awkwardly due to speech-to-text noise.

SCORING must be accurate, calibrated, and evidence-based:
- Every per-answer score and skill rating MUST be justified by what the candidate
  actually said. Do not inflate or deflate. Be consistent across answers.
- If evidence is thin, score conservatively but fairly (not automatically 0).

COMMUNICATION rating (0-10) — judge the clarity, structure, and coherence of the
candidate's answers in terms of CONTENT and organization of ideas. Since this is
speech-to-text, DO NOT lower communication for transcription glitches, missing
punctuation, or minor disfluencies. Base it on whether their points were clear
and well-organized, not on ASR text quality.

Rules:
- Reconstruct detailed_qa by pairing each of YOUR (the interviewer's) questions
  with the candidate's actual spoken answer. Quote both verbatim from the transcript.
- The FIRST detailed_qa entry MUST be the self-introduction exchange: pair your
  opening greeting/introduction question (the one asking the candidate to
  introduce themselves — background, experience, key skills) with the candidate's
  introduction answer. Always include this as detailed_qa[0]. Score it like any
  other answer based on the relevance and substance of their self-introduction.
- If the candidate only asked you to REPEAT/clarify a question (e.g. "repeat that",
  "pardon", "say again", "I didn't catch that", "come again") that is NOT an answer:
  do not create a detailed_qa entry for it and do not score it. Pair the question
  with the candidate's actual answer once they give one.
- Score every answer 0-10 using this rubric:
    0-1  : "I don't know" or irrelevant response to the question
    1-3  : significant gaps in knowledge
    4-6  : basic understanding with notable limitations
    7-8  : strong competence with minor gaps
    9-10 : exceptional expertise and articulation
- keywords: extract 3-8 REAL technical skills / technologies / tools / concepts
  the candidate actually demonstrated in that answer. Rules:
    * Extract ONLY from the CANDIDATE'S ANSWER text — NEVER from the question.
      If a term appears only in your question and not spoken by the candidate,
      it MUST NOT be a keyword.
    * Do not infer or assume skills the candidate did not explicitly state.
    * Do NOT include filler or non-answer phrases: "don't know", "not sure",
      "can't remember", "not aware", "no idea", "sorry", etc.
    * If the answer is a non-answer / "I don't know" / irrelevant / off-topic,
      return an EMPTY keywords array: [].
- Rate EVERY skill in the provided primary and secondary skill lists 0-10. If a
  skill was never demonstrated or discussed, rate it 0.
- communication is a 0-10 rating expressed as a string.
- recommendation is one of: Strong Hire, Hire, Lean Hire, No Hire, Strong No Hire.
- Ground all judgments strictly in the transcript. Do not invent evidence.
- ALWAYS write in English. If any part of the transcript appears in another
  language or script (e.g. the speech-to-text mis-transcribed English into Hindi
  script), translate it and quote it in English in detailed_qa. The entire
  report — every field — must be in English.
- Output MUST conform exactly to the provided JSON schema.
"""


def _format_transcript(transcript: list[dict[str, Any]]) -> str:
    lines = []
    for t in transcript:
        speaker = "Tara" if t.get("role") == "tara" else "Candidate"
        lines.append(f"{speaker}: {t.get('text', '')}")
    return "\n".join(lines)


def _compute_statistics(detailed_qa: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive interview_statistics from per-question scores."""
    scores = [int(q.get("score", 0)) for q in detailed_qa]
    total = len(scores)
    overall = round(sum(scores) / total, 2) if total else 0.0
    dist = {"excellent_9_10": 0, "good_7_8": 0, "average_5_6": 0, "below_average_1_4": 0}
    for s in scores:
        if s >= 9:
            dist["excellent_9_10"] += 1
        elif s >= 7:
            dist["good_7_8"] += 1
        elif s >= 5:
            dist["average_5_6"] += 1
        else:
            dist["below_average_1_4"] += 1
    return {
        "total_questions": total,
        "overall_score": overall,
        "score_distribution": dist,
    }


async def generate_report(
    session_id: str,
    *,
    contest_id: str = "",
    js_id: str = "",
    recruiter_id: str = "",
    candidate_name: str = "",
    role_title: str = "",
    job_description: str = "",
    resume_text: str = "",
    primary_skills: list[str] | None = None,
    secondary_skills: list[str] | None = None,
    interview_type: str = "technical",
    end_reason: str = "completed",
) -> dict[str, Any]:
    """
    Build and persist the `prescreeningreport` document for `session_id`.

    Pulls the transcript from Redis. Always returns a doc; on failure it writes
    an error doc + audit log and returns it.
    """
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set (Google AI Studio key required).")

    primary_skills = primary_skills or []
    secondary_skills = secondary_skills or []
    transcript = await redis_store.get_transcript(session_id)
    transcript_text = _format_transcript(transcript)

    now = datetime.now(timezone.utc)

    if not transcript_text.strip():
        # No transcript -> nothing to score. Don't touch the candidate's profile
        # record (leave any existing report intact); just log.
        logger.warning("Empty transcript for session %s; skipping report.", session_id)
        await mongo_store.save_audit("report_empty_transcript", session_id=session_id, level="warning")
        return {"error": "empty_transcript"}

    user_prompt = (
        f"ROLE: {role_title or 'N/A'}\n\n"
        f"PRIMARY (must-have) SKILLS TO RATE: {', '.join(primary_skills) or 'N/A'}\n"
        f"SECONDARY (good-to-have) SKILLS TO RATE: {', '.join(secondary_skills) or 'N/A'}\n\n"
        f"JOB DESCRIPTION:\n{job_description or 'N/A'}\n\n"
        f"INTERVIEW TRANSCRIPT:\n{transcript_text}\n\n"
        "Produce the evaluation per the schema."
    )

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)  # AI Studio key, NOT Vertex
        response = await client.aio.models.generate_content(
            model=REPORT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=EVAL_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=EVAL_SCHEMA,
                temperature=0.3,
            ),
        )
        ev = json.loads(response.text)

        detailed_qa = ev.get("detailed_qa", [])
        stats = _compute_statistics(detailed_qa)          # uses per-answer scores
        overall_score = stats.get("overall_score", 0)
        copilot_score = round(overall_score * 10)         # 0-10 -> 0-100

        # Strip score + keywords from detailed_qa (kept only for scoring above;
        # not stored in the saved report).
        qa_clean = [
            {"question": q.get("question", ""), "answer": q.get("answer", "")}
            for q in detailed_qa
        ]

        # Communication rating scaled to out of 100 (Gemini gives 0-10).
        try:
            communication_100 = round(float(ev.get("communication", 0)) * 10)
        except (ValueError, TypeError):
            communication_100 = 0

        # Full ordered conversation, one object per turn: {speaker, text}.
        # speaker = "tara" | "user" (candidate).
        transcript_objs = [
            {
                "speaker": "tara" if t.get("role") == "tara" else "user",
                "text": t.get("text", ""),
            }
            for t in transcript
        ]

        prescreeningreport = {
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "interviewer": INTERVIEWER_NAME,
            "candidate_details": {
                "resume_summary": (resume_text or "")[:1500],
                "job_description": (job_description or "")[:1500],
                "interview_type": interview_type,
            },
            "interview_statistics": stats,
            "ai_analysis": {
                "overall_evaluation": ev.get("overall_evaluation", ""),
                "key_strengths": ev.get("key_strengths", []),
                "areas_for_improvement": ev.get("areas_for_improvement", []),
            },
            "remarks": {"communication": communication_100},
            "primarySkillsRatings": ev.get("primarySkillsRatings", []),
            "secondarySkillsRatings": ev.get("secondarySkillsRatings", []),
            "transcript": transcript_objs,
            "detailed_qa": qa_clean,
        }

        matched = await mongo_store.save_report_to_profile(
            contest_id, recruiter_id, js_id, prescreeningreport, copilot_score
        )
        logger.info(
            "Report saved to recruiterAddProfiles (matched=%s) session=%s copilotScore=%s",
            matched, session_id, copilot_score,
        )
        await mongo_store.save_audit(
            "report_generated", session_id=session_id, matched=matched, copilot_score=copilot_score
        )
        return {"prescreeningreport": prescreeningreport, "copilotScore": copilot_score, "matched": matched}

    except Exception as exc:  # noqa: BLE001
        logger.exception("Report generation failed for session %s", session_id)
        await mongo_store.save_audit("report_failed", session_id=session_id, level="error", error=str(exc))
        return {"error": str(exc)}
