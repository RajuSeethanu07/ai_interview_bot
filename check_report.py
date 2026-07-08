r"""
check_report.py — verify the interview report was written into the candidate's
entry in Marketplace.recruiterAddProfiles.

Usage:
    .\venv\Scripts\Activate.ps1
    python check_report.py <contestId> <recruiterId> <jsId>
"""

from __future__ import annotations

import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from dotenv import load_dotenv

load_dotenv(dotenv_path="D:/ai_interview/.env")

import os
from bson import ObjectId
from pymongo import MongoClient

URI = os.environ["MONGODB_URI"]
DB = os.environ.get("MONGODB_DB", "Marketplace")
COLL = os.environ.get("PROFILES_COLLECTION", "recruiterAddProfiles")


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python check_report.py <contestId> <recruiterId> <jsId>")
        return
    contest_id, recruiter_id, js_id = sys.argv[1], sys.argv[2], sys.argv[3]

    client = MongoClient(URI, serverSelectionTimeoutMS=8000)
    doc = client[DB][COLL].find_one({
        "contestId": ObjectId(contest_id),
        "recruiterId": ObjectId(recruiter_id),
        "jobseekerDetails.jsId": ObjectId(js_id),
    })
    if not doc:
        print("No recruiterAddProfiles doc matched those IDs.")
        return

    js = next(
        (j for j in doc.get("jobseekerDetails", []) if str(j.get("jsId")) == js_id),
        None,
    )
    if not js:
        print("Matched doc, but jsId not found in jobseekerDetails.")
        return

    print("=== CANDIDATE ENTRY ===")
    print("name          :", js.get("firstName"), js.get("lastName"))
    print("copilotScore  :", js.get("copilotScore"))
    print("prescreeningStatus:", js.get("prescreeningStatus"))
    print("empStatus     :", js.get("empStatus"))
    rep = js.get("prescreeningreport")
    if not rep:
        print("(no prescreeningreport yet)")
        return
    stats = rep.get("interview_statistics", {})
    print("overall_score :", stats.get("overall_score"))
    print("questions     :", stats.get("total_questions"))
    print("recommendation:", rep.get("ai_analysis", {}).get("recommendation"))
    print("detailed_qa items:", len(rep.get("detailed_qa", [])))
    print("\n=== FULL prescreeningreport ===")
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
