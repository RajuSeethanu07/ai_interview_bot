r"""
check_report.py — quick verification that interview reports are landing in
Marketplace.aiInterview. Run after an interview:

    .\venv\Scripts\Activate.ps1
    python check_report.py            # show the latest report
    python check_report.py --count    # just show how many reports exist
"""

from __future__ import annotations

import os
import sys
import json
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from pymongo import MongoClient

URI = os.environ["MONGODB_URI"]
DB = os.environ.get("MONGODB_DB", "Marketplace")
COLL = os.environ.get("REPORTS_COLLECTION", "aiInterview")


def _default(o):
    if isinstance(o, datetime):
        return o.isoformat()
    return str(o)


def main() -> None:
    client = MongoClient(URI, serverSelectionTimeoutMS=8000)
    coll = client[DB][COLL]
    total = coll.count_documents({})
    print(f"DB={DB}  collection={COLL}  total_reports={total}")

    if "--count" in sys.argv:
        return
    if total == 0:
        print("No reports yet. Run an interview first.")
        return

    doc = coll.find_one(sort=[("created_at", -1)])
    print("\n=== LATEST REPORT ===")
    print(f"session_id : {doc.get('session_id')}")
    print(f"contest_id : {doc.get('contest_id')}")
    print(f"js_id      : {doc.get('js_id')}")
    print(f"created_at : {doc.get('created_at')}")
    print(f"emp_status : {doc.get('emp_status')}  prescreening_status: {doc.get('prescreening_status')}")
    if doc.get("error"):
        print(f"ERROR FIELD: {doc['error']}")
    rep = (doc.get("report") or {}).get("prescreeningreport")
    if rep:
        stats = rep.get("interview_statistics", {})
        print(f"questions  : {stats.get('total_questions')}  overall_score: {stats.get('overall_score')}")
        print(f"recommendation: {rep.get('ai_analysis', {}).get('recommendation')}")
        print(f"detailed_qa items: {len(rep.get('detailed_qa', []))}")
    else:
        print("(no prescreeningreport body — likely empty transcript)")
    print("\n=== FULL DOC ===")
    print(json.dumps(doc, indent=2, default=_default))


if __name__ == "__main__":
    main()
