r"""
show_context.py — preview the JD + resume context TaraAgent builds for an
interview, straight from the DB (no S3 / PDF). Useful to verify what Tara will
see before running a live interview.

Usage:
    .\venv\Scripts\Activate.ps1
    python show_context.py <contestId> <jsId>
"""

from __future__ import annotations

import asyncio
import sys

# Force UTF-8 so non-ASCII text prints on the Windows console.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from dotenv import load_dotenv

load_dotenv(dotenv_path="D:/ai_interview/.env")

import storage
import worker  # for _structured_jd_text / _structured_resume_text


async def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python show_context.py <contestId> <jsId>")
        return
    contest_id, js_id = sys.argv[1], sys.argv[2]

    await storage.init_stores()

    # ---- JD (contests collection) ----
    print("=" * 70)
    print("JD CONTEXT  (contests collection)")
    print("=" * 70)
    contest = await storage.mongo_store.get_contest_jd(contest_id)
    if not contest:
        print("  contest NOT FOUND for contestId=", contest_id)
    else:
        jd = contest.get("job_details", {}) or {}
        print("job_title      :", contest.get("job_title"))
        print("experience     :", jd.get("experience"))
        print("mustHaveSkills :", jd.get("mustHaveSkills"))
        print("goodToHave     :", jd.get("goodToHave"))
        print("\n--- JD TEXT sent to Tara ---")
        print(worker._structured_jd_text(jd))

    # ---- Resume (jobSeekerProfile collection) ----
    print("\n" + "=" * 70)
    print("RESUME CONTEXT  (jobSeekerProfile collection)")
    print("=" * 70)
    prof = await storage.mongo_store.get_jobseeker_profile(js_id)
    if not prof:
        print("  profile NOT FOUND for jsId=", js_id)
    else:
        print("name           :", prof.get("name"))
        print("total_exp      :", prof.get("total_experience"))
        print("skills         :", prof.get("skills"))
        print("work_experience:", prof.get("work_experience"))
        print("\n--- RESUME TEXT sent to Tara ---")
        print(worker._structured_resume_text(prof))

    await storage.close_stores()


if __name__ == "__main__":
    asyncio.run(main())
