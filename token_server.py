"""
token_server.py — Minimal FastAPI server that mints LiveKit access tokens
for the candidate browser and creates the interview room with metadata.

The browser cannot join LiveKit directly: tokens MUST be signed server-side
with LIVEKIT_API_SECRET. This endpoint also stamps the room with the interview
metadata (candidate, role) that worker.py reads on_enter.

Run:  uvicorn token_server:app --reload --port 8080
"""

from __future__ import annotations

import json
import os
import uuid

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from livekit import api
from pydantic import BaseModel

LIVEKIT_URL = os.environ["LIVEKIT_URL"]
LIVEKIT_API_KEY = os.environ["LIVEKIT_API_KEY"]
LIVEKIT_API_SECRET = os.environ["LIVEKIT_API_SECRET"]

app = FastAPI(title="TaraAgent Token Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class JoinRequest(BaseModel):
    # The three IDs drive all server-side context lookups (JD + resume).
    contestId: str
    jsId: str
    recruiterId: str


class JoinResponse(BaseModel):
    url: str
    token: str
    room: str


@app.post("/join", response_model=JoinResponse)
async def join(req: JoinRequest) -> JoinResponse:
    room_name = f"interview-{req.jsId}-{uuid.uuid4().hex[:8]}"
    metadata = json.dumps(
        {
            "contestId": req.contestId,
            "jsId": req.jsId,
            "recruiterId": req.recruiterId,
        }
    )

    # Create the room with metadata AND an explicit agent dispatch so the
    # TaraAgent worker (registered as "tara-interviewer") is guaranteed to join.
    lkapi = api.LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
    try:
        await lkapi.room.create_room(
            api.CreateRoomRequest(
                name=room_name,
                metadata=metadata,
                agents=[api.RoomAgentDispatch(agent_name="tara-interviewer", metadata=metadata)],
            )
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"room create failed: {exc}")
    finally:
        await lkapi.aclose()

    # Mint a join token for this candidate.
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(req.jsId)
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    return JoinResponse(url=LIVEKIT_URL, token=token, room=room_name)


@app.get("/health")
async def health() -> dict:
    return {"ok": True}
