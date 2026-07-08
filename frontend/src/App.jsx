import { useCallback, useEffect, useRef, useState } from "react";
import { Room, RoomEvent, Track, createLocalAudioTrack } from "livekit-client";

// TaraAgent candidate client.
//  - Mic capture (OPUS/WebRTC) -> LiveKit room.
//  - Plays Tara's audio.
//  - HYBRID transcript:
//      * finalized lines  -> from the agent's data messages (topic "transcript")
//      * live interim text -> from LiveKit TranscriptionReceived (streams as
//        the speaker talks, then clears when the final line lands).

const TOKEN_ENDPOINT = "/api/join"; // proxied to token_server in dev

export default function App() {
  const [status, setStatus] = useState("idle"); // idle | connecting | live | ended | error
  const [error, setError] = useState("");
  const [contestId, setContestId] = useState("");
  const [jsId, setJsId] = useState("");
  const [recruiterId, setRecruiterId] = useState("");
  const [transcript, setTranscript] = useState([]); // finalized: [{role, text}]
  const [interim, setInterim] = useState(null); // {role, text} | null
  const [muted, setMuted] = useState(false);
  const roomRef = useRef(null);
  const micTrackRef = useRef(null);
  const audioElRef = useRef(null);
  const transcriptEndRef = useRef(null);

  // Auto-scroll on any update (final or interim).
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript, interim]);

  const cleanup = useCallback(async () => {
    micTrackRef.current = null;
    if (roomRef.current) {
      await roomRef.current.disconnect();
      roomRef.current = null;
    }
  }, []);

  const start = useCallback(async () => {
    setError("");
    setTranscript([]);
    setInterim(null);
    setMuted(false);
    setStatus("connecting");
    try {
      const resp = await fetch(TOKEN_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contestId: contestId.trim(),
          jsId: jsId.trim(),
          recruiterId: recruiterId.trim(),
        }),
      });
      if (!resp.ok) throw new Error(`token server: ${resp.status}`);
      const { url, token } = await resp.json();

      const room = new Room({
        adaptiveStream: true,
        dynacast: true,
        audioCaptureDefaults: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      roomRef.current = room;

      // Play Tara's audio.
      room.on(RoomEvent.TrackSubscribed, (track) => {
        if (track.kind === Track.Kind.Audio) {
          const el = track.attach();
          el.autoplay = true;
          audioElRef.current?.appendChild(el);
        }
      });

      // FINALIZED lines (stable history) — pushed by the agent.
      room.on(RoomEvent.DataReceived, (payload) => {
        try {
          const msg = JSON.parse(new TextDecoder().decode(payload));
          if (msg.type === "transcript" && msg.text) {
            setTranscript((prev) => [...prev, { role: msg.role, text: msg.text }]);
            // A finalized line landed → clear matching interim.
            setInterim((cur) => (cur && cur.role === msg.role ? null : cur));
          }
        } catch {
          /* ignore non-JSON */
        }
      });

      // INTERIM streaming captions (word-by-word) via LiveKit transcription.
      room.on(RoomEvent.TranscriptionReceived, (segments, participant) => {
        try {
          const isCandidate =
            participant &&
            room.localParticipant &&
            participant.identity === room.localParticipant.identity;
          const role = isCandidate ? "candidate" : "tara";
          const text = segments.map((s) => s.text).join(" ").trim();
          const allFinal = segments.length > 0 && segments.every((s) => s.final);
          if (!text) return;
          if (allFinal) {
            // Final arrives here too; the stable line comes via DataReceived.
            setInterim((cur) => (cur && cur.role === role ? null : cur));
          } else {
            setInterim({ role, text });
          }
        } catch {
          /* ignore */
        }
      });

      room.on(RoomEvent.Disconnected, () => setStatus("ended"));
      room.on(RoomEvent.ParticipantDisconnected, async () => {
        setStatus("ended");
        try {
          await room.disconnect();
        } catch {
          /* already gone */
        }
      });

      await room.connect(url, token);
      try {
        await room.startAudio();
      } catch {
        /* some browsers don't need it */
      }

      const mic = await createLocalAudioTrack({
        echoCancellation: true,
        noiseSuppression: true,
      });
      await room.localParticipant.publishTrack(mic);
      micTrackRef.current = mic;

      setStatus("live");
    } catch (e) {
      console.error(e);
      setError(String(e?.message || e));
      setStatus("error");
      await cleanup();
    }
  }, [contestId, jsId, recruiterId, cleanup]);

  const stop = useCallback(async () => {
    await cleanup();
    setStatus("ended");
  }, [cleanup]);

  const toggleMute = useCallback(async () => {
    const track = micTrackRef.current;
    if (!track) return;
    if (track.isMuted) {
      await track.unmute();
      setMuted(false);
    } else {
      await track.mute();
      setMuted(true);
    }
  }, []);

  const canStart = contestId.trim() && jsId.trim() && recruiterId.trim();

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.header}>
          <h1 style={styles.h1}>TaraAgent</h1>
          <span style={styles.sub}>AI Voice Interview</span>
        </div>

        {(status === "idle" || status === "error") && (
          <div style={styles.form}>
            <label style={styles.label}>Contest ID</label>
            <input style={styles.input} value={contestId}
              onChange={(e) => setContestId(e.target.value)} placeholder="6a3cfb75..." />
            <label style={styles.label}>Job Seeker ID (jsId)</label>
            <input style={styles.input} value={jsId}
              onChange={(e) => setJsId(e.target.value)} placeholder="6a32ff0b..." />
            <label style={styles.label}>Recruiter ID</label>
            <input style={styles.input} value={recruiterId}
              onChange={(e) => setRecruiterId(e.target.value)} placeholder="68932033..." />
            <button style={{ ...styles.btn, opacity: canStart ? 1 : 0.5 }}
              onClick={start} disabled={!canStart}>
              Start interview
            </button>
            {error && <p style={styles.err}>⚠ {error}</p>}
          </div>
        )}

        {status === "connecting" && <p style={styles.hint}>Connecting…</p>}

        {status === "live" && (
          <>
            <div style={styles.liveBar}>
              <span style={styles.liveDot} /> Live — speak naturally
            </div>
            <Conversation transcript={transcript} interim={interim} endRef={transcriptEndRef} />
            <div style={styles.btnRow}>
              <button
                style={{ ...styles.btn, marginTop: 0, background: muted ? "#b45309" : "#374151" }}
                onClick={toggleMute}
              >
                {muted ? "🔇 Unmute" : "🎙 Mute"}
              </button>
              <button style={{ ...styles.btn, marginTop: 0, background: "#b00020" }} onClick={stop}>
                End interview
              </button>
            </div>
          </>
        )}

        {status === "ended" && (
          <>
            <div style={styles.thanks}>
              <div style={styles.thanksMark}>✓</div>
              <h2 style={styles.thanksTitle}>Thank you!</h2>
              <p style={styles.hint}>
                Your interview is complete. Our team will review your responses
                and get back to you soon.
              </p>
            </div>
            {transcript.length > 0 && (
              <Conversation transcript={transcript} interim={null} endRef={transcriptEndRef} />
            )}
          </>
        )}

        <div ref={audioElRef} />
      </div>
    </div>
  );
}

// ---- Chat-style conversation view (bubbles, clear speakers) ----
function Conversation({ transcript, interim, endRef }) {
  const rows = [...transcript];
  if (interim && interim.text) rows.push({ ...interim, interim: true });

  return (
    <div style={styles.transcript}>
      {rows.length === 0 && (
        <p style={styles.hint}>Tara is connecting… she'll greet you shortly.</p>
      )}
      {rows.map((t, i) => {
        const isTara = t.role === "tara";
        return (
          <div key={i} style={{ ...styles.row, justifyContent: isTara ? "flex-start" : "flex-end" }}>
            <div style={{ ...styles.bubbleWrap, alignItems: isTara ? "flex-start" : "flex-end" }}>
              <div style={styles.speakerTag}>
                <span style={styles.avatar}>{isTara ? "🤖" : "🧑"}</span>
                <span style={{ color: isTara ? "#60a5fa" : "#4ade80", fontWeight: 700 }}>
                  {isTara ? "Tara" : "You"}
                </span>
              </div>
              <div
                style={{
                  ...styles.bubble,
                  background: isTara ? "#1e2a3a" : "#1e3a2a",
                  borderColor: isTara ? "#2f4a5a" : "#2f4a32",
                  opacity: t.interim ? 0.6 : 1,
                  fontStyle: t.interim ? "italic" : "normal",
                }}
              >
                {t.text}
                {t.interim && <span style={styles.cursor}>▍</span>}
              </div>
            </div>
          </div>
        );
      })}
      <div ref={endRef} />
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    display: "grid",
    placeItems: "center",
    background: "#0e1116",
    fontFamily: "system-ui, sans-serif",
    color: "#e6e6e6",
    padding: 16,
    boxSizing: "border-box",
  },
  card: {
    width: 760,
    maxWidth: "96vw",
    padding: 28,
    background: "#171b22",
    borderRadius: 16,
    boxShadow: "0 10px 40px rgba(0,0,0,.4)",
    boxSizing: "border-box",
  },
  header: { display: "flex", alignItems: "baseline", gap: 12 },
  h1: { margin: 0, fontSize: 28 },
  sub: { color: "#8aa", fontSize: 14 },
  form: { display: "flex", flexDirection: "column" },
  label: { display: "block", marginTop: 16, fontSize: 13, color: "#9aa" },
  input: {
    width: "100%", padding: "10px 12px", marginTop: 6, borderRadius: 8,
    border: "1px solid #2a2f3a", background: "#0e1116", color: "#fff", boxSizing: "border-box",
  },
  btn: {
    width: "100%", marginTop: 22, padding: "12px 16px", borderRadius: 10, border: "none",
    background: "#3b82f6", color: "#fff", fontSize: 16, cursor: "pointer",
  },
  btnRow: { display: "flex", gap: 12, marginTop: 16 },
  liveBar: {
    marginTop: 12, display: "flex", alignItems: "center", gap: 8,
    color: "#4ade80", fontWeight: 600, fontSize: 15,
  },
  liveDot: {
    width: 10, height: 10, borderRadius: "50%", background: "#4ade80",
    boxShadow: "0 0 0 4px rgba(74,222,128,.2)", display: "inline-block",
  },
  hint: { color: "#9aa", fontSize: 14 },
  err: { color: "#f87171", fontSize: 13 },
  transcript: {
    marginTop: 14,
    height: "58vh",
    minHeight: 360,
    overflowY: "auto",
    background: "#0e1116",
    border: "1px solid #2a2f3a",
    borderRadius: 12,
    padding: 16,
    userSelect: "text",
    display: "flex",
    flexDirection: "column",
    gap: 14,
  },
  row: { display: "flex", width: "100%" },
  bubbleWrap: { display: "flex", flexDirection: "column", maxWidth: "80%", gap: 4 },
  speakerTag: { display: "flex", alignItems: "center", gap: 6, fontSize: 13 },
  avatar: { fontSize: 16 },
  bubble: {
    padding: "10px 14px",
    borderRadius: 12,
    border: "1px solid",
    fontSize: 15,
    lineHeight: 1.55,
    color: "#f0f0f0",
    whiteSpace: "pre-wrap",
    wordBreak: "break-word",
  },
  cursor: { animation: "blink 1s steps(1) infinite", marginLeft: 2 },
  thanks: { textAlign: "center", padding: "12px 0" },
  thanksMark: {
    width: 56, height: 56, lineHeight: "56px", margin: "0 auto 12px",
    borderRadius: "50%", background: "#16a34a", color: "#fff", fontSize: 30, fontWeight: 700,
  },
  thanksTitle: { margin: "0 0 8px", fontSize: 22 },
};
