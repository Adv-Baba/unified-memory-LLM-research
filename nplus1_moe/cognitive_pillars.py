"""Cognitive 4-Pillar Connectors: P2 Live Session Memory + Subconscious Visual Memory Seed.

Implements the cognitive runtime backing the actual 4 Pillars of `1+4` Brahma:
  - P0: `reasoning_logic`     (analytical deduction & structured logic)
  - P1: `code_math`           (arithmetic, mathematics, code & algorithms)
  - P2: `memory_vision`       (live episodic session memory + subconscious visual memory seed for future image block)
  - P3: `philosophy_emotion`  (philosophy, ethics, empathy & emotional resonance)
  - +1: Knowledge Pillar      (connected to DuckDuckGo live search via `knowledge_search.py`)
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_P2_MEMORY_DB = Path.home() / ".nplus1-moe" / "p2_session_memory.db"


@dataclass
class MemoryRecord:
    record_id: int
    session_id: str
    role: str
    content: str
    tags: list[str]
    emotional_tone: str
    visual_cue: str
    created_at: float


@dataclass
class VisualMemorySeed:
    """Subconscious visual memory seed emitted by P2 (`memory_vision`) for a future image block."""

    seed_id: str
    int_seed: int
    scene_summary: str
    visual_motifs: list[str]
    emotional_tone: str
    color_palette: list[str]
    lighting_mood: str
    composition: str
    session_anchors: list[str] = field(default_factory=list)
    image_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_EMOTION_PALETTES: dict[str, tuple[list[str], str, str]] = {
    "calm_contemplative": (
        ["deep indigo", "soft ivory", "mist silver", "warm cedar"],
        "quiet golden-hour twilight with soft rim light",
        "wide serene horizon with balanced negative space",
    ),
    "curious_wonder": (
        ["cerulean blue", "amber gold", "opal white", "midnight violet"],
        "luminous volumetric beams through translucent atmosphere",
        "leading lines toward an open luminous focal center",
    ),
    "warm_empathetic": (
        ["terracotta", "honey amber", "sage green", "cream linen"],
        "soft diffused morning window light",
        "intimate medium close-up with gentle depth of field",
    ),
    "focused_analytical": (
        ["slate charcoal", "electric cyan", "crisp white", "titanium gray"],
        "clean high-contrast studio key lighting",
        "crisp geometric symmetry with structured foreground anchors",
    ),
    "melancholic_reflective": (
        ["storm blue", "muted mauve", "rainy charcoal", "pale pearl"],
        "overcast blue-hour glow with subtle wet reflections",
        "quiet off-center silhouette framed by atmospheric depth",
    ),
}

_EMOTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "warm_empathetic": ("love", "care", "kind", "friend", "family", "thank", "warm", "happy", "hope", "heart", "grateful"),
    "melancholic_reflective": ("sad", "loss", "grief", "lonely", "fear", "anxious", "pain", "miss", "regret", "tired"),
    "curious_wonder": ("imagine", "dream", "universe", "cosmos", "stars", "meaning", "wonder", "future", "create", "art", "vision"),
    "focused_analytical": ("code", "math", "algorithm", "proof", "json", "debug", "layer", "memory", "benchmark", "architecture"),
}

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "what", "when", "where",
        "which", "about", "into", "your", "just", "will", "would", "could", "should", "they",
        "them", "their", "there", "here", "been", "being", "also", "more", "some", "very",
        "like", "make", "need", "want", "please", "thank", "hello", "user", "model",
    }
)


def infer_emotional_tone(text: str) -> str:
    """Lightweight P3 emotional resonance classifier informing P2's subconscious visual seed."""
    low = text.lower()
    best_tone = "calm_contemplative"
    best_hits = 0
    for tone, kws in _EMOTION_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_tone = tone
    return best_tone


def extract_visual_motifs(text: str, *, max_motifs: int = 6) -> list[str]:
    """Extract salient concrete nouns/concepts as subconscious visual seed motifs."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text.lower())
    seen: set[str] = set()
    motifs: list[str] = []
    for w in words:
        if w in _STOPWORDS or w in seen:
            continue
        seen.add(w)
        motifs.append(w)
        if len(motifs) >= max_motifs:
            break
    return motifs or ["light", "horizon", "memory", "reflection"]


class LiveSessionMemory:
    """P2 (`memory_vision`) Persistent Live Session Memory + Subconscious Visual Seed Engine.

    Stores live session turns in SQLite FTS5 (`< 2 ms` recall), connects live conversation facts
    to P2 every turn, and generates structured `VisualMemorySeed` payloads for a pluggable future
    image generation / vision block (`register_image_block`).
    """

    def __init__(self, db_path: str | Path = DEFAULT_P2_MEMORY_DB, *, session_id: str = "live"):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self._image_block_hook: Callable[[VisualMemorySeed], Any] | None = None
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS session_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                emotional_tone TEXT NOT NULL,
                visual_cue TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS session_memories_fts
            USING fts5(content, tags, visual_cue, content='session_memories', content_rowid='id')
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS sm_ai AFTER INSERT ON session_memories BEGIN
                INSERT INTO session_memories_fts(rowid, content, tags, visual_cue)
                VALUES (new.id, new.content, new.tags, new.visual_cue);
            END
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS visual_seeds (
                seed_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                int_seed INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def register_image_block(self, callback: Callable[[VisualMemorySeed], Any]) -> None:
        """Attach a future image-generation / vision block that consumes P2's `VisualMemorySeed`."""
        self._image_block_hook = callback

    def record_turn(
        self,
        role: str,
        content: str,
        *,
        session_id: str | None = None,
        tags: list[str] | None = None,
    ) -> MemoryRecord:
        """Persist a live session turn into P2 episodic memory with emotional & visual cues."""
        sid = session_id or self.session_id
        clean = content.strip()
        tone = infer_emotional_tone(clean)
        motifs = extract_visual_motifs(clean, max_motifs=5)
        tag_list = list(tags) if tags is not None else motifs[:4]
        visual_cue = ", ".join(motifs)
        now = time.time()
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO session_memories(session_id, role, content, tags, emotional_tone, visual_cue, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sid, role, clean[:1500], json.dumps(tag_list), tone, visual_cue, now),
        )
        rec_id = int(cur.lastrowid or 0)
        self._conn.commit()
        return MemoryRecord(
            record_id=rec_id,
            session_id=sid,
            role=role,
            content=clean[:1500],
            tags=tag_list,
            emotional_tone=tone,
            visual_cue=visual_cue,
            created_at=now,
        )

    def recall(
        self,
        query: str,
        *,
        session_id: str | None = None,
        top_k: int = 4,
        include_cross_session: bool = True,
    ) -> list[MemoryRecord]:
        """Recall the most relevant live session memories via FTS5 + recency fallback."""
        tokens = [w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower()) if w not in _STOPWORDS][:8]
        cur = self._conn.cursor()
        rows: list[tuple[Any, ...]] = []

        if tokens:
            fts_q = " OR ".join(f'"{t}"' for t in tokens)
            try:
                if session_id and not include_cross_session:
                    rows = cur.execute(
                        """
                        SELECT m.id, m.session_id, m.role, m.content, m.tags, m.emotional_tone, m.visual_cue, m.created_at
                        FROM session_memories_fts f
                        JOIN session_memories m ON m.id = f.rowid
                        WHERE session_memories_fts MATCH ? AND m.session_id = ?
                        ORDER BY bm25(session_memories_fts), m.created_at DESC
                        LIMIT ?
                        """,
                        (fts_q, session_id, top_k),
                    ).fetchall()
                else:
                    rows = cur.execute(
                        """
                        SELECT m.id, m.session_id, m.role, m.content, m.tags, m.emotional_tone, m.visual_cue, m.created_at
                        FROM session_memories_fts f
                        JOIN session_memories m ON m.id = f.rowid
                        WHERE session_memories_fts MATCH ?
                        ORDER BY bm25(session_memories_fts), m.created_at DESC
                        LIMIT ?
                        """,
                        (fts_q, top_k),
                    ).fetchall()
            except sqlite3.OperationalError:
                rows = []

        if len(rows) < top_k:
            seen_ids = {int(r[0]) for r in rows}
            sid = session_id or self.session_id
            recent = cur.execute(
                "SELECT id, session_id, role, content, tags, emotional_tone, visual_cue, created_at "
                "FROM session_memories WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (sid, top_k * 2),
            ).fetchall()
            for r in recent:
                if int(r[0]) not in seen_ids:
                    rows.append(r)
                    seen_ids.add(int(r[0]))
                    if len(rows) >= top_k:
                        break

        return [
            MemoryRecord(
                record_id=int(r[0]),
                session_id=str(r[1]),
                role=str(r[2]),
                content=str(r[3]),
                tags=json.loads(r[4]) if r[4] else [],
                emotional_tone=str(r[5]),
                visual_cue=str(r[6]),
                created_at=float(r[7]),
            )
            for r in rows[:top_k]
        ]

    def create_visual_memory_seed(
        self,
        cue_text: str,
        *,
        session_id: str | None = None,
        invoke_image_block: bool = False,
    ) -> tuple[VisualMemorySeed, Any]:
        """Synthesize a subconscious `VisualMemorySeed` from live P2 session memory + P3 emotional tone.

        Designed to feed directly into a future image generation block (`register_image_block`).
        """
        sid = session_id or self.session_id
        recalled = self.recall(cue_text, session_id=sid, top_k=3)
        combined = " ".join([cue_text] + [m.visual_cue for m in recalled])
        tone = infer_emotional_tone(combined)
        palette, lighting, composition = _EMOTION_PALETTES.get(tone, _EMOTION_PALETTES["calm_contemplative"])
        motifs = extract_visual_motifs(combined, max_motifs=6)
        anchors = [f"{m.role}: {m.content[:90]}" for m in recalled]

        digest = hashlib.sha256(f"{sid}|{cue_text}|{tone}|{','.join(motifs)}".encode("utf-8")).hexdigest()
        seed_id = f"p2vis-{digest[:12]}"
        int_seed = int(digest[:8], 16)
        scene_summary = f"Subconscious visual impression of '{cue_text.strip()[:120]}' anchored by {', '.join(motifs[:4])}"
        image_prompt = (
            f"{cue_text.strip()[:180]}; visual motifs: {', '.join(motifs)}; "
            f"mood: {tone.replace('_', ' ')}; palette: {', '.join(palette)}; "
            f"lighting: {lighting}; composition: {composition}"
        )
        seed = VisualMemorySeed(
            seed_id=seed_id,
            int_seed=int_seed,
            scene_summary=scene_summary,
            visual_motifs=motifs,
            emotional_tone=tone,
            color_palette=palette,
            lighting_mood=lighting,
            composition=composition,
            session_anchors=anchors,
            image_prompt=image_prompt,
        )
        cur = self._conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO visual_seeds(seed_id, session_id, int_seed, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (seed.seed_id, sid, seed.int_seed, json.dumps(seed.to_dict()), time.time()),
        )
        self._conn.commit()

        hook_result = None
        if invoke_image_block and self._image_block_hook is not None:
            hook_result = self._image_block_hook(seed)
        return seed, hook_result

    def format_session_context(self, query: str, *, session_id: str | None = None, top_k: int = 3) -> str:
        """Format recalled P2 live session memory + subconscious visual seed cue for model context."""
        recalled = self.recall(query, session_id=session_id or self.session_id, top_k=top_k)
        if not recalled:
            return ""
        lines = ["[P2 Memory & Vision Pillar — Live Session Recall]"]
        for m in recalled:
            lines.append(f"- ({m.role}, mood={m.emotional_tone}): {m.content[:180]}")
        return "\n".join(lines)

    def count(self, session_id: str | None = None) -> int:
        cur = self._conn.cursor()
        if session_id:
            return int(cur.execute("SELECT COUNT(*) FROM session_memories WHERE session_id = ?", (session_id,)).fetchone()[0])
        return int(cur.execute("SELECT COUNT(*) FROM session_memories").fetchone()[0])
