#!/usr/bin/env python3
"""Interactive Terminal Chat CLI for nplus1-moe (Custom 2+1-bit & 4+1-bit Fused Metal + Required-Pattern SSD).

Prerequisites:
  Run `scripts/convert.py` ONCE for your model before launching chat.

Usage:
  python3 scripts/chat.py --model-dir ./models/qwen3-next-80b --bits 2p1 --max-um-gb 12
  python3 scripts/chat.py --model-dir ./models/qwen3-next-80b --bits 4p1 --max-um-gb 16
"""

from __future__ import annotations

import argparse
import json
import os
import re
try:
    import resource
except ImportError:  # Windows (Snapdragon X / Intel Windows)
    resource = None  # type: ignore[assignment]
import select
import sys
try:
    import termios
except ImportError:  # Windows (Snapdragon X / Intel Windows)
    termios = None  # type: ignore[assignment]
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx_lm.generate import stream_generate

from nplus1_moe.moe_runtime import DEFAULT_MAX_UM_GB, DEFAULT_PREFILL_STEP_SIZE, detect_hardware_profile
from nplus1_moe import configure_dynamic_slab, load_nplus1_model
from nplus1_moe.cognitive_pillars import DEFAULT_P2_MEMORY_DB, LiveSessionMemory
from nplus1_moe.inference_guard import make_reasoning_guard_processors
from nplus1_moe.knowledge_search import DuckDuckGoKnowledgeSearch, should_trigger_live_search
from nplus1_moe.knowledge_mcp import (
    DEFAULT_KNOWLEDGE_DB,
    KnowledgePillarMCPServer,
    LiveInferenceBridge,
    StaticKnowledgeStore,
)
from nplus1_moe.kv_session import DEFAULT_KV_CACHE_DIR, SessionKVCache, model_fingerprint, session_file
from nplus1_moe.moe_runtime import _gpu_expert_bytes


class TerminalChatInput:
    """Reliable interactive TTY prompt with multi-line/bracketed paste, history, and clean restore."""

    def __init__(self):
        self._is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        self._saved_termios = None
        self._session = None

        if self._is_tty and termios is not None:
            try:
                self._saved_termios = termios.tcgetattr(sys.stdin.fileno())
            except termios.error:
                pass
            os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")
            try:
                from prompt_toolkit import PromptSession
                from prompt_toolkit.history import InMemoryHistory
                from prompt_toolkit.key_binding import KeyBindings

                kb = KeyBindings()

                @kb.add("c-m")
                @kb.add("c-j")
                def _enter(event):
                    buf = event.current_buffer
                    # Coalesce rapid unbracketed multi-line paste
                    kp = event.app.key_processor
                    if kp.input_queue or select.select([sys.stdin], [], [], 0.015)[0]:
                        buf.insert_text("\n")
                    else:
                        buf.validate_and_handle()

                @kb.add("escape", "enter")
                def _alt_enter(event):
                    event.current_buffer.insert_text("\n")

                self._session = PromptSession(
                    history=InMemoryHistory(),
                    key_bindings=kb,
                    multiline=False,
                    enable_open_in_editor=False,
                )
            except Exception:
                self._session = None

    def read_prompt(self) -> str | None:
        if not self._is_tty:
            line = sys.stdin.readline()
            return None if line == "" else line.rstrip("\n")

        if self._session is not None:
            try:
                text = self._session.prompt("You > ")
                return text.replace("\r\n", "\n").replace("\r", "\n")
            except EOFError:
                return None

        # Stdlib fallback
        try:
            first = input("You > ")
        except EOFError:
            return None
        lines = [first]
        while select.select([sys.stdin], [], [], 0.05)[0]:
            extra = sys.stdin.readline()
            if not extra:
                break
            lines.append(extra.rstrip("\n"))
        return "\n".join(lines)

    def close(self):
        if self._is_tty:
            try:
                sys.stdout.write("\x1b[?2004l")
                sys.stdout.flush()
            except Exception:
                pass
            if self._saved_termios is not None and termios is not None:
                try:
                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved_termios)
                except termios.error:
                    pass


# Unambiguous single-word follow-up cues valid even in longer prompts
_FOLLOWUP_CUES = frozenset({
    "above", "previous", "previously", "earlier", "refactor", "continue",
    "continuing", "elaborate", "recap", "furthermore", "followup",
})
# Explicit multi-word follow-up phrases valid in any prompt length
_FOLLOWUP_PHRASES = (
    "follow up", "follow-up",
    "fix that", "fix this", "fix it",
    "update that", "update this", "update it",
    "change that", "change this", "change it", "change the",
    "modify that", "modify this", "modify the",
    "what about", "how about", "tell me more",
    "explain that", "explain this", "explain it",
    "try again", "do it again",
    "same thing", "based on", "from before",
    "your answer", "your code", "your solution", "your response",
    "the previous", "the above",
    "can you fix", "can you update", "can you change", "can you add",
)
_FOLLOWUP_PHRASE_RE = re.compile(
    r"(?:^|\b)(?:" + "|".join(re.escape(p) for p in _FOLLOWUP_PHRASES) + r")(?:\b|$)"
)
# Anaphora / imperative follow-up cues only honored on short prompts (<= 10 words)
_SHORT_FOLLOWUP_CUES = frozenset({
    "it", "its", "this", "that", "these", "those", "them", "they",
    "more", "why", "how", "also", "now", "again", "same", "else",
    "fix", "update", "modify", "change", "add", "optimize", "simplify",
    "test", "run", "explain", "example", "instead", "wait", "actually",
})
_STOPWORDS = frozenset({
    # Articles, prepositions, conjunctions, determiners
    "the", "and", "for", "with", "from", "into", "onto", "upon", "about", "above",
    "below", "under", "over", "between", "through", "during", "before", "after",
    "without", "within", "along", "across", "around", "against", "among", "toward",
    "towards", "than", "then", "that", "this", "these", "those", "there", "their",
    "theirs", "them", "they", "here", "where", "when", "while", "whereas", "whether",
    "which", "what", "who", "whom", "whose", "why", "how", "but", "not", "nor",
    "yet", "both", "either", "neither", "each", "every", "all", "any", "some",
    "many", "much", "more", "most", "other", "another", "such", "own", "same",
    "only", "just", "also", "very", "too", "quite", "rather", "still", "even",
    # Pronouns
    "you", "your", "yours", "yourself", "him", "his", "himself", "her", "hers",
    "herself", "its", "itself", "our", "ours", "ourselves", "myself", "everything",
    "anything", "nothing", "something", "everyone", "someone", "anyone", "nobody",
    # Auxiliaries & common verbs
    "are", "was", "were", "been", "being", "have", "has", "had", "having", "does",
    "did", "doing", "done", "will", "would", "shall", "should", "can", "could",
    "may", "might", "must", "need", "needs", "needed", "want", "wants", "get",
    "gets", "got", "getting", "make", "makes", "made", "take", "takes", "took",
    "give", "gives", "gave", "given", "show", "shows", "keep", "keeps", "put",
    "set", "let", "say", "says", "said", "tell", "told", "ask", "use", "uses",
    "used", "using", "find", "work", "works", "try", "come", "goes", "going",
    "look", "see", "know", "think", "help", "like", "seem", "become", "leave",
    "call", "carry", "move", "run", "start", "stop", "check", "return", "returns",
    # Common numbers & generic prompt phrasing
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "first", "second", "third", "last", "next", "new", "old", "good", "best",
    "big", "small", "long", "short", "high", "low", "few", "less", "least",
    "time", "times", "way", "ways", "day", "part", "side", "item", "items",
    "thing", "things", "number", "count", "total", "minimum", "maximum", "min", "max",
    "single", "multiple", "complete", "full", "simple", "basic", "brief",
    "write", "create", "build", "implement", "design", "explain", "explanation",
    "describe", "list", "provide", "reply", "answer", "response", "question",
    "sentence", "paragraph", "word", "words", "text", "output", "input", "result",
    "example", "examples", "please", "thanks", "thank", "sure", "okay", "required",
    "safely", "properly", "correctly", "exactly", "clearly", "concisely", "detail",
    "details", "python", "code", "script", "program", "function", "file", "data",
    # Generic benchmark / formatting / schema words that shouldn't link unrelated tasks
    "json", "raw", "extract", "schema", "field", "fields", "null", "float", "string",
    "integer", "boolean", "format", "formatted", "valid", "clean", "final", "step",
    "steps", "state", "rule", "rules", "value", "values", "array", "object", "markdown",
    "fence", "fences", "snippet", "missing", "unreadable", "matching", "below",
})


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]{3,}", text.lower()) if w not in _STOPWORDS}


def _is_followup_prompt(text: str) -> bool:
    low = " ".join(text.lower().split())
    words = re.findall(r"[a-z0-9_]+", low)
    if not words:
        return False
    word_set = set(words)
    if word_set & _FOLLOWUP_CUES:
        return True
    if _FOLLOWUP_PHRASE_RE.search(low):
        return True
    if len(words) <= 10 and (word_set & _SHORT_FOLLOWUP_CUES):
        return True
    return False


def _estimate_tokens(text: str, tokenizer) -> int:
    if not text:
        return 0
    if hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(text))
    return len(text) // 4


def _clean_assistant_for_history(reply_text: str) -> str:
    """Strip all <think>...</think> (and unclosed <think>...) blocks from stored history."""
    cleaned = re.sub(r"<think>.*?</think>", "", reply_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    return cleaned


def _manage_history(
    history: list[dict[str, str]],
    new_prompt: str,
    tokenizer,
    max_history_tokens: int,
    auto_clear: bool = True,
) -> tuple[list[dict[str, str]], str | None, str]:
    """Universally manage multi-turn context: preserve real follow-ups, auto-clear unrelated tasks.

    Returns:
        (updated_history, optional_user_notice, action) where action is "none" | "cleared" | "trimmed".
    """
    has_sys = bool(history and history[0]["role"] == "system")
    sys_prefix = history[:1] if has_sys else []
    turns = history[1:] if has_sys else list(history)
    if not turns:
        return history, None, "none"

    turns_text = "\n".join(m["content"] for m in turns)
    turns_tokens = _estimate_tokens(turns_text, tokenizer)

    # 1. Detect clear switch to an unrelated standalone task after any completed prior turn
    if auto_clear and turns_tokens > 32:
        has_followup = _is_followup_prompt(new_prompt)
        new_content = _content_words(new_prompt)
        prev_user = next((m["content"] for m in reversed(turns) if m["role"] == "user"), "")
        prev_asst = next((m["content"] for m in reversed(turns) if m["role"] == "assistant"), "")
        prev_content = _content_words(prev_user) | _content_words(prev_asst)
        overlap = len(new_content & prev_content)
        min_shared = 2 if len(new_content) >= 8 and len(prev_content) >= 8 else 1
        if not has_followup and len(new_content) >= 4 and overlap < min_shared:
            return (
                sys_prefix,
                "Auto-context: detected new unrelated task — cleared old history (GPU slab stays warm)",
                "cleared",
            )

    # 2. Enforce sliding max_history_tokens budget accounting for system + turns + new_prompt
    sys_tokens = _estimate_tokens("\n".join(m["content"] for m in sys_prefix), tokenizer) if sys_prefix else 0
    new_tokens = _estimate_tokens(new_prompt, tokenizer)
    total_tokens = sys_tokens + turns_tokens + new_tokens

    dropped = 0
    # Drop oldest turn pairs first while keeping at least the most recent turn pair
    while len(turns) > 2 and total_tokens > max_history_tokens:
        turns = turns[2:]
        dropped += 1
        turns_text = "\n".join(m["content"] for m in turns)
        turns_tokens = _estimate_tokens(turns_text, tokenizer)
        total_tokens = sys_tokens + turns_tokens + new_tokens

    # Only drop the final remaining turn pair if truly necessary to stay within budget
    if len(turns) >= 2 and total_tokens > max_history_tokens and (
        turns_tokens > max_history_tokens or total_tokens > int(max_history_tokens * 1.25)
    ):
        turns = turns[2:]
        dropped += 1

    if dropped:
        return (
            sys_prefix + turns,
            f"Auto-context: trimmed {dropped} oldest turn(s) to stay within {max_history_tokens}-token budget",
            "trimmed",
        )
    return sys_prefix + turns, None, "none"


def main():
    parser = argparse.ArgumentParser(description="Interactive Chat for nplus1-moe (2+1-bit & 4+1-bit)")
    parser.add_argument("--model-dir", required=True, help="Directory created by one-time scripts/convert.py")
    parser.add_argument("--bits", default="2p1", choices=["2p1", "4p1", "16p1"], help="2p1 (2.0 bpw), 4p1 (3.0 bpw), or 16p1 (9.0 bpw FP16)")
    parser.add_argument("--context-length", "--ctx", type=int, default=32768, dest="context_length", help="Total context window in tokens (default: 32768 / 32K)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max generated tokens per turn (default: 2048)")
    parser.add_argument("--prefill-step-size", type=int, default=DEFAULT_PREFILL_STEP_SIZE, help="Tokens per chunked prefill step")
    parser.add_argument("--kv-bits", type=int, default=None, choices=[4, 8], help="Optional KV cache quantization bits (4 or 8)")
    parser.add_argument("--top-p", type=float, default=0.85, help="Dynamic router probability pruning threshold")
    parser.add_argument("--temp", "--temperature", type=float, default=0.0, dest="temperature", help="Sampling temperature (0.0 = greedy decoding)")
    parser.add_argument("--repetition-penalty", type=float, default=1.06, help="Mild sliding-window repetition penalty to prevent greedy loops (1.0 = disable, default: 1.06)")
    parser.add_argument("--max-think-tokens", type=int, default=0, help="Hard cap on <think> tokens before forcing </think> (0 = loop-breaker only)")
    parser.add_argument("--min-k", type=int, default=4, help="Minimum active experts per layer")
    parser.add_argument(
        "--min-load-k",
        type=int,
        default=None,
        help="Top-ranked experts that must be loaded before decoding continues; lower-ranked cold experts "
        "with weight < 0.15 are skipped and prefetched in the background (default: engine default)",
    )
    parser.add_argument("--max-um-gb", type=float, default=DEFAULT_MAX_UM_GB, help="Hard Unified Memory cap for expert slab (GB)")
    parser.add_argument("--dense-bits", type=int, default=None, choices=[4, 8], help="Optional runtime quantization for BF16 dense core (4 or 8)")
    parser.add_argument("--no-entropy-pruning", action="store_true", help="Disable Shannon entropy K_eff = exp(H) expert pruning")
    parser.add_argument("--entropy-scale", type=float, default=1.0, help="Scale factor on entropy K_eff (lower = faster, higher = more experts)")
    parser.add_argument("--warmth-boost", type=float, default=0.08, help="Context-warmth sorting boost for prompt-warm experts")
    parser.add_argument("--no-zero-sync", action="store_true", help="Disable speculative zero-sync GPU decode")
    parser.add_argument("--no-auto-clear", action="store_true", help="Keep full sliding context without auto-clearing on topic switches")
    parser.add_argument("--no-kv-reuse", action="store_true", help="Re-prefill the whole conversation every turn")
    parser.add_argument(
        "--session",
        default=None,
        help="Named chat session: history and its KV cache are saved to SSD and resumed on the next run",
    )
    parser.add_argument("--kv-cache-dir", default=str(DEFAULT_KV_CACHE_DIR), help="Where --session data is stored")
    parser.add_argument(
        "--cache-flush-interval",
        type=int,
        default=256,
        help="Flush dead Metal cache buffers every N decode tokens during long generations (0 = disable)",
    )
    parser.add_argument(
        "--loop-threshold",
        type=float,
        default=None,
        help="Override 1+4 interlinked loop confidence threshold at runtime (e.g. 0.50 for faster decode)",
    )
    parser.add_argument(
        "--coord-top-p",
        type=float,
        default=None,
        help="Override 1+4 adaptive pillar probability threshold at runtime (e.g. 0.80)",
    )
    parser.add_argument(
        "--auto-tune",
        action="store_true",
        help="Auto-select dense_bits, kv_bits, max_um_gb, cache flush, and 1+4 loop thresholds for Apple Silicon (M1-M6+), Intel, or Snapdragon",
    )
    parser.add_argument("--max-history-tokens", type=int, default=None, help="History token budget (default: context_length - max_tokens)")
    parser.add_argument("--no-ddg-search", action="store_true", help="Disable +1 Knowledge Pillar live DuckDuckGo search")
    parser.add_argument("--no-p2-memory", action="store_true", help="Disable P2 live session memory & visual memory seed")
    parser.add_argument("--p2-memory-db", default=str(DEFAULT_P2_MEMORY_DB), help="SQLite FTS5 live session DB for P2 (memory_vision)")
    parser.add_argument("--enable-mcp", action="store_true", help="Opt-in to start embedded MCP server (disabled by default during token generation)")
    parser.add_argument("--no-mcp", action="store_true", help="Keep embedded MCP server disabled (default)")
    parser.add_argument("--mcp-port", type=int, default=8765, help="Port for embedded +1 Knowledge Pillar MCP server (default: 8765)")
    parser.add_argument("--mcp-db", default=str(DEFAULT_KNOWLEDGE_DB), help="SQLite FTS5 static knowledge DB path")
    parser.add_argument("--mcp-live-url", default=None, help="Optional external live OpenAI server URL for Knowledge MCP (defaults to embedded model)")
    parser.add_argument("--system", default="You are a helpful, concise AI assistant.")
    args = parser.parse_args()

    # Support running `python3 scripts/chat.py --model-dir ./models/convert/...` from inside nplus1-moe/
    # when models/ lives in the parent workspace root.
    if not Path(args.model_dir).exists():
        _parent_cand = Path(__file__).resolve().parent.parent.parent / args.model_dir
        if _parent_cand.exists():
            args.model_dir = str(_parent_cand)

    if args.auto_tune:
        hw = detect_hardware_profile()
        if args.dense_bits is None:
            args.dense_bits = hw.recommended_dense_bits
        if args.kv_bits is None:
            args.kv_bits = hw.recommended_kv_bits
        if args.max_um_gb == DEFAULT_MAX_UM_GB:
            args.max_um_gb = hw.recommended_max_um_gb
        if args.cache_flush_interval == 256:
            args.cache_flush_interval = hw.recommended_cache_flush_interval
        if args.loop_threshold is None:
            args.loop_threshold = hw.recommended_loop_threshold
        if args.coord_top_p is None:
            args.coord_top_p = hw.recommended_coord_top_p
        if not hw.recommended_zero_sync:
            args.no_zero_sync = True
        print(
            f"[Auto-Tune] {hw.backend} ({hw.device_name}, {hw.total_memory_gb:.0f} GB RAM) -> "
            f"dense_bits={args.dense_bits}, kv_bits={args.kv_bits}, max_um_gb={args.max_um_gb:.1f}, "
            f"loop_threshold={args.loop_threshold}, coord_top_p={args.coord_top_p}"
        )

    max_history_tokens = (
        int(args.max_history_tokens)
        if args.max_history_tokens is not None
        else max(1024, int(args.context_length) - int(args.max_tokens))
    )

    # Keep MLX dead Metal buffer cache small so macOS Activity Monitor stays green!
    mx.set_cache_limit(256 * 1024 * 1024)

    print(
        f"Loading nplus1-moe ({args.bits}, ctx={args.context_length:,}, max_um_gb={args.max_um_gb:.1f} GB) "
        f"from {args.model_dir}..."
    )
    t0 = time.perf_counter()
    model, tokenizer, store, moes, total_experts = load_nplus1_model(
        args.model_dir,
        mode=args.bits,
        top_p=args.top_p,
        min_k=args.min_k,
        dense_bits=args.dense_bits,
        entropy_pruning=not args.no_entropy_pruning,
        entropy_scale=args.entropy_scale,
        warmth_boost=args.warmth_boost,
        zero_sync=not args.no_zero_sync,
        min_load_k=args.min_load_k,
        loop_threshold=args.loop_threshold,
        coord_top_p=args.coord_top_p,
    )
    max_per_layer, flush_n = configure_dynamic_slab(moes, store, args.max_um_gb, model=model)
    all_stores = list({id(m.store): m.store for m in moes}.values()) or [store]
    eff_cap_gb = sum(m.max_slab_experts * _gpu_expert_bytes(m.store) for m in moes) / (1024**3)
    caps_1p4 = [m.max_slab_experts for m in moes if m.num_experts <= 8]
    caps_esc = [m.max_slab_experts for m in moes if m.num_experts > 8]
    if caps_1p4 and caps_esc:
        cap_desc = f"1+4: {len(caps_1p4)}L ({caps_1p4[0]}/4) + escaped: {len(caps_esc)}L ({caps_esc[0]}/256) ~{eff_cap_gb:.1f} GB"
    else:
        cap_desc = f"{max_per_layer} experts/layer ~{eff_cap_gb:.1f} GB"
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s! "
        f"(Context: {args.context_length:,} tok | RAM cap: {cap_desc}). "
        f"Commands: /file <path> [prompt], /translate <lang> <text>, /know <key>=<val>, /mcp, /clear, /stats, /quit."
    )

    # Embedded +1 Knowledge Pillar MCP Server (auto-started in-process, logs live in chat!)
    mcp_store: StaticKnowledgeStore | None = None
    mcp_server: KnowledgePillarMCPServer | None = None
    mcp_httpd = None
    mcp_url: str | None = None
    _model_lock = __import__("threading").Lock()

    def _embedded_mcp_chat(sys_prompt: str, user_txt: str, max_toks: int, temp: float) -> str:
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}]
        ptxt = (
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if getattr(tokenizer, "chat_template", None)
            else f"system: {sys_prompt}\nuser: {user_txt}\nassistant: "
        )
        kw: dict = {"prompt": ptxt, "max_tokens": int(max_toks), "prefill_step_size": args.prefill_step_size}
        if temp > 0.0:
            from mlx_lm.sample_utils import make_sampler
            kw["sampler"] = make_sampler(temp=float(temp))
        chunks: list[str] = []
        with _model_lock:
            try:
                for r in stream_generate(model, tokenizer, **kw):
                    chunks.append(r.text)
            finally:
                _reset_transient()
                mx.clear_cache()
        return "".join(chunks)

    def _log_mcp_event(ev: dict) -> None:
        tname = ev.get("tool", "?")
        ms = ev.get("ms", 0.0)
        if not ev.get("ok"):
            print(f"[Knowledge-MCP] {tname} ERROR ({ms:.1f} ms): {ev.get('error')}", flush=True)
            return
        res = ev.get("result") or {}
        if tname == "knowledge_lookup":
            summary = f"{res.get('count', 0)} hit(s)"
        elif tname == "knowledge_translate":
            summary = f"lang={res.get('target_lang')} | src={res.get('source')}"
        elif tname == "knowledge_upsert":
            summary = f"saved key='{res.get('key')}'"
        elif tname == "knowledge_delete":
            summary = f"deleted={res.get('ok')} key='{res.get('key')}'"
        else:
            summary = f"src={res.get('source', 'ok')}"
        print(f"[Knowledge-MCP] {tname} -> {summary} ({ms:.1f} ms)", flush=True)

    if args.enable_mcp and not args.no_mcp:
        mcp_store = StaticKnowledgeStore(args.mcp_db)
        mcp_bridge = LiveInferenceBridge(
            base_url=args.mcp_live_url,
            model=Path(args.model_dir).name,
            local_chat_fn=None if args.mcp_live_url else _embedded_mcp_chat,
        )
        mcp_server = KnowledgePillarMCPServer(store=mcp_store, bridge=mcp_bridge, on_event=_log_mcp_event)
        mcp_httpd, _mcp_thr, mcp_url = mcp_server.start_embedded_http(host="127.0.0.1", port=args.mcp_port, path="/mcp")
        st_info = mcp_store.stats()
        print(
            f"[Knowledge-MCP] Active on {mcp_url} "
            f"(DB: {st_info['total_entries']} user entries | 6 tools | bridge: {mcp_bridge.mode} | 0.00 GB RAM)"
        )

    ddg_search = None if args.no_ddg_search else DuckDuckGoKnowledgeSearch()
    p2_memory = (
        None
        if args.no_p2_memory
        else LiveSessionMemory(db_path=args.p2_memory_db, session_id=args.session or "live")
    )
    print(
        "[1+4 Cognitive Pillars] "
        f"+1 Knowledge: {'DuckDuckGo Live Search' if ddg_search else 'Offline'} | "
        "P0: reasoning_logic | P1: code_math | "
        f"P2: memory_vision ({f'{p2_memory.count()} memories, visual seed ready' if p2_memory else 'off'}) | "
        "P3: philosophy_emotion\n"
    )

    def _reset_transient() -> None:
        ctrl = getattr(model, "_zero_sync_ctrl", None)
        if ctrl is not None and hasattr(ctrl, "reset_transient"):
            ctrl.reset_transient()

    def _reset_context_state() -> None:
        for m in moes:
            if hasattr(m, "reset_context_warmth"):
                m.reset_context_warmth()
        _reset_transient()
        mx.clear_cache()

    def _allocated_slab_gb(loaded: int) -> float:
        slab_bytes = sum(getattr(m, "slab_nbytes", 0) for m in moes)
        return slab_bytes / (1024**3) if slab_bytes > 0 else loaded * store.layout.raw_bytes / (1024**3)

    history: list[dict[str, str]] = [{"role": "system", "content": args.system}] if args.system else []
    fresh_history = list(history)
    kv_dir = Path(args.kv_cache_dir).expanduser()
    fingerprint = model_fingerprint(args.model_dir, args.bits, args.dense_bits)
    kv_path = session_file(kv_dir, fingerprint, args.session) if args.session else None
    hist_path = (kv_dir / "histories" / (session_file(kv_dir, "", args.session).stem + ".json")) if args.session else None
    kv_sess = SessionKVCache(model, fingerprint, path=kv_path, enabled=not args.no_kv_reuse)
    if hist_path is not None and hist_path.is_file():
        try:
            history = json.loads(hist_path.read_text())
            print(
                f"[Resumed session '{args.session}': {sum(m['role'] != 'system' for m in history)} messages, "
                f"{kv_sess.cached_tokens:,} tokens cached on SSD"
                + (f" (cache not used: {kv_sess.last_load_error})" if kv_sess.last_load_error else "")
                + "]\n"
            )
        except (OSError, ValueError):
            history = list(fresh_history)

    def _save_history() -> None:
        if hist_path is None:
            return
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = hist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(history, ensure_ascii=False))
        os.replace(tmp, hist_path)

    term = TerminalChatInput()

    try:
        while True:
            try:
                user_input = term.read_prompt()
            except KeyboardInterrupt:
                print()
                break
            if user_input is None:
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
                break
            if user_input.lower() == "/clear":
                history = list(fresh_history)
                kv_sess.reset(delete_file=True)
                _save_history()
                _reset_context_state()
                print("[Conversation cleared — GPU expert slab stays warm, prompt warmth reset!]\n")
                continue
            if user_input.lower().startswith("/file "):
                rest = user_input[6:].strip()
                parts = rest.split(None, 1)
                fpath = Path(parts[0]).expanduser()
                if not fpath.is_file():
                    print(f"[File not found: {fpath}]\n")
                    continue
                file_text = fpath.read_text(errors="replace")
                question = parts[1].strip() if len(parts) > 1 else "Summarize this document accurately."
                user_input = f"Document ({fpath.name}):\n```\n{file_text}\n```\n\n{question}"
                print(f"[Loaded {fpath.name}: ~{_estimate_tokens(file_text, tokenizer):,} tokens]")
            if user_input.lower() == "/mcp":
                if mcp_server is None or mcp_store is None:
                    print("[Knowledge-MCP] Disabled (--no-mcp).\n")
                else:
                    st_info = mcp_store.stats()
                    print(
                        f"[Knowledge-MCP] Endpoint: {mcp_url} | Entries: {st_info['total_entries']} | "
                        f"Bridge: {mcp_server.bridge.mode} | Recent calls: {len(mcp_server.event_log)}"
                    )
                    for ev in mcp_server.event_log[-5:]:
                        print(f"  - {ev.get('tool')} ({ev.get('ms')} ms, ok={ev.get('ok')})")
                    print()
                continue
            if user_input.lower().startswith("/know "):
                if mcp_server is None:
                    print("[Knowledge-MCP] Disabled (--no-mcp).\n")
                    continue
                body_str = user_input[6:].strip()
                if "=" not in body_str:
                    print("[Usage: /know <key> = <content>  e.g. /know exact:french:hello = Bonjour]\n")
                    continue
                k_part, v_part = body_str.split("=", 1)
                dom = "translation" if k_part.strip().startswith(("exact:", "glossary:")) else "general"
                mcp_server.handle_rpc(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "knowledge_upsert", "arguments": {"key": k_part.strip(), "content": v_part.strip(), "domain": dom}}}
                )
                print()
                continue
            if user_input.lower().startswith("/translate "):
                if mcp_server is None:
                    print("[Knowledge-MCP] Disabled (--no-mcp).\n")
                    continue
                parts = user_input[11:].strip().split(None, 1)
                if len(parts) < 2:
                    print("[Usage: /translate <target_lang> <text>  e.g. /translate French Hello world]\n")
                    continue
                t_lang, t_text = parts[0], parts[1]
                rpc_res = mcp_server.handle_rpc(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "knowledge_translate", "arguments": {"target_lang": t_lang, "text": t_text}}}
                )
                payload = (rpc_res or {}).get("result", {}).get("structuredContent", {})
                print(f"Model ({t_lang}) > {payload.get('translation') or payload}\n")
                continue
            if user_input.lower().startswith("/search "):
                if ddg_search is None:
                    print("[+1-DDG] Disabled (--no-ddg-search).\n")
                    continue
                q_str = user_input[8:].strip()
                t_s0 = time.perf_counter()
                hits = ddg_search.search(q_str, max_results=4)
                print(f"[+1-DDG] {len(hits)} live results in {(time.perf_counter() - t_s0)*1000:.0f} ms:")
                for idx_h, h in enumerate(hits, 1):
                    print(f"  {idx_h}. {h.title}: {h.snippet[:160]}" + (f" ({h.url})" if h.url else ""))
                print()
                continue
            if user_input.lower() == "/memory" or user_input.lower().startswith("/memory "):
                if p2_memory is None:
                    print("[P2-Memory] Disabled (--no-p2-memory).\n")
                    continue
                mq = user_input[7:].strip() or "recent session"
                recs = p2_memory.recall(mq, top_k=5)
                print(f"[P2-Memory] {len(recs)} recalled memories (total={p2_memory.count()}):")
                for rec in recs:
                    print(f"  - [{rec.role} | {rec.emotional_tone}] {rec.content[:140]} (cues: {rec.visual_cue})")
                print()
                continue
            if user_input.lower().startswith("/seed"):
                if p2_memory is None:
                    print("[P2-VisionSeed] Disabled (--no-p2-memory).\n")
                    continue
                cue = user_input[5:].strip() or (history[-1]["content"] if history else "quiet twilight reflection")
                seed, _ = p2_memory.create_visual_memory_seed(cue)
                print(f"[P2-VisionSeed] {json.dumps(seed.to_dict(), indent=2)}\n")
                continue
            if user_input.lower() == "/stats":
                loaded = sum(m.num_loaded for m in moes)
                slab_gb = _allocated_slab_gb(loaded)
                active_gb = mx.get_active_memory() / (1024**3)
                rss = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)) if resource is not None else 0.0
                hist_toks = _estimate_tokens("\n".join(m["content"] for m in history), tokenizer)
                print(
                    f"[Stats: ctx {hist_toks:,}/{args.context_length:,} tok | "
                    f"{loaded:,}/{total_experts:,} experts ({loaded/total_experts*100:.1f}%) | "
                    f"Slab: {slab_gb:.2f} GB | Active Metal: {active_gb:.2f} GB | Peak RSS: {rss:.2f} GB]\n"
                )
                continue

            history, ctx_note, ctx_action = _manage_history(
                history,
                user_input,
                tokenizer,
                max_history_tokens,
                auto_clear=not args.no_auto_clear,
            )
            if ctx_action == "cleared":
                kv_sess.reset(delete_file=False)
                _reset_context_state()
            elif ctx_action == "trimmed":
                _reset_transient()
                mx.clear_cache()
            if ctx_note:
                print(f"[{ctx_note}]")
            # Gather live +1 Knowledge (DuckDuckGo) & P2 (Live Session Memory) grounding without mutating saved history
            live_blocks: list[str] = []
            if ddg_search is not None and should_trigger_live_search(user_input):
                t_ddg = time.perf_counter()
                ddg_hits = ddg_search.search(user_input, max_results=3)
                if ddg_hits:
                    live_blocks.append(ddg_search.format_knowledge_context(user_input, ddg_hits))
                    print(f"[+1-DDG] Grounded with {len(ddg_hits)} live results ({(time.perf_counter() - t_ddg)*1000:.0f} ms)")
            if p2_memory is not None:
                p2_ctx = p2_memory.format_session_context(user_input, top_k=3)
                if p2_ctx:
                    live_blocks.append(p2_ctx)

            history.append({"role": "user", "content": user_input})
            turn_messages = list(history)
            if live_blocks:
                turn_messages[-1] = {
                    "role": "user",
                    "content": "\n\n".join(live_blocks) + "\n\nUser request:\n" + user_input,
                }
            prompt_text = (
                tokenizer.apply_chat_template(turn_messages, tokenize=False, add_generation_prompt=True)
                if getattr(tokenizer, "chat_template", None)
                else "\n".join(f"{m['role']}: {m['content']}" for m in turn_messages) + "\nassistant: "
            )

            # Enforce hard context_length ceiling on prompt tokens so 32K never OOMs
            prompt_ids = tokenizer.encode(prompt_text) if hasattr(tokenizer, "encode") else None
            prompt_tok_count = len(prompt_ids) if prompt_ids is not None else len(prompt_text) // 4
            max_prompt_tokens = max(512, int(args.context_length) - min(int(args.max_tokens), int(args.context_length) // 4))
            gen_prompt: str | list[int] = prompt_ids if prompt_ids is not None else prompt_text
            if prompt_ids is not None and prompt_tok_count > max_prompt_tokens:
                # Preserve system/start prefix + newest tail tokens
                keep_head = min(256, max_prompt_tokens // 8)
                keep_tail = max_prompt_tokens - keep_head
                gen_prompt = prompt_ids[:keep_head] + prompt_ids[-keep_tail:]
                print(f"[Context truncated: {prompt_tok_count:,} -> {len(gen_prompt):,} tokens to fit {args.context_length:,} window]")
                prompt_tok_count = len(gen_prompt)

            prompt_cache = None
            if isinstance(gen_prompt, list):
                gen_prompt, prompt_cache, _session_cb = kv_sess.begin_turn(gen_prompt)
            fed_tokens = len(gen_prompt) if isinstance(gen_prompt, list) else prompt_tok_count
            show_progress = fed_tokens > args.prefill_step_size
            prefill_printed = False

            def _progress_cb(done: int, total: int) -> None:
                nonlocal prefill_printed
                if not show_progress:
                    return
                if done < total:
                    pct = (done / max(total, 1)) * 100.0
                    sys.stdout.write(f"\r[Prefilling {done:,}/{total:,} tokens ({pct:4.1f}%)...]")
                    sys.stdout.flush()
                    prefill_printed = True
                elif prefill_printed:
                    sys.stdout.write(f"\r[Prefilled {total:,} tokens]                    \n")
                    sys.stdout.flush()
                    prefill_printed = False

            gen_kwargs: dict = {
                "prompt": gen_prompt,
                "max_tokens": args.max_tokens,
                "prefill_step_size": args.prefill_step_size,
                "prompt_progress_callback": _progress_cb,
            }
            if prompt_cache is not None:
                gen_kwargs["prompt_cache"] = prompt_cache

                def _cb(done: int, total: int, _inner=_session_cb) -> None:
                    _inner(done, total)
                    _progress_cb(done, total)

                gen_kwargs["prompt_progress_callback"] = _cb
            if args.kv_bits is not None:
                gen_kwargs["kv_bits"] = args.kv_bits
                gen_kwargs["kv_group_size"] = 64
                gen_kwargs["quantized_kv_start"] = 2048
            if args.temperature > 0.0:
                from mlx_lm.sample_utils import make_sampler
                gen_kwargs["sampler"] = make_sampler(temp=float(args.temperature))
            guard_procs = make_reasoning_guard_processors(
                tokenizer,
                prompt_text=prompt_text,
                repetition_penalty=args.repetition_penalty,
                max_think_tokens=args.max_think_tokens,
            )
            if guard_procs:
                gen_kwargs["logits_processors"] = guard_procs

            if not show_progress:
                print("\nModel > ", end="", flush=True)
            else:
                print()
            reply_chunks: list[str] = []
            gen = 0
            t_start = None
            cancelled = False
            try:
                with _model_lock:
                    for resp in stream_generate(model, tokenizer, **gen_kwargs):
                        if t_start is None:
                            if show_progress:
                                print("Model > ", end="", flush=True)
                            t_start = time.perf_counter()
                            for st in all_stores:
                                st.reset_stats()
                            for m in moes:
                                m.reset_stats()
                        print(resp.text, end="", flush=True)
                        reply_chunks.append(resp.text)
                        gen += 1
                        if args.cache_flush_interval > 0 and (gen % args.cache_flush_interval) == 0:
                            mx.clear_cache()
            except KeyboardInterrupt:
                cancelled = True
                print("\n[Generation cancelled]")
            finally:
                if prompt_cache is not None:
                    kv_sess.end_turn()
                _reset_transient()
                for m in moes:
                    m.flush_pending_to_slab(max_slab_experts=m.max_slab_experts)
                mx.clear_cache()

            reply_text = "".join(reply_chunks)
            if cancelled and not reply_text:
                history.pop()
                continue
            cleaned_reply = _clean_assistant_for_history(reply_text)
            history.append({"role": "assistant", "content": cleaned_reply})
            if p2_memory is not None:
                p2_memory.record_turn("user", user_input)
                if cleaned_reply:
                    p2_memory.record_turn("assistant", cleaned_reply)
            _save_history()

            dt = (time.perf_counter() - t_start) if t_start else 1.0
            n_dec = max(gen - 1, 1)
            tok_s = n_dec / dt
            ssd_mb = (sum(st.stats.ssd_bytes_read for st in all_stores) / (1024 * 1024)) / n_dec
            hits = sum(m.decode_hits for m in moes)
            misses = sum(m.decode_misses for m in moes)
            reuse = hits / max(hits + misses, 1) * 100.0
            loaded = sum(m.num_loaded for m in moes)
            slab_gb = _allocated_slab_gb(loaded)
            active_gb = mx.get_active_memory() / (1024**3)
            print(
                f"\n\n[{gen} toks | ctx {prompt_tok_count + gen:,}/{args.context_length:,} | "
                + (f"prefill {fed_tokens:,} new + {kv_sess.last_reused_tokens:,} cached | " if prompt_cache is not None else "")
                + f"{tok_s:.1f} tok/s | "
                f"{reuse:.1f}% reuse | {ssd_mb:.1f} MB/tok SSD | {slab_gb:.2f} GB slab / {active_gb:.2f} GB Metal ({loaded/total_experts*100:.1f}%)]\n"
            )
    finally:
        _reset_transient()
        if p2_memory is not None:
            p2_memory.close()
        if mcp_httpd is not None:
            mcp_httpd.shutdown()
            mcp_httpd.server_close()
        if mcp_store is not None:
            mcp_store.close()
        term.close()
        for st in all_stores:
            st.close()


if __name__ == "__main__":
    main()
