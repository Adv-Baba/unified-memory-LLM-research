#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible HTTP API server for nplus1-moe (2+1-bit & 4+1-bit).

Prerequisites:
  Run `scripts/convert.py` ONCE for your model before starting the server.

Usage:
  python3 scripts/serve.py --model-dir ./models/qwen80b-2p1 --bits 2p1 --max-um-gb 12 --port 8000

Endpoints:
  GET  /health
  GET  /stats
  GET  /v1/models
  POST /v1/completions        (supports stream: true/false)
  POST /v1/chat/completions   (supports stream: true/false)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe.moe_runtime import DEFAULT_MAX_UM_GB, DEFAULT_PREFILL_STEP_SIZE
from nplus1_moe import NPlus1Engine


def _make_handler(engine: NPlus1Engine, model_name: str):
    class NPlus1APIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"[nplus1-api] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict | None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {e}"}})
                return None

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "model": model_name, "bits": engine.bits})
                return
            if path == "/stats":
                st = engine.stats()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "model": model_name,
                        "bits": st.bits,
                        "loaded_experts": st.loaded_experts,
                        "total_experts": st.total_experts,
                        "loaded_pct": round(st.loaded_pct, 2),
                        "um_gb": round(st.um_gb, 3),
                        "max_um_gb": st.max_um_gb,
                        "peak_rss_gb": round(st.peak_rss_gb, 3),
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "nplus1-moe",
                            }
                        ],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})

        def _start_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def _send_sse(self, data: str) -> None:
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_json()
            if body is None:
                return

            max_tokens = int(body.get("max_tokens", 512))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            stop = body.get("stop")
            if isinstance(stop, str):
                stop = [stop]
            stream = bool(body.get("stream", False))
            req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if path == "/v1/completions":
                prompt = body.get("prompt", "")
                if not isinstance(prompt, str):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'prompt' must be a string"}})
                    return

                if stream:
                    self._start_sse()
                    for chunk in engine.stream(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        sampling_top_p=top_p,
                        use_chat_template=False,
                        stop=stop,
                    ):
                        event = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"text": chunk, "index": 0, "finish_reason": None}],
                        }
                        self._send_sse(json.dumps(event))
                    self._send_sse("[DONE]")
                    return

                res = engine.generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    sampling_top_p=top_p,
                    use_chat_template=False,
                    stop=stop,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"text": res.text, "index": 0, "finish_reason": res.finish_reason}],
                        "usage": {
                            "completion_tokens": res.tokens_generated,
                            "tokens_per_second": round(res.tokens_per_second, 2),
                            "um_gb": round(res.um_gb, 3),
                        },
                    },
                )
                return

            if path == "/v1/chat/completions":
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": "'messages' must be a non-empty list"}},
                    )
                    return

                if stream:
                    self._start_sse()
                    for chunk in engine.stream_messages(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        sampling_top_p=top_p,
                        stop=stop,
                    ):
                        event = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                        }
                        self._send_sse(json.dumps(event))
                    done_event = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self._send_sse(json.dumps(done_event))
                    self._send_sse("[DONE]")
                    return

                res = engine.complete_messages(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    sampling_top_p=top_p,
                    stop=stop,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.text},
                                "finish_reason": res.finish_reason,
                            }
                        ],
                        "usage": {
                            "completion_tokens": res.tokens_generated,
                            "tokens_per_second": round(res.tokens_per_second, 2),
                            "um_gb": round(res.um_gb, 3),
                        },
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown endpoint: {path}"}})

    return NPlus1APIHandler


def create_server(engine: NPlus1Engine, host: str = "127.0.0.1", port: int = 8000, model_name: str | None = None):
    name = model_name or f"{engine.model_dir.name}-{engine.bits}"
    return ThreadingHTTPServer((host, port), _make_handler(engine, name))


def main():
    parser = argparse.ArgumentParser(description="OpenAI-compatible HTTP API server for nplus1-moe")
    parser.add_argument("--model-dir", required=True, help="Directory created by one-time scripts/convert.py")
    parser.add_argument("--bits", default="2p1", choices=["2p1", "4p1", "16p1"], help="2p1 (2.0 bpw), 4p1 (3.0 bpw), or 16p1 (9.0 bpw FP16)")
    parser.add_argument("--max-um-gb", type=float, default=DEFAULT_MAX_UM_GB, help="Hard Unified Memory cap for expert slab (GB)")
    parser.add_argument("--top-p", type=float, default=0.85, help="Dynamic router probability pruning threshold")
    parser.add_argument("--min-k", type=int, default=4, help="Minimum active experts per layer")
    parser.add_argument("--dense-bits", type=int, default=None, choices=[4, 8], help="Optional runtime quantization for BF16 dense core (4 or 8)")
    parser.add_argument("--no-entropy-pruning", action="store_true", help="Disable Shannon entropy K_eff = exp(H) expert pruning")
    parser.add_argument("--entropy-scale", type=float, default=1.0, help="Scale factor on entropy K_eff")
    parser.add_argument("--warmth-boost", type=float, default=0.08, help="Context-warmth sorting boost")
    parser.add_argument("--no-zero-sync", action="store_true", help="Disable speculative zero-sync GPU decode")
    parser.add_argument("--context-length", "--ctx", type=int, default=32768, dest="context_length", help="Context window length in tokens (default: 32768)")
    parser.add_argument("--prefill-step-size", type=int, default=DEFAULT_PREFILL_STEP_SIZE, help="Tokens per prefill chunk")
    parser.add_argument("--kv-bits", type=int, default=None, choices=[4, 8], help="Optional KV cache quantization bits (4 or 8)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default=None, help="Model ID reported by /v1/models")
    args = parser.parse_args()

    print(f"Loading nplus1-moe ({args.bits}, max_um_gb={args.max_um_gb:.1f} GB) from {args.model_dir}...")
    engine = NPlus1Engine(
        model_dir=args.model_dir,
        bits=args.bits,
        max_um_gb=args.max_um_gb,
        top_p=args.top_p,
        min_k=args.min_k,
        dense_bits=args.dense_bits,
        entropy_pruning=not args.no_entropy_pruning,
        entropy_scale=args.entropy_scale,
        warmth_boost=args.warmth_boost,
        zero_sync=not args.no_zero_sync,
        context_length=args.context_length,
        prefill_step_size=args.prefill_step_size,
        kv_bits=args.kv_bits,
    )
    server = create_server(engine, host=args.host, port=args.port, model_name=args.model_name)
    print(f"Ready in {engine.load_seconds:.2f}s! Serving OpenAI-compatible API at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
