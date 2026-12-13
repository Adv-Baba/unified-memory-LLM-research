#!/usr/bin/env python3
"""Live +1 Knowledge Pillar MCP Server CLI (Streamable HTTP for Apple TtAIStudio + stdio).

Examples:
  # 1. Start Streamable HTTP MCP server (works on Apple macOS, iOS, iPadOS & Python backend):
  python3 scripts/knowledge_mcp_server.py \
    --transport http --host 127.0.0.1 --port 8765 \
    --live-server-url http://127.0.0.1:8000/v1

  # 2. Register in Apple TtAIStudio -> Plugin Hub -> Add MCP Server:
  #      Name:      knowledge_pillar
  #      Transport: http
  #      URL:       http://127.0.0.1:8765/mcp
  #    Then Connect and set Policy -> allow.

  # 3. Or run over stdio (macOS / Python backend):
  python3 scripts/knowledge_mcp_server.py --transport stdio --live-server-url http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def _load_knowledge_mcp():
    """Load knowledge_mcp without requiring mlx.core (runs on headless/Intel/Snapdragon/Linux servers too!)."""
    mod_path = _REPO_ROOT / "nplus1_moe" / "knowledge_mcp.py"
    spec = importlib.util.spec_from_file_location("nplus1_knowledge_mcp_standalone", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_kmcp = _load_knowledge_mcp()
DEFAULT_KNOWLEDGE_DB = _kmcp.DEFAULT_KNOWLEDGE_DB
KnowledgePillarMCPServer = _kmcp.KnowledgePillarMCPServer
LiveInferenceBridge = _kmcp.LiveInferenceBridge
StaticKnowledgeStore = _kmcp.StaticKnowledgeStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Live +1 Knowledge Pillar MCP Server (HTTP + stdio)")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http", help="MCP transport (default: http)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/iOS)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--path", default="/mcp", help="HTTP MCP endpoint path (default: /mcp)")
    parser.add_argument("--db", default=str(DEFAULT_KNOWLEDGE_DB), help="SQLite FTS5 static knowledge DB path")
    parser.add_argument(
        "--live-server-url",
        default=os.environ.get("NPLUS1_LIVE_SERVER_URL"),
        help="Optional live OpenAI-compatible server URL (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument("--live-model", default=os.environ.get("NPLUS1_LIVE_MODEL", "local"), help="Model name for live server")
    parser.add_argument("--api-key", default=os.environ.get("NPLUS1_LIVE_API_KEY", "local"), help="Bearer token for live server")
    parser.add_argument("--no-seed", action="store_true", help="Do not seed default static multilingual/architecture entries")
    args = parser.parse_args()

    store = StaticKnowledgeStore(args.db)
    seeded = 0 if args.no_seed else store.seed_defaults()
    bridge = LiveInferenceBridge(base_url=args.live_server_url, model=args.live_model, api_key=args.api_key)
    mcp = KnowledgePillarMCPServer(store=store, bridge=bridge)

    if args.transport == "stdio":
        try:
            mcp.serve_stdio()
        finally:
            store.close()
        return

    httpd = mcp.build_http_server(host=args.host, port=args.port, path=args.path)
    norm_path = "/" + args.path.strip("/")
    print(
        f"[Knowledge Pillar MCP] Listening on http://{args.host}:{args.port}{norm_path} "
        f"(health: http://{args.host}:{args.port}/health)\n"
        f"  Static DB   : {store.db_path} ({store.stats()['total_entries']} entries"
        + (f", seeded {seeded}" if seeded else "")
        + ")\n"
        f"  Live Server : {args.live_server_url or '(static-only; pass --live-server-url http://127.0.0.1:8000/v1)'}\n"
        f"  Apple Setup : Plugin Hub -> Add MCP -> transport=http, url=http://{args.host}:{args.port}{norm_path}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        store.close()


if __name__ == "__main__":
    main()
