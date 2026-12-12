"""Abstract contracts (LSP/ISP/DIP). Routes, automations and agents depend only on these."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, Sequence


# ---------------------------------------------------------------- inference
@dataclass
class GenerationParams:
    max_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    stop: list[str] | None = None
    thinking: bool | None = None  # None = model default; False disables <think> where the template supports it


@dataclass
class GenerationMetrics:
    tokens_generated: int = 0
    prompt_tokens: int = 0
    tokens_per_second: float = 0.0
    prefill_tokens_per_second: float = 0.0
    elapsed_seconds: float = 0.0
    reuse_pct: float = 0.0
    ssd_mb_per_token: float = 0.0
    um_gb: float = 0.0
    finish_reason: str = "stop"

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ChatMessage:
    role: str
    content: str
    images: list[str] = field(default_factory=list)  # local file paths

    def as_template_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class InferenceProvider(ABC):
    """Unified contract for every model runner (Text MoE, VLM MoE, DeepSeek-V4, Mock)."""

    model_id: str
    bits: str
    context_length: int
    supports_vision: bool = False

    @abstractmethod
    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        tools: list[dict] | None = None,
    ) -> Iterator[str]:
        """Synchronous token stream. Must clean transient state in `finally`."""

    def last_metrics(self) -> GenerationMetrics:
        return GenerationMetrics()

    @abstractmethod
    def count_tokens(self, text: str) -> int: ...

    @abstractmethod
    def reset_context_warmth(self) -> None: ...

    @abstractmethod
    def flush_cache(self) -> None: ...

    @abstractmethod
    def stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def close(self) -> None: ...


# ---------------------------------------------------------------- tools
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    plugin_id: str
    destructive: bool = False

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


@dataclass
class ToolResult:
    ok: bool
    output: Any
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "output": self.output, "error": self.error}


class ToolExecutor(ABC):
    """Unified contract for native plugins and MCP-backed tools."""

    plugin_id: str

    @abstractmethod
    def list_tools(self) -> list[ToolSpec]: ...

    @abstractmethod
    async def execute(self, tool: str, arguments: dict[str, Any], context: "ToolContext") -> ToolResult: ...

    async def close(self) -> None:  # optional
        return None


@dataclass
class ToolContext:
    workspace: str
    caller: str = "chat"  # chat | api | agent | automation
    secrets: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------- automation / agents
class Trigger(ABC):
    kind: str

    @abstractmethod
    def describe(self, config: dict) -> str: ...

    @abstractmethod
    def validate(self, config: dict) -> None: ...


class StepAction(ABC):
    kind: str

    @abstractmethod
    async def run(self, step: dict, state: dict, deps: Any) -> Any: ...


class AgentRunner(ABC):
    @abstractmethod
    async def run_turn(self, agent_context: Any, user_message: str) -> AsyncIterator[dict]: ...
