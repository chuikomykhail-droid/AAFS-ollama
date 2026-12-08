"""The local model, reached through Ollama's HTTP API on 127.0.0.1. Nothing leaves the machine.

Two calls are used: /api/chat (with tool definitions) and /api/embed. Plain HTTP, no SDK, so every field
that is sent is visible here. The agent loop needs only `ChatModel.chat`, so tests drive it with a script.
"""
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

OLLAMA_URL = os.environ.get('OLLAMA_HOST_URL', 'http://127.0.0.1:11434')
CHAT_MODEL = os.environ.get('AAFS_CHAT_MODEL', 'qwen3:4b-instruct-2507-q4_K_M')
EMBED_MODEL = os.environ.get('AAFS_EMBED_MODEL', 'embeddinggemma:300m')
NUM_CTX = int(os.environ.get('AAFS_NUM_CTX', '6144'))   # 8192 pushed 16 of 37 layers off a 4 GB GPU


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    message: dict[str, Any]          # the assistant message as received; goes back into the history
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    eval_count: int = 0              # generated tokens
    eval_seconds: float = 0.0


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> Reply: ...


class LLMError(Exception):
    pass


class OllamaChat:
    def __init__(self, model: str = CHAT_MODEL, url: str = OLLAMA_URL, num_ctx: int = NUM_CTX, timeout: float = 300):
        self.model, self.url, self.num_ctx = model, url.rstrip('/'), num_ctx
        self.http = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        body = {'model': self.model, 'messages': messages, 'tools': tools, 'stream': False,
                'options': {'temperature': 0, 'num_ctx': self.num_ctx}}
        data = _post(self.http, f'{self.url}/api/chat', body)
        msg = data.get('message') or {}
        calls = [ToolCall(c['function']['name'], c['function'].get('arguments') or {})
                 for c in msg.get('tool_calls') or []]
        return Reply(msg, msg.get('content') or '', calls, data.get('eval_count', 0),
                     data.get('eval_duration', 0) / 1e9)


class OllamaEmbed:
    """embeddinggemma expects task prefixes for queries and documents."""

    def __init__(self, model: str = EMBED_MODEL, url: str = OLLAMA_URL, timeout: float = 300):
        self.model, self.url = model, url.rstrip('/')
        self.http = httpx.Client(timeout=timeout)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return _post(self.http, f'{self.url}/api/embed', {'model': self.model, 'input': texts})['embeddings']

    def documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f'title: none | text: {t}' for t in texts])

    def query(self, text: str) -> list[float]:
        return self._embed([f'task: search result | query: {text}'])[0]


def _post(http: httpx.Client, url: str, body: dict) -> dict:
    try:
        r = http.post(url, json=body)
    except httpx.ConnectError as e:
        raise LLMError(f'Ollama is not reachable at {url}: start it with `ollama serve`') from e
    if r.status_code != 200:
        raise LLMError(f'Ollama answered {r.status_code}: {r.text[:300]}')
    return r.json()
