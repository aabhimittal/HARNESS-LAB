"""Minimal ReAct loop with middleware hooks. Each harness factor is a middleware (hlab/middleware/)."""
import json
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

from anthropic.types import TextBlock, ToolUseBlock

from hlab.core.tools import TOOLS, execute

SYSTEM = ("You are an autonomous agent in a Linux container. The working directory is /work. "
          "Use the tools to complete the task. When you are finished, reply with a one-line summary "
          "and make no further tool calls.")
TRUNCATED = ("Your reply hit the output limit and was cut off. Continue, and write large files in smaller pieces "
             "(several write_file calls or appends).")


@dataclass
class Step:
    content: list  # SDK content blocks; appended to history unchanged (append-only, keeps thinking blocks valid)
    stop_reason: str
    usage: dict = field(default_factory=dict)


class AnthropicModel:
    def __init__(self, model, max_tokens=16000):
        import anthropic
        self.client, self.name, self.max_tokens = anthropic.Anthropic(), model, max_tokens

    def step(self, system, messages, tools):
        kw = {"tools": tools} if tools else {}
        r = self.client.messages.create(model=self.name, max_tokens=self.max_tokens,
                                        system=system, messages=messages, **kw)
        return Step(r.content, r.stop_reason, r.usage.model_dump())


class RateLimiter:
    """Spaces requests from every worker thread to at most `rpm` per minute, and makes one worker's 429 pause them
    all, so parallel workers stop re-triggering the limit together.
    shortcut: in-process only; separate runner processes each get their own limiter."""

    def __init__(self, rpm):
        self.interval, self.next, self.lock = 60.0 / rpm, 0.0, threading.Lock()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.interval
        time.sleep(start - now)

    def penalize(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


class OpenAIModel:
    """Any OpenAI-compatible chat endpoint (default: NVIDIA NIM). History stays in Anthropic block format and is
    translated on every call, so middlewares, traces and the grader don't know which API is behind the loop."""
    STOP = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}

    def __init__(self, model, base_url="https://integrate.api.nvidia.com/v1", key_env="NVIDIA_API_KEY",
                 max_tokens=4096, retries=12, max_backoff=300, limiter=None):
        self.name, self.url, self.key_env, self.max_tokens, self.retries = model, base_url, key_env, max_tokens, retries
        self.max_backoff, self.limiter = max_backoff, limiter

    def backoff(self, attempt, retry_after=None):
        """Seconds to wait before retry `attempt`. Jitter de-syncs parallel workers that were throttled together.
        shortcut: per-worker backoff only, no shared token bucket across workers; add one if 429s still exhaust retries."""
        import random
        if retry_after:
            return min(self.max_backoff, float(retry_after))
        return min(self.max_backoff, 2 ** attempt) * random.uniform(0.5, 1.5)

    @staticmethod
    def to_openai(system, messages, tools):
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            blocks = [b if isinstance(b, dict) else b.model_dump() for b in blocks]
            text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
            if m["role"] == "assistant":
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                         for b in blocks if b["type"] == "tool_use"]
                out.append({"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {})})
                continue
            for b in blocks:
                if b["type"] == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])})
            if text:
                out.append({"role": "user", "content": text})
        fns = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                 "parameters": t["input_schema"]}} for t in tools]
        return out, fns

    @classmethod
    def from_openai(cls, resp, n_messages):
        msg, finish = resp["choices"][0]["message"], resp["choices"][0].get("finish_reason")
        content = [TextBlock(type="text", text=msg["content"])] if msg.get("content") else []
        for i, c in enumerate(msg.get("tool_calls") or []):
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:  # goes back to the model as a tool error (missing argument)
                args = {}
            content.append(ToolUseBlock(type="tool_use", id=c.get("id") or f"call_{n_messages}_{i}",
                                        name=c["function"]["name"], input=args if isinstance(args, dict) else {}))
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else cls.STOP.get(finish, "end_turn")
        u = resp.get("usage") or {}
        return Step(content, stop, {"input_tokens": u.get("prompt_tokens", 0),
                                    "output_tokens": u.get("completion_tokens", 0)})

    def step(self, system, messages, tools):
        import urllib.error
        import urllib.request
        msgs, fns = self.to_openai(system, messages, tools)
        body = {"model": self.name, "messages": msgs, "max_tokens": self.max_tokens, **({"tools": fns} if fns else {})}
        # With a network secret the proxy swaps in the real key, so a placeholder is enough here.
        key = os.environ.get(self.key_env, "proxy-injected")
        req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        for attempt in range(self.retries + 1):
            if self.limiter:
                self.limiter.acquire()
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return self.from_openai(json.load(r), len(messages))
            except urllib.error.HTTPError as e:  # free tiers rate-limit hard: back off on 429/5xx, fail on the rest
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise RuntimeError(f"HTTP {e.code} from {self.url}: {e.read()[:500]!r}") from e
                wait = self.backoff(attempt, e.headers.get("Retry-After"))
                if self.limiter and e.code == 429:  # the quota is shared, so every worker waits; acquire() sleeps
                    self.limiter.penalize(wait)
                else:
                    time.sleep(wait)
            except (urllib.error.URLError, ConnectionError, TimeoutError):  # dropped connections are transient too
                if attempt == self.retries:
                    raise
                time.sleep(self.backoff(attempt))


class ScriptedModel:
    """Replays fixed bash commands, then stops. Oracle = the task's reference solution; null = no commands."""

    def __init__(self, commands, name="scripted"):
        self.commands, self.name = list(commands), name

    def step(self, system, messages, tools):
        if self.commands and tools:
            cmd = self.commands.pop(0)
            return Step([ToolUseBlock(type="tool_use", id=f"toolu_{len(messages)}", name="bash",
                                      input={"command": cmd})], "tool_use")
        return Step([TextBlock(type="text", text="done")], "end_turn")


@dataclass
class Run:
    """Mutable state of one agent run; middlewares read and change it through their hooks."""
    model: object
    sandbox: object
    trace: object
    prompt: str  # first user message; middlewares may extend it in setup()
    system: str = SYSTEM
    tools: list = field(default_factory=lambda: list(TOOLS))
    handlers: dict = field(default_factory=dict)  # tool name -> fn(run, args) -> (text, is_error)
    messages: list = field(default_factory=list)
    usage: Counter = field(default_factory=Counter)
    steps: int = 0
    max_steps: int = 30
    context_tokens: int = 0  # prompt size the API reported for the latest call in this conversation

    def call_model(self, system, messages, tools):
        """Every model call (agent, summarizer, subagent) goes through here so usage is always counted."""
        s = self.model.step(system, messages, tools)
        self.usage.update({k: v for k, v in s.usage.items() if isinstance(v, int)})
        if messages is self.messages:  # side calls (summaries) don't measure the main conversation
            self.context_tokens = sum(s.usage.get(k) or 0 for k in
                                      ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        return s

    def restart(self, prompt):
        """Start a fresh conversation. Never edits history in place, so replayed thinking blocks stay valid."""
        self.messages = [{"role": "user", "content": prompt}]
        self.context_tokens = 0


class Middleware:
    """Hook points, in call order. Override only what you need."""
    tools = ()  # extra tool schemas; handle them by registering run.handlers in setup()

    def setup(self, run): ...
    def before_model(self, run): ...
    def after_tool(self, run, name, args, output): return output
    def on_stop(self, run, text): return False  # True = the middleware queued more work; keep looping


def final_text(content):
    return "\n".join(b.text for b in content if b.type == "text")


def render(messages):
    """Flatten a conversation into text chunks (thinking blocks skipped) for summaries and handoffs."""
    chunks = []
    for m in messages:
        content = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for b in content:
            b = b if isinstance(b, dict) else b.model_dump()
            if b["type"] == "text":
                chunks.append(f"[{m['role']}] {b['text']}")
            elif b["type"] == "tool_use":
                chunks.append(f"[tool call: {b['name']}] {json.dumps(b['input'])}")
            elif b["type"] == "tool_result":
                chunks.append(f"[tool result] {b['content']}")
    return chunks


def run_agent(model, sandbox, instruction, trace, middlewares=(), max_steps=30):
    """Run the loop until the model stops and no middleware asks to continue. Returns {outcome, steps, usage}."""
    run = Run(model, sandbox, trace, instruction, max_steps=max_steps)
    for m in middlewares:
        run.tools += list(m.tools)
        m.setup(run)
    run.restart(run.prompt)
    trace("prompt", system=run.system, prompt=run.prompt, tools=[t["name"] for t in run.tools])
    outcome, text = "max_steps", ""
    while run.steps < max_steps:  # subagent steps are charged here too, so loops can't buy free compute
        for m in middlewares:
            m.before_model(run)
        s = run.call_model(run.system, run.messages, run.tools)
        trace("model", step=run.steps, stop_reason=s.stop_reason, usage=s.usage,
              content=[b.model_dump(mode="json", exclude_none=True) for b in s.content])
        run.steps += 1
        run.messages.append({"role": "assistant", "content": s.content})
        if s.stop_reason == "tool_use":
            results = []
            for b in s.content:
                if b.type == "tool_use":
                    handler = run.handlers.get(b.name)
                    out, is_error = handler(run, b.input) if handler else execute(sandbox, b.name, b.input)
                    for m in middlewares:
                        out = m.after_tool(run, b.name, b.input, out)
                    trace("tool", step=run.steps - 1, id=b.id, name=b.name, input=b.input, output=out,
                          is_error=is_error)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out,
                                    "is_error": is_error})
            run.messages.append({"role": "user", "content": results})
            continue
        text = final_text(s.content)
        if s.stop_reason == "max_tokens":  # a cut-off reply is a harness limit, not the agent deciding it is done
            run.messages.append({"role": "user", "content": TRUNCATED})
            trace("continue", by="truncation")
            continue
        if s.stop_reason == "end_turn":
            # First middleware that queues more work wins, so list order is priority order (verify before Ralph).
            by = next((type(m).__name__ for m in middlewares if m.on_stop(run, text)), None)
            if by:
                trace("continue", by=by)
                continue
        outcome = s.stop_reason  # end_turn, refusal
        break
    return {"outcome": outcome, "steps": run.steps, "usage": dict(run.usage), "final": text}
