import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from anthropic.types import TextBlock, ToolUseBlock

from hlab.core.agent import OpenAIModel
from hlab.core.tools import TOOLS


def test_history_round_trips_to_openai_format():
    history = [{"role": "user", "content": "fix it"},
               {"role": "assistant", "content": [TextBlock(type="text", text="looking"),
                                                 ToolUseBlock(type="tool_use", id="c1", name="bash", input={"command": "ls"})]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "a.py", "is_error": False}]}]
    msgs, fns = OpenAIModel.to_openai("sys", history, TOOLS)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "bash", "arguments": '{"command": "ls"}'}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "a.py"}
    assert {f["function"]["name"] for f in fns} == {"bash", "read_file", "write_file"}
    assert OpenAIModel.to_openai("", [{"role": "user", "content": "x"}], [])[1] == []


def test_response_maps_to_steps_and_bad_json_args_become_a_tool_error():
    call = lambda args: {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "", "function": {"name": "bash", "arguments": args}}]}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    s = OpenAIModel.from_openai(call('{"command": "ls"}'), 4)
    assert s.stop_reason == "tool_use" and s.content[0].input == {"command": "ls"} and s.content[0].id == "call_4_0"
    assert s.usage == {"input_tokens": 7, "output_tokens": 3}
    assert OpenAIModel.from_openai(call("{not json"), 4).content[0].input == {}
    done = OpenAIModel.from_openai({"choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}, 0)
    assert done.stop_reason == "end_turn" and done.content[0].text == "done"


def test_retries_rate_limits_then_succeeds(monkeypatch):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            ok = len(seen) > 1
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}).encode()
            self.send_response(200 if ok else 429)
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(body if ok else b"slow down")

        def log_message(self, *a): ...

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    m = OpenAIModel("some/model", base_url=f"http://127.0.0.1:{srv.server_port}")
    s = m.step("sys", [{"role": "user", "content": "x"}], [])
    srv.shutdown()
    assert s.content[0].text == "hi" and len(seen) == 2
    assert seen[0][0] == "Bearer k" and seen[0][1]["model"] == "some/model" and "tools" not in seen[0][1]


def test_truncated_reply_is_nudged_to_continue_not_ended():
    from hlab.core.agent import TRUNCATED, Step, run_agent

    class Fake:
        name = "fake"
        replies = [Step([TextBlock(type="text", text="cat > big <<EOF ...")], "max_tokens"),
                   Step([TextBlock(type="text", text="done")], "end_turn")]

        def step(self, system, messages, tools):
            return self.replies.pop(0)

    events = []
    r = run_agent(Fake(), None, "task", lambda e, **kw: events.append((e, kw)))
    assert r["outcome"] == "end_turn" and r["steps"] == 2
    assert ("continue", {"by": "truncation"}) in events


def test_backoff_is_capped_jittered_and_honours_retry_after():
    m = OpenAIModel("x", max_backoff=300)
    waits = [m.backoff(a) for a in range(13) for _ in range(20)]
    assert max(waits) <= 450 and min(waits) >= 0.5  # cap x jitter upper bound, 2**0 x jitter lower bound
    assert len({round(w, 6) for w in waits[:20]}) > 1  # jittered
    assert m.backoff(3, "7") == 7 and m.backoff(3, "9999") == 300


def test_rate_limiter_spaces_calls_across_threads_and_429_pauses_everyone():
    import time

    from hlab.core.agent import RateLimiter
    lim = RateLimiter(rpm=600)  # one call per 0.1 s
    stamps = []
    t0 = time.monotonic()
    workers = [threading.Thread(target=lambda: [lim.acquire() or stamps.append(time.monotonic()) for _ in range(3)])
               for _ in range(3)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stamps.sort()
    assert len(stamps) == 9 and stamps[-1] - t0 >= 0.75  # 9 calls, 8 gaps of 0.1 s, whatever the thread count
    assert min(b - a for a, b in zip(stamps, stamps[1:])) > 0.08
    lim.penalize(0.3)
    t1 = time.monotonic()
    lim.acquire()
    assert time.monotonic() - t1 >= 0.28  # a 429 seen by one worker delays the next call of any worker
