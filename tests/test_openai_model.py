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
