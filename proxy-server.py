"""
OpenModel API Proxy - fixes LiteLLM web_search tools parameter bug.
Accepts OpenAI Chat Completions from WorkBuddy, converts to Anthropic
Messages format for OpenModel, fixes malformed tools, and returns
Chat Completions-compatible responses.
"""
import json
import os
import sys
import requests
from flask import Flask, request, Response, stream_with_context

app = Flask(__name__)


@app.before_request
def log_all_requests():
    """Log every incoming request immediately."""
    try:
        entry = {
            "method": request.method,
            "path": request.path,
            "query": request.query_string.decode("utf-8", errors="replace"),
            "host": request.host,
            "headers": dict(request.headers),
        }
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass

OPENMODEL_BASE = "https://api.openmodel.ai"
OPENMODEL_KEY = "om-8xJuP16wmAn3in6LLJ4ZeyZfGFusQr6i2EyjCY"
MESSAGES_PATH = "/v1/messages"
DEBUG_LOG = os.path.join(os.path.dirname(__file__), "proxy-debug.log")


def _log_request(path: str, body: dict):
    """Log the incoming request for debugging."""
    try:
        entry = {
            "path": path,
            "method": request.method,
            "headers": dict(request.headers),
            "body_top": {k: v for k, v in list(body.items())[:15]} if isinstance(body, dict) else str(body)[:500],
        }
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


# ── tool fix ──────────────────────────────────────────────────────
def fix_tools(body: dict) -> dict:
    """Fix web_search tool type: 'custom' → 'web_search_20250305'."""
    if "tools" not in body:
        return body
    for tool in body["tools"]:
        if tool.get("type") == "custom" and tool.get("name") == "web_search":
            tool["type"] = "web_search_20250305"
            if "custom" in tool:
                tool.update(tool.pop("custom"))
            print("[FIX] Repaired web_search tool type", flush=True)
    return body


# ── Chat Completions → Messages conversion ────────────────────────
def _convert_openai_message(msg: dict) -> dict | None:
    """Convert a single OpenAI-format message to Anthropic-format."""
    role = msg.get("role", "user")
    content = msg.get("content")

    # System message → handled separately (top-level system field)
    if role == "system":
        return None  # Will be extracted to top-level system

    # Tool result → user message with tool_result block
    if role == "tool":
        tc_id = msg.get("tool_call_id", "")
        return {
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": tc_id,
                "content": content if content else "",
            }],
        }

    # Assistant with tool_calls → tool_use blocks
    if role == "assistant" and msg.get("tool_calls"):
        blocks = []
        # Restore thinking block if available (needed for Anthropic echo-back)
        reasoning = msg.get("reasoning_content", "")
        if reasoning:
            blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})
        elif content:
            blocks.append({"type": "text", "text": content})
        elif not reasoning:
            # No thinking and no text — add minimal placeholder
            blocks.append({"type": "text", "text": ""})
        if content and reasoning:
            blocks.append({"type": "text", "text": content})
        for tc in msg["tool_calls"]:
            func = tc.get("function", {})
            try:
                args = json.loads(func.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                args = {}
            blocks.append({
                "type": "tool_use",
                "id": tc.get("id", ""),
                "name": func.get("name", ""),
                "input": args,
            })
        return {"role": "assistant", "content": blocks}

    # User or assistant (text only)
    if isinstance(content, str):
        return {"role": role, "content": content}
    elif isinstance(content, list):
        # Convert OpenAI content blocks → Anthropic format
        converted_blocks = []
        for block in content:
            if not isinstance(block, dict):
                converted_blocks.append({"type": "text", "text": str(block)})
            elif block.get("type") == "image_url":
                # OpenAI: {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}
                # Anthropic: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
                iu = block.get("image_url", {})
                url = iu.get("url", "")
                if url.startswith("data:"):
                    # data:image/png;base64,xxxxx
                    header, b64data = url.split(",", 1)
                    media_type = header.split(":")[1].split(";")[0] if ":" in header else "image/png"
                    converted_blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64data,
                        }
                    })
                elif url.startswith("http"):
                    # External URL → convert to base64 (or use URL type)
                    converted_blocks.append({
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": url,
                        }
                    })
            elif block.get("type") == "text":
                converted_blocks.append(block)
            elif block.get("type") == "image":
                # Already Anthropic format
                converted_blocks.append(block)
            else:
                # Unknown type → treat as text
                converted_blocks.append({"type": "text", "text": json.dumps(block)})
        return {"role": role, "content": converted_blocks}
    elif content is None:
        return {"role": role, "content": ""}
    return {"role": role, "content": str(content)}


def chat_to_messages(body: dict) -> dict:
    """Convert an OpenAI Chat Completions body to Anthropic Messages body."""
    out = {}
    # Convert system messages to top-level system field
    system_parts = []
    converted_messages = []
    raw_messages = body.get("messages", [])

    i = 0
    while i < len(raw_messages):
        msg = raw_messages[i]
        if msg.get("role") == "system":
            system_parts.append(msg.get("content", ""))
            i += 1
        elif msg.get("role") == "tool":
            # Merge consecutive tool messages into one user message
            tool_blocks = []
            while i < len(raw_messages) and raw_messages[i].get("role") == "tool":
                tm = raw_messages[i]
                tc_id = tm.get("tool_call_id", "")
                content = tm.get("content", "")
                tool_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": tc_id,
                    "content": content if content else "",
                })
                i += 1
            converted_messages.append({"role": "user", "content": tool_blocks})
        else:
            converted = _convert_openai_message(msg)
            if converted:
                converted_messages.append(converted)
            i += 1

    if system_parts:
        out["system"] = "\n\n".join(system_parts)

    # Post-process: Anthropic doesn't allow consecutive messages with same role.
    # Merge consecutive user messages into one.
    merged = []
    for msg in converted_messages:
        if merged and msg["role"] == "user" and merged[-1]["role"] == "user":
            # Merge content
            prev_content = merged[-1].get("content", "")
            new_content = msg.get("content", "")
            if isinstance(prev_content, list) and isinstance(new_content, list):
                merged[-1]["content"] = prev_content + new_content
            elif isinstance(prev_content, str) and isinstance(new_content, str):
                merged[-1]["content"] = prev_content + "\n\n" + new_content
            elif isinstance(prev_content, list):
                merged[-1]["content"] = prev_content + [{"type": "text", "text": str(new_content)}]
            else:
                merged[-1]["content"] = str(prev_content) + "\n\n" + str(new_content)
        else:
            merged.append(msg)
    out["messages"] = merged

    # Copy common fields
    for key in ("model", "max_tokens", "temperature",
                "top_p", "stream", "stop_sequences"):
        if key in body:
            out[key] = body[key]

    # Disable thinking mode to avoid echo-back issues
    out["thinking"] = {"type": "disabled"}

    # Convert tools
    if "tools" in body:
        converted = []
        for t in body["tools"]:
            if t.get("type") == "function" and "function" in t:
                func = dict(t["function"])
                if "parameters" in func:
                    params = func.pop("parameters")
                    if params is None:
                        params = {"type": "object"}
                    func["input_schema"] = params
                else:
                    func["input_schema"] = {"type": "object"}
                converted.append(func)
            else:
                if "parameters" in t:
                    params = t.pop("parameters")
                    if params is None:
                        params = {"type": "object"}
                    t["input_schema"] = params
                converted.append(t)
        out["tools"] = converted

    # Convert tool_choice
    if "tool_choice" in body:
        tc = body["tool_choice"]
        if tc == "auto":
            out["tool_choice"] = {"type": "auto"}
        elif tc in ("required", "any"):
            out["tool_choice"] = {"type": "any"}
        elif tc == "none":
            out["tool_choice"] = {"type": "none"}
        elif isinstance(tc, dict) and tc.get("type") == "function":
            out["tool_choice"] = {"type": "tool", "name": tc["function"]["name"]}
        else:
            out["tool_choice"] = tc

    return out


# ── Messages → Chat Completions response ──────────────────────────
def _convert_content_blocks(content: list) -> tuple:
    """Extract text, tool_calls, and thinking from Anthropic content blocks."""
    text_parts = []
    tool_calls = []
    thinking_parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type", "")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "tool_use":
            tool_calls.append({
                "id": block.get("id", ""),
                "type": "function",
                "function": {
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                },
            })
        elif btype == "thinking":
            thinking_parts.append(block.get("thinking", ""))
    text = "".join(text_parts)
    thinking = "".join(thinking_parts)
    return text, tool_calls, thinking


def _stop_to_finish(stop_reason: str) -> str:
    mapping = {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
    }
    return mapping.get(stop_reason, "stop")


def messages_resp_to_chat(body: dict) -> dict:
    """Convert non-streaming Messages response to Chat Completions."""
    content_blocks = body.get("content", [])
    text, tool_calls, thinking = _convert_content_blocks(content_blocks)
    usage = body.get("usage", {})
    message = {"role": "assistant"}
    if text and not tool_calls:
        message["content"] = text
    elif text and tool_calls:
        message["content"] = text
        message["tool_calls"] = tool_calls
    elif tool_calls:
        message["content"] = None
        message["tool_calls"] = tool_calls
    else:
        message["content"] = ""
    # Preserve thinking for echo-back in subsequent requests
    if thinking:
        message["reasoning_content"] = thinking
    return {
        "id": body.get("id", ""),
        "object": "chat.completion",
        "model": body.get("model", ""),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": _stop_to_finish(body.get("stop_reason", "")),
        }],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
        },
    }


# ── Streaming SSE conversion ──────────────────────────────────────
def convert_sse_stream(upstream_response):
    """Generator that converts Messages SSE stream to Chat Completions SSE."""
    msg_id = ""
    model = ""
    # Tool use tracking
    tool_use_blocks = {}  # index → {"id": ..., "name": ...}

    buffer = b""
    for chunk in upstream_response.iter_content(chunk_size=None):
        if not chunk:
            continue
        buffer += chunk
        while b"\n\n" in buffer:
            raw_event, buffer = buffer.split(b"\n\n", 1)
            event_text = raw_event.decode("utf-8", errors="replace")
            lines = event_text.split("\n")

            data_line = None
            event_name = None
            for line in lines:
                if line.startswith("event: "):
                    event_name = line[7:].strip()
                elif line.startswith("data: "):
                    data_line = line[6:]

            if data_line is None:
                continue

            try:
                data = json.loads(data_line)
            except json.JSONDecodeError:
                continue

            event_type = data.get("type", event_name or "")

            if event_type == "message_start":
                msg_info = data.get("message", {})
                msg_id = msg_info.get("id", msg_id)
                model = msg_info.get("model", model)
                tool_use_blocks = {}
                continue

            elif event_type == "ping":
                continue

            elif event_type == "content_block_start":
                cb = data.get("content_block", {})
                idx = data.get("index", -1)
                if cb.get("type") == "tool_use":
                    tool_use_blocks[idx] = {
                        "id": cb.get("id", ""),
                        "name": cb.get("name", ""),
                        "json": "",
                    }
                continue

            elif event_type == "content_block_delta":
                delta = data.get("delta", {})
                idx = data.get("index", -1)
                if delta.get("type") == "text_delta" or delta.get("type") == "text":
                    text = delta.get("text", "")
                    yield f"data: {json.dumps({'id': msg_id, 'object': 'chat.completion.chunk', 'model': model, 'choices': [{'index': 0, 'delta': {'content': text}}]}, ensure_ascii=False)}\n\n".encode()
                elif delta.get("type") == "thinking_delta":
                    thinking = delta.get("thinking", "")
                    yield f"data: {json.dumps({'id': msg_id, 'object': 'chat.completion.chunk', 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': thinking}}]}, ensure_ascii=False)}\n\n".encode()
                elif delta.get("type") == "input_json_delta":
                    partial = delta.get("partial_json", "")
                    if idx in tool_use_blocks:
                        tu = tool_use_blocks[idx]
                        if not tu["json"]:
                            # First chunk — emit tool name + id
                            yield f"data: {json.dumps({'id': msg_id, 'object': 'chat.completion.chunk', 'model': model, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': idx, 'id': tu['id'], 'type': 'function', 'function': {'name': tu['name'], 'arguments': ''}}]}}]}, ensure_ascii=False)}\n\n".encode()
                        tu["json"] += partial
                        yield f"data: {json.dumps({'id': msg_id, 'object': 'chat.completion.chunk', 'model': model, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': idx, 'function': {'arguments': partial}}]}}]}, ensure_ascii=False)}\n\n".encode()

            elif event_type == "content_block_stop":
                pass

            elif event_type == "message_delta":
                stop = data.get("delta", {}).get("stop_reason", "")
                usage = data.get("usage", {})
                u = {
                    "prompt_tokens": usage.get("input_tokens", 0),
                    "completion_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                }
                yield f"data: {json.dumps({'id': msg_id, 'object': 'chat.completion.chunk', 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': _stop_to_finish(stop)}], 'usage': u}, ensure_ascii=False)}\n\n".encode()

            elif event_type == "message_stop":
                yield b"data: [DONE]\n\n"
                break


# ── Routes ────────────────────────────────────────────────────────
@app.route("/", defaults={"path": ""}, methods=["POST", "GET", "PUT", "DELETE", "PATCH", "OPTIONS"])
@app.route("/<path:path>", methods=["POST", "GET", "PUT", "DELETE", "PATCH", "OPTIONS"])
def proxy(path: str):
    try:
        return _proxy_inner(path)
    except Exception as e:
        import traceback
        _log_request(path + " [PROXY CRASH]", {"error": str(e), "traceback": traceback.format_exc()[:2000]})
        return Response(
            json.dumps({"error": str(e), "type": "proxy_internal_error"}),
            status=500,
            content_type="application/json",
        )


def _proxy_inner(path: str):
    if request.method == "OPTIONS":
        return Response(status=200)
    if request.method == "GET":
        # Proxy GET requests (e.g., /v1/models) to OpenModel
        if path and path != "/":
            target_url = f"{OPENMODEL_BASE}/{path}"
            try:
                headers = {"x-api-key": OPENMODEL_KEY}
                upstream = requests.get(target_url, headers=headers, timeout=30)
                return Response(
                    upstream.content,
                    status=upstream.status_code,
                    content_type=upstream.headers.get("content-type", "text/plain"),
                )
            except Exception:
                return Response("OK", status=200)
        return Response("OK", status=200)

    # Detect format
    is_chat = "chat/completions" in path

    # Build target URL — always use OpenModel Messages API
    target_url = f"{OPENMODEL_BASE}{MESSAGES_PATH}"

    # Prepare headers
    headers = {
        "x-api-key": OPENMODEL_KEY,
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
    }

    # Parse body
    body = request.get_data()
    body_dict = None
    is_stream = False
    if body:
        try:
            body_dict = json.loads(body)
            is_stream = body_dict.get("stream", False)
        except json.JSONDecodeError:
            pass

    if body_dict:
        _log_request(path, body_dict)
        if is_chat:
            # Convert Chat Completions → Messages
            body_dict = chat_to_messages(body_dict)
        # Fix tools in the final Messages body
        body_dict = fix_tools(body_dict)
        body = json.dumps(body_dict).encode("utf-8")

    # Forward
    upstream = requests.request(
        method="POST",
        url=target_url,
        headers=headers,
        data=body,
        stream=True,
        timeout=300,
    )

    # Log upstream errors
    if upstream.status_code >= 400:
        try:
            err_text = getattr(upstream, 'text', '')[:2000]
        except Exception:
            err_text = "unable to read error"
        _log_request(path + f" [UPSTREAM {upstream.status_code}]", {"error": err_text})

    if is_chat and is_stream:
        # Streaming: convert SSE
        resp_headers = {
            "content-type": "text/event-stream",
            "cache-control": "no-cache",
            "connection": "keep-alive",
        }
        return Response(
            stream_with_context(convert_sse_stream(upstream)),
            status=upstream.status_code,
            headers=resp_headers,
        )
    elif is_chat and not is_stream:
        # Non-streaming: convert response
        full_body = b""
        for chunk in upstream.iter_content(chunk_size=None):
            if chunk:
                full_body += chunk
        try:
            msg_resp = json.loads(full_body)
            chat_resp = messages_resp_to_chat(msg_resp)
            return Response(
                json.dumps(chat_resp, ensure_ascii=False),
                status=upstream.status_code,
                content_type="application/json",
            )
        except Exception:
            return Response(full_body, status=upstream.status_code,
                          content_type="application/json")
    else:
        # Direct Messages passthrough (original behavior)
        def generate():
            for chunk in upstream.iter_content(chunk_size=None):
                if chunk:
                    yield chunk
        resp_headers = {}
        skip = {"host", "content-length", "transfer-encoding", "connection"}
        for k, v in upstream.headers.items():
            if k.lower() not in skip:
                resp_headers[k] = v
        return Response(
            stream_with_context(generate()),
            status=upstream.status_code,
            headers=resp_headers,
        )


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    print(f"OpenModel Proxy starting on port {port}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
