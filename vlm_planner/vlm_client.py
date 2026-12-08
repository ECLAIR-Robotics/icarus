"""Claude Vision VLM client for top-down SLAM map waypoint planning.

Supports:
- Anthropic Messages API (`VLM_BACKEND=api`, or automatically selected when `ANTHROPIC_API_KEY`
  is set or `api_key` is passed). Uses the `anthropic` SDK if installed, otherwise falls back
  to standard-library `urllib.request` so no extra dependency is required on the robot.
- Claude Code CLI (`VLM_BACKEND=headless`) for local headless runs without an API key.
"""

from __future__ import annotations

import base64
import glob
import json
import mimetypes
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request

DEFAULT_MODEL = "claude-sonnet-4-20250514"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
HEADLESS_TIMEOUT_S = 300


class VlmError(RuntimeError):
    pass


def ask_vlm(
    image_path: str | None,
    prompt: str,
    *,
    image_bytes: bytes | None = None,
    media_type: str = "image/png",
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Query Claude Vision with a top-down map image + prompt and return parsed JSON."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    backend = os.environ.get("VLM_BACKEND", "api" if key else "headless")
    chosen_model = model or os.environ.get("VLM_MODEL", DEFAULT_MODEL)

    if backend == "api":
        if not key:
            raise VlmError("ANTHROPIC_API_KEY is not set (required for VLM_BACKEND=api)")
        if image_bytes is None:
            if not image_path:
                raise VlmError("image_path or image_bytes is required")
            media_type = mimetypes.guess_type(image_path)[0] or media_type
            with open(os.path.abspath(image_path), "rb") as handle:
                image_bytes = handle.read()
        text = _ask_api(image_bytes, media_type, prompt, api_key=key, model=chosen_model)
    elif backend == "headless":
        if not image_path:
            raise VlmError("VLM_BACKEND=headless requires an image_path on disk")
        text = _ask_headless(os.path.abspath(image_path), prompt)
    else:
        raise VlmError(f"unknown VLM_BACKEND {backend!r}; use 'api' or 'headless'")
    return _parse_json(text)


def _ask_headless(image_path: str, prompt: str) -> str:
    full_prompt = f"Read the image at {image_path}.\n{prompt}\nReply with ONLY a JSON object, no prose."
    command = [_claude_binary(), "-p", full_prompt, "--allowedTools", "Read", "--output-format", "text"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=HEADLESS_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise VlmError(f"claude timed out after {HEADLESS_TIMEOUT_S}s") from error
    if result.returncode != 0:
        raise VlmError(f"claude exited {result.returncode}: {result.stderr.strip()[:500]}")
    return result.stdout


def _claude_binary() -> str:
    explicit = os.environ.get("CLAUDE_BIN")
    if explicit:
        return explicit
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    pattern = os.path.expanduser("~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")
    candidates = sorted(glob.glob(pattern), key=_extension_version)
    if not candidates:
        raise VlmError("claude binary not found; set CLAUDE_BIN or ANTHROPIC_API_KEY")
    return candidates[-1]


def _extension_version(path: str) -> tuple[int, ...]:
    match = re.search(r"claude-code-([\d.]+)", path)
    return tuple(int(part) for part in match.group(1).split(".")) if match else (0,)


def _ask_api(image_bytes: bytes, media_type: str, prompt: str, *, api_key: str, model: str) -> str:
    b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                {"type": "text", "text": f"{prompt}\nReply with ONLY a valid JSON object, no markdown fences or prose."},
            ],
        }
    ]
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(model=model, max_tokens=2048, messages=messages)
        if response.stop_reason == "refusal":
            raise VlmError("model refused the request")
        return "".join(block.text for block in response.content if block.type == "text")
    except ImportError:
        payload = json.dumps({"model": model, "max_tokens": 2048, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(
            ANTHROPIC_API_URL,
            data=payload,
            headers={
                "content-type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:400]
            raise VlmError(f"Anthropic API HTTP {err.code}: {detail}") from err
        except urllib.error.URLError as err:
            raise VlmError(f"Anthropic API connection error: {err}") from err
        if body.get("stop_reason") == "refusal":
            raise VlmError("model refused the request")
        return "".join(block.get("text", "") for block in body.get("content", []) if block.get("type") == "text")


def _parse_json(text: str) -> dict:
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        raise VlmError(f"no JSON object in reply: {text[:300]!r}")
    try:
        return json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as error:
        raise VlmError(f"invalid JSON in reply: {error}") from error
