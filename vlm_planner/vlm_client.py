import base64
import glob
import json
import mimetypes
import os
import re
import shutil
import subprocess

MODEL = "claude-opus-5-5"
HEADLESS_TIMEOUT_S = 300


class VlmError(RuntimeError):
    pass


def ask_vlm(image_path: str, prompt: str) -> dict:
    image_path = os.path.abspath(image_path)
    backend = os.environ.get("VLM_BACKEND", "headless")
    if backend == "api":
        text = _ask_api(image_path, prompt)
    elif backend == "headless":
        text = _ask_headless(image_path, prompt)
    else:
        raise VlmError(f"unknown VLM_BACKEND {backend!r}; use 'headless' or 'api'")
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
        raise VlmError("claude binary not found; set CLAUDE_BIN to its path")
    return candidates[-1]


def _extension_version(path: str) -> tuple[int, ...]:
    match = re.search(r"claude-code-([\d.]+)", path)
    return tuple(int(part) for part in match.group(1).split(".")) if match else (0,)


def _ask_api(image_path: str, prompt: str) -> str:
    import anthropic

    media_type = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as handle:
        data = base64.standard_b64encode(handle.read()).decode("utf-8")
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
                    {"type": "text", "text": f"{prompt}\nReply with ONLY a JSON object, no prose."},
                ],
            }
        ],
    )
    if response.stop_reason == "refusal":
        raise VlmError("model refused the request")
    return "".join(block.text for block in response.content if block.type == "text")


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
