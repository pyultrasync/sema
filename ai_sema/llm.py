"""Pluggable sentiment backend selected by env var SEMA_LLM_BACKEND.

The 'off' default returns 0.0 with no external call. All subprocess/network
I/O funnels through one private boundary (_invoke_provider) that is mocked in
tests — mirroring the _parse_feed boundary pattern in ai_sema/news.py.
"""

from __future__ import annotations

import os
import re

BACKEND_ENV_VAR = "SEMA_LLM_BACKEND"
_VALID_BACKENDS = {"off", "cli", "bedrock"}
DEFAULT_CLI_BIN = "claude"
DEFAULT_CLI_TIMEOUT = 60


def _get_backend() -> str:
    value = os.environ.get(BACKEND_ENV_VAR, "off").strip().lower()
    return value if value in _VALID_BACKENDS else "off"


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _parse_score(raw: str) -> float:
    try:
        try:
            return _clamp(float(raw.strip()))
        except (TypeError, ValueError):
            match = re.search(r"-?\d+(?:\.\d+)?", raw or "")
            if match:
                return _clamp(float(match.group()))
            return 0.0
    except Exception:
        return 0.0


def _invoke_provider(backend: str, text: str) -> str:
    if backend == "cli":
        import subprocess

        prompt = (
            f"Analyze the sentiment of the following text and reply with ONLY a single "
            f"float number between -1.0 (most negative) and 1.0 (most positive):\n\n{text}"
        )
        program = os.environ.get("SEMA_LLM_CLI_BIN", "")
        timeout = os.environ.get("SEMA_LLM_CLI_TIMEOUT", "")
        result = subprocess.run(
            [program if program.strip() else DEFAULT_CLI_BIN, "-p", prompt],
            capture_output=True,
            text=True,
            timeout=int(timeout) if timeout.strip() else DEFAULT_CLI_TIMEOUT,
        )
        return result.stdout
    elif backend == "bedrock":
        import boto3
        import json

        client = boto3.client(
            "bedrock-runtime",
            region_name=os.environ.get("SEMA_BEDROCK_REGION") or os.environ.get("AWS_REGION"),
        )
        prompt = (
            f"Analyze the sentiment of the following text and reply with ONLY a single "
            f"float number between -1.0 (most negative) and 1.0 (most positive):\n\n{text}"
        )
        body = json.dumps({"prompt": prompt})
        response = client.invoke_model(
            modelId=os.environ.get("SEMA_BEDROCK_MODEL_ID"),
            body=body,
        )
        response_body = json.loads(response["body"].read())
        # Extract text from common Bedrock response shapes
        if isinstance(response_body, dict):
            return (
                response_body.get("completion")
                or response_body.get("text")
                or response_body.get("content", [{}])[0].get("text", "")
                or str(response_body)
            )
        return str(response_body)
    else:
        return ""


def score_text(text: str) -> float:
    backend = _get_backend()
    if backend == "off":
        return 0.0
    try:
        raw = _invoke_provider(backend, text)
        return _parse_score(raw)
    except Exception:
        return 0.0
