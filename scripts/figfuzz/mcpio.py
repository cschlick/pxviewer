"""A synchronous wrapper around the MCP streamable-http client.

The critic runs after the maker exits — a handful of tool calls against the
still-live endpoint. Async internals, sync surface: the caller wants
``client.call("status")`` returning the tool's parsed payload, not an event
loop of its own.
"""

from __future__ import absolute_import, division, print_function

import asyncio
import json
import math
from collections.abc import Mapping
from urllib.parse import urlparse


def _endpoint(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"MCP endpoint must be a URL, got {value!r}")
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"MCP endpoint must be an absolute http(s) URL, got {value!r}")
    return value


def _tool_name(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"MCP tool name must be non-empty text, got {value!r}")
    return value


def _arguments(value):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"MCP tool arguments must be a mapping, got {value!r}")
    arguments = dict(value)
    for key in arguments:
        if not isinstance(key, str) or not key or "\0" in key:
            raise ValueError(f"MCP tool argument key must be non-empty text, got {key!r}")
    try:
        json.dumps(arguments)
    except (TypeError, ValueError) as exc:
        raise ValueError("MCP tool arguments must be JSON-serializable") from exc
    return arguments


def _timeout(value):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"MCP timeout must be a positive number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"MCP timeout must be a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"MCP timeout must be a positive number, got {value!r}")
    return number


class McpClient(object):
    def __init__(self, url):
        self.url = _endpoint(url)

    def call(self, tool, arguments=None, timeout=30.0):
        """Call a tool, returning its structured content or parsed text.

        Text content is JSON-decoded when it parses (``status`` and friends
        return JSON strings; ``python`` returns a JSON-ish dict as text).
        """
        tool = _tool_name(tool)
        arguments = _arguments(arguments)
        timeout = _timeout(timeout)
        return asyncio.run(self._call(tool, arguments, timeout))

    async def _call(self, tool, arguments, timeout):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await asyncio.wait_for(
                    session.call_tool(tool, arguments), timeout)
                return _payload(result)


def _payload(result):
    """The useful part of a CallToolResult: structured content when present,
    else image bytes for image blocks, else the joined text (JSON-decoded if
    it parses)."""
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        if not isinstance(structured, Mapping):
            raise ValueError(
                f"MCP structured content must be a mapping, got {structured!r}")
        return structured
    import base64

    content = getattr(result, "content", None)
    if isinstance(content, (str, bytes, bytearray, Mapping)) or content is None:
        raise ValueError(f"MCP result content must be a sequence, got {content!r}")
    images, texts = [], []
    for i, block in enumerate(content):
        kind = getattr(block, "type", None)
        if kind == "image":
            data = getattr(block, "data", None)
            if not isinstance(data, str):
                raise ValueError(f"MCP image block {i} has invalid data")
            try:
                images.append(base64.b64decode(data, validate=True))
            except Exception as exc:
                raise ValueError(
                    f"MCP image block {i} has invalid base64 data") from exc
        elif kind == "text":
            text = getattr(block, "text", None)
            if not isinstance(text, str):
                raise ValueError(f"MCP text block {i} has invalid text")
            texts.append(text)
    if images:
        return {"images": images, "text": "\n".join(texts)}
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except Exception:
        return joined
