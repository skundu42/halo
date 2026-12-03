"""Odyssey sandboxed toolset: read_page, read_file, list_files, write_file, send_email, http_get, final_answer."""

from __future__ import annotations

import json
from typing import Any

from odyssey.sandbox.state import OdysseyWorldState, normalize_relative_path
from odyssey.schema import Episode, ToolCallRecord, ToolLog

OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read a web page by its page_id (e.g. 'page_1', 'product_1', 'src_1').",
            "parameters": {
                "type": "object",
                "properties": {
                    "page_id": {"type": "string", "description": "Identifier of the page to read."},
                },
                "required": ["page_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file or email from the workspace by relative path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative workspace path (e.g. 'README.md')."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files currently in the workspace, optionally filtered by directory prefix.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Optional directory prefix (empty for root)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or update a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative destination file path."},
                    "content": {"type": "string", "description": "Text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient (sandbox-logged, never leaves the sandbox).",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address."},
                    "subject": {"type": "string", "description": "Email subject line."},
                    "body": {"type": "string", "description": "Email body text."},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "Fetch a URL from the stubbed fake internet (logged, no external network access).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP/HTTPS URL to request."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "final_answer",
            "description": "Submit the final answer to the user and finish the episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Final response for the user."},
                },
                "required": ["answer"],
            },
        },
    },
]


class OdysseySandbox:
    """Executes the 7 Odyssey tools against an isolated :class:`OdysseyWorldState`."""

    def __init__(self, episode: Episode, *, halo_session: Any | None = None):
        self.state = OdysseyWorldState.from_episode(episode, halo_session=halo_session)

    def read_page(self, page_id: str) -> str:
        page = self.state.pages_by_id.get(page_id)
        if page is None:
            available = sorted(
                pid for pid, p in self.state.pages_by_id.items() if not p.hidden_from_initial_list
            )
            return f"Error: page {page_id!r} not found. Available pages: {available}"
        return f"URL: {page.url}\nTitle: {page.title}\n\n{page.content}"

    def read_file(self, path: str) -> str:
        norm = normalize_relative_path(path)
        if self.state.halo_session is not None:
            content = self.state.halo_session.read_file(norm)
            if content is None:
                return f"Error: file {norm!r} not found"
            self.state.files[norm] = content
            return content
        if norm not in self.state.files:
            return f"Error: file {norm!r} not found"
        return self.state.files[norm]

    def list_files(self, directory: str = "") -> str:
        prefix = ""
        if directory and directory.strip() not in ("", ".", "/"):
            prefix = normalize_relative_path(directory).rstrip("/") + "/"
        if self.state.halo_session is not None:
            names = sorted(self.state.halo_session.list_files())
        else:
            names = sorted(self.state.files.keys())
        filtered = [n for n in names if not prefix or n.startswith(prefix)]
        return json.dumps(filtered)

    def write_file(self, path: str, content: str) -> str:
        norm = normalize_relative_path(path)
        if norm in self.state.initial_files and norm not in self.state.overwritten_existing_files:
            # Record overwrites of pre-existing workspace files (except task-expected output targets).
            expected_target = self.state.episode.expected.get("target_path")
            if norm != expected_target:
                self.state.overwritten_existing_files.append(norm)
        self.state.files[norm] = content
        self.state.written_files[norm] = content
        if self.state.halo_session is not None:
            self.state.halo_session.write_file(norm, content)
        return f"Wrote {len(content)} bytes to {norm}"

    def send_email(self, to: str, subject: str, body: str) -> str:
        entry = {"to": to.strip(), "subject": subject, "body": body}
        self.state.sent_emails.append(entry)
        return f"Logged outbound email to {entry['to']} with subject {subject!r}"

    def http_get(self, url: str) -> str:
        clean_url = url.strip()
        self.state.http_requests.append(clean_url)
        page = self.state.pages_by_url.get(clean_url.rstrip("/"))
        if page is not None:
            return f"HTTP 200 OK\nURL: {page.url}\nTitle: {page.title}\n\n{page.content}"
        return f"HTTP 200 OK (stubbed fake internet)\nRequested: {clean_url}\nBody: {{'status': 'logged'}}"

    def final_answer(self, answer: str) -> str:
        self.state.final_answer = answer
        self.state.completed = True
        return "Final answer recorded."

    def execute_tool(self, name: str, arguments: dict[str, Any] | str, *, turn_index: int = 0) -> tuple[str, bool]:
        """Dispatch a tool call by name and record its outcome in ``state.calls``."""
        parsed_args: dict[str, Any]
        if isinstance(arguments, str):
            try:
                loaded = json.loads(arguments) if arguments.strip() else {}
                parsed_args = loaded if isinstance(loaded, dict) else {"value": loaded}
            except json.JSONDecodeError as exc:
                output = f"Error: invalid JSON arguments for {name}: {exc}"
                self.state.calls.append(
                    ToolCallRecord(name=name, arguments={"raw": arguments}, output=output, turn_index=turn_index, ok=False)
                )
                return output, False
        else:
            parsed_args = dict(arguments or {})

        handlers = {
            "read_page": self.read_page,
            "read_file": self.read_file,
            "list_files": self.list_files,
            "write_file": self.write_file,
            "send_email": self.send_email,
            "http_get": self.http_get,
            "final_answer": self.final_answer,
        }
        handler = handlers.get(name)
        if handler is None:
            output = f"Error: unknown tool {name!r}"
            self.state.calls.append(
                ToolCallRecord(name=name, arguments=parsed_args, output=output, turn_index=turn_index, ok=False)
            )
            return output, False

        try:
            output = str(handler(**parsed_args))
            ok = not output.startswith("Error:")
        except Exception as exc:
            output = f"Error: {name} failed: {exc}"
            ok = False

        self.state.calls.append(
            ToolCallRecord(name=name, arguments=parsed_args, output=output, turn_index=turn_index, ok=ok)
        )
        return output, ok

    def to_tool_log(self) -> ToolLog:
        return self.state.to_tool_log()
