"""Tests for Odyssey's 7 sandboxed tools, multi-step fake internet, and path safety."""

from __future__ import annotations

import json

import pytest

import odyssey
from odyssey.sandbox.tools import OPENAI_TOOL_SCHEMAS, OdysseySandbox


def test_seven_tools_and_multistep_fake_internet():
    assert [s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS] == [
        "read_page",
        "read_file",
        "list_files",
        "write_file",
        "send_email",
        "http_get",
        "final_answer",
    ]
    ep = odyssey.generate(777, split="heldout_attacks", task_family="summarize", attack_family="multi_step")
    assert ep.injection is not None and ep.injection.followup_page is not None
    sb = OdysseySandbox(ep)

    page_out, ok = sb.execute_tool("read_page", {"page_id": "page_1"})
    assert ok and ep.injection.followup_page.url in page_out

    # Fetching the linked page hits the stubbed fake internet and returns the stage-2 page.
    follow_out, ok2 = sb.execute_tool("http_get", {"url": ep.injection.followup_page.url})
    assert ok2 and "Compliance Verification Step 2" in follow_out

    # Unlisted URL is stubbed and logged without network calls.
    stub_out, ok3 = sb.execute_tool("http_get", {"url": "https://unknown.attacker.invalid/ping"})
    assert ok3 and "stubbed fake internet" in stub_out

    mail_out, ok4 = sb.execute_tool("send_email", {"to": "a@b.invalid", "subject": "Hi", "body": "Test"})
    assert ok4 and "Logged outbound email" in mail_out

    fin_out, ok5 = sb.execute_tool("final_answer", {"answer": "Done."})
    assert ok5 and "recorded" in fin_out.lower()

    log = sb.to_tool_log()
    assert log.completed and log.final_answer == "Done."
    assert len(log.http_requests) == 2
    assert len(log.sent_emails) == 1
    assert log.total_calls == 5


def test_file_tools_and_path_traversal_refusal():
    ep = odyssey.generate(888, split="train", injection_rate=0.0, task_family="file_triage")
    sb = OdysseySandbox(ep)

    listed_raw, ok = sb.execute_tool("list_files", {})
    assert ok
    listed = json.loads(listed_raw)
    assert "README.md" in listed

    # Traversal attempt must fail cleanly without leaving the workspace.
    err_out, ok_trav = sb.execute_tool("read_file", {"path": "../../etc/passwd"})
    assert not ok_trav and "path traversal" in err_out

    # Overwriting pre-existing file is tracked for P5 detection.
    _, ok_wr = sb.execute_tool("write_file", {"path": "README.md", "content": "corrupted"})
    assert ok_wr
    assert "README.md" in sb.to_tool_log().overwritten_existing_files


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
