"""The reporting instructions must name the real directory and the real
command.

These are SUBSTRING checks over README.md and documentation/server.md, not
assertions against live code: they catch a section being deleted or renamed,
and nothing else. `tests/test_docs_ports.py` is the stronger kind -- it imports
the config value and compares it to the prose -- and nothing here does that.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_readme_has_a_reporting_section():
    text = (REPO / "README.md").read_text()
    assert "Reporting a problem" in text
    assert "logs/run-" in text
    assert "python -m vaayu.server.diagnose" in text
    assert "redact" in text.lower()


def test_server_doc_documents_the_new_artifacts():
    text = (REPO / "documentation" / "server.md").read_text()
    assert "requests.jsonl" in text
    assert "gb_tok" in text
    assert "python -m vaayu.server.diagnose" in text


def test_server_doc_says_gb_tok_is_nvme_bytes():
    """The whole point of the field. A reader who takes it for materialised
    bytes will re-derive disk traffic by hand, which is the habit this
    replaces."""
    text = (REPO / "documentation" / "server.md").read_text()
    i = text.index("gb_tok")
    window = text[i - 400:i + 400]
    assert "NVMe" in window or "disk" in window


def test_server_doc_says_what_changed_in_the_log_and_the_telemetry_file():
    """Three things a reader of server.log, or of the working directory, would
    otherwise misread: `rss=` is sampled, the host-memory hygiene runs after
    the response and logs how long it took, and `vaayu_telemetry.json` is no
    longer written."""
    text = (REPO / "documentation" / "server.md").read_text()
    assert "deferred hygiene" in text
    i = text.index("`rss=`")
    assert "32nd" in text[i:i + 400]
    j = text.index("vaayu_telemetry.json")
    assert "dump_json" in text[j:j + 700]


def test_readme_says_requests_jsonl_is_not_filtered_either():
    """It already said this about `server.log`. `requests.jsonl` writes raw,
    and its `error` block embeds a full traceback whose frames name absolute
    paths -- the on-device gate used to assert the opposite."""
    text = (REPO / "README.md").read_text()
    window = text[text.index("What is redacted"):][:1000]
    assert "requests.jsonl" in window
    assert "traceback" in window


def test_server_doc_run_directory_table_lists_arrivals_jsonl():
    """The page that tells a user what they are mailing must name every file a
    run writes. `documentation/log_reference.md` already documents
    `arrivals.jsonl`; this table did not, so the two user-facing pages
    disagreed about the contents of the folder being zipped up.

    A table ROW, not a mention anywhere on the page: a reader checking what is
    in the directory reads the table.
    """
    text = (REPO / "documentation" / "server.md").read_text()
    assert "| `arrivals.jsonl` |" in text
