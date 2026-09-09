"""Keep published examples in sync with the documentation sources."""

import runpy
from html import escape
from pathlib import Path

audit = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "check_docs.py")
)["audit"]


def write_page(root, source, rendered, suffix=""):
    (root / "website").mkdir()
    (root / "docs").mkdir()
    (root / "website" / "index.qmd").write_text(f"```{{python}}\n{source}\n```\n")
    (root / "docs" / "index.html").write_text(
        f'<pre><code class="sourceCode python">{escape(rendered)}</code></pre>{suffix}'
    )


def test_doc_audit_ignores_python_formatting_and_comments(tmp_path):
    write_page(tmp_path, "#| label: example\nx = 1", "x=1")
    assert audit(tmp_path) == []


def test_doc_audit_rejects_stale_code_broken_anchors_and_folded_examples(tmp_path):
    write_page(
        tmp_path,
        "x = 2",
        "x = 1",
        '<a href="#missing">link</a><details class="code-fold"></details>',
    )
    errors = audit(tmp_path)
    assert any("rendered Python differs" in error for error in errors)
    assert any("missing anchor" in error for error in errors)
    assert any("folded code blocks" in error for error in errors)


def test_doc_audit_rejects_missing_images_and_missing_pages(tmp_path):
    write_page(tmp_path, "x = 1", "x = 1", '<img src="missing.png">')
    (tmp_path / "website" / "new-page.md").write_text("# New page\n")
    errors = audit(tmp_path)
    assert any("missing target missing.png" in error for error in errors)
    assert any("new-page.md: missing published page" in error for error in errors)
