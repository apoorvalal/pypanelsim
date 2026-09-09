"""Check published pages for missing files, broken anchors, and hidden examples.

Run from any directory with ``uv run python scripts/check_docs.py`` after render.
This audit uses the standard library and does not execute documentation code.
"""

from __future__ import annotations

import ast
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.links: list[str] = []
        self.ids: set[str] = set()
        self.images = 0
        self.code_blocks = 0
        self.folded = 0
        self.python_blocks: list[str] = []
        self._python_parts: list[str] | None = None
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.add(attributes["id"])
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])
        if tag == "img":
            self.images += 1
            self.links.append(attributes.get("src") or "missing-image-source")
        if tag in {"script", "link"}:
            source = attributes.get("src") or attributes.get("href")
            if source:
                self.links.append(source)
        if tag == "pre":
            self.code_blocks += 1
        if tag == "details" and "code-fold" in attributes.get("class", ""):
            self.folded += 1
        if tag == "code" and "python" in attributes.get("class", "").split():
            self._python_parts = []

    def handle_data(self, data):
        if self._python_parts is not None:
            self._python_parts.append(data)

    def handle_endtag(self, tag):
        if tag == "code" and self._python_parts is not None:
            self.python_blocks.append("".join(self._python_parts))
            self._python_parts = None


def audit(root: Path) -> list[str]:
    docs = root / "docs"
    sources = root / "website"
    errors = []
    pages = {path.resolve(): Page(path) for path in docs.rglob("*.html")}
    for path, page in pages.items():
        relative = path.relative_to(docs.resolve())
        source = sources / relative
        candidates = (source.with_suffix(".qmd"), source.with_suffix(".md"))
        if not any(candidate.exists() for candidate in candidates):
            errors.append(f"{relative}: stale page without a documentation source")
        if page.folded:
            errors.append(f"{relative}: {page.folded} folded code blocks")
        for href in page.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            # Quarto emits relative links; an empty path refers to this page.
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            if not target.exists():
                errors.append(f"{relative}: missing target {href}")
            elif target in pages and url.fragment:
                if unquote(url.fragment) not in pages[target].ids:
                    errors.append(f"{relative}: missing anchor {href}")
    if not pages:
        errors.append("No published HTML pages found")
    for source in sources.rglob("*"):
        if source.suffix not in {".qmd", ".md"}:
            continue
        target = (docs / source.relative_to(sources).with_suffix(".html")).resolve()
        if not target.exists():
            errors.append(f"{source.relative_to(sources)}: missing published page")
        # Catch malformed Python examples before a notebook starts executing.
        code_blocks = re.findall(
            r"^```(?:\{python\}|python)\n(.*?)^```", source.read_text(), re.M | re.S
        )
        for index, code in enumerate(code_blocks):
            try:
                compile(code, str(source), "exec")
            except SyntaxError as error:
                errors.append(f"{source.name}: Python block {index + 1}: {error}")
        if target in pages:
            try:
                expected = [ast.dump(ast.parse(code)) for code in code_blocks]
                rendered = [
                    ast.dump(ast.parse(code)) for code in pages[target].python_blocks
                ]
                if expected != rendered:
                    errors.append(
                        f"{source.name}: rendered Python differs from source; rerender"
                    )
            except SyntaxError:
                errors.append(
                    f"{source.name}: invalid Python in source or rendered page"
                )
    print(
        f"Checked {len(pages)} pages, "
        f"{sum(page.code_blocks for page in pages.values())} code blocks, "
        f"{sum(page.images for page in pages.values())} images."
    )
    return sorted(set(errors))


if __name__ == "__main__":
    problems = audit(Path(__file__).resolve().parents[1])
    if problems:
        raise SystemExit("\n".join(problems))
    print("Documentation checks passed.")
