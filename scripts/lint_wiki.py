#!/usr/bin/env python3
"""Lint the AI/ML wiki Markdown files (stdlib only).

Usage:
    python3 scripts/lint_wiki.py [paths...] [--check-urls]

With no paths, every *.md file under the repo root (excluding .git/) is linted.
Index/meta files (README.md, STYLE.md, any */README.md) get link, citation-line,
LaTeX and filler-phrase checks. Every other *.md file is a topic file and also
gets the concept-card structure checks described in STYLE.md.

Exit code: 0 when clean, 1 when any problem is found.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_WHAT_WORDS = 65
MAX_EXAMPLE_LINES = 12
MIN_GOTCHA_BULLETS = 3

# Built from pieces so this file never contains the literal banned marker.
REF_MARKER = "*" * 2 + "Ref:"
REF_RE = re.compile(re.escape(REF_MARKER))

BANNED_PHRASES = [
    r"\bin this section\b",
    r"\bit is important to note\b",
    r"\bessentially\b",
    r"\blet['’]s explore\b",
]
BANNED_RE = [re.compile(p, re.IGNORECASE) for p in BANNED_PHRASES]
BLOCKED_MACRO_RE = re.compile(r"\\(?:operatorname|[hv]?phantom|f?colorbox|definecolor|mathchoice|DeclareMathOperator)")  # GitHub refuses these

FIELD_RE = re.compile(r"^\*\*[^*\n]{1,60}?:\*\*")
WHAT_RE = re.compile(r"^\*\*What:\*\*\s*(.*)$")
EXAMPLE_RE = re.compile(r"^\*\*Example:\*\*")
GOTCHAS_RE = re.compile(r"^\*\*Gotchas & Edge Cases:\*\*")
BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HR_RE = re.compile(r"^ {0,3}([-*_])(\s*\1){2,}\s*$")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")

# Inline links/images: [text](target "title") — target may be <...>.
LINK_RE = re.compile(
    r"!?\[(?P<text>(?:[^\[\]]|\[[^\]]*\])*)\]\(\s*(?P<target><[^>]*>|[^\s()]*(?:\([^\s()]*\)[^\s()]*)*)(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
)
PLACEHOLDER_HOSTS = {"example.com", "www.example.com", "example.org", "example.net", "verified-url", "localhost"}

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


@dataclass
class Line:
    no: int  # 1-based
    raw: str
    in_code: bool  # inside (or delimiting) a fenced code block
    fence: str | None = None  # "open" | "body" | "close" | None


@dataclass
class Doc:
    path: Path
    lines: list[Line]
    slugs: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_lines(text: str) -> list[Line]:
    """Mark fenced-code lines using CommonMark fence rules: the closing fence
    uses the same character, is at least as long, and has no info string."""
    out: list[Line] = []
    fence: str | None = None  # e.g. "````"
    for i, raw in enumerate(text.splitlines(), 1):
        if fence is None:
            m = FENCE_OPEN_RE.match(raw)
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                fence = m.group(1)
                out.append(Line(i, raw, True, "open"))
            else:
                out.append(Line(i, raw, False))
            continue
        s = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        if indent <= 3 and s and set(s) == {fence[0]} and len(s) >= len(fence):
            fence = None
            out.append(Line(i, raw, True, "close"))
        else:
            out.append(Line(i, raw, True, "body"))
    return out


def unclosed_fence(lines: list[Line]) -> Line | None:
    """Return the opening line of a fence that never closes (it swallows the
    rest of the file, silently hiding every later check)."""
    last_open = None
    for ln in lines:
        if ln.fence == "open":
            last_open = ln
        elif ln.fence == "close":
            last_open = None
    return last_open


INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")


def strip_inline_code(s: str) -> str:
    """Replace inline code spans (CommonMark: closing backtick run must have the
    same length as the opening run) with a neutral placeholder."""
    return INLINE_CODE_RE.sub(" CODE ", s)


def heading_text_for_slug(text: str) -> str:
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links/images -> text
    text = re.sub(r"<[^>]+>", "", text)  # inline HTML tags
    text = text.replace("`", "")
    text = re.sub(r"\*+", "", text)
    return text.strip()


def github_slug_base(text: str) -> str:
    """github-slugger: lowercase, drop chars that are not letters/marks/digits,
    space, '-' or '_', then map each space to '-'. No hyphen collapsing, no trim."""
    text = heading_text_for_slug(text).lower()
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in " -_" or cat[0] in ("L", "M", "N"):
            kept.append(ch)
    return "".join(kept).replace(" ", "-")


class Slugger:
    """Port of github-slugger's duplicate handling (-1, -2, ...)."""

    def __init__(self) -> None:
        self.occurrences: dict[str, int] = {}

    def slug(self, text: str) -> str:
        original = github_slug_base(text)
        result = original
        while result in self.occurrences:
            self.occurrences[original] += 1
            result = f"{original}-{self.occurrences[original]}"
        self.occurrences[result] = 0
        return result


def collect_slugs(lines: list[Line]) -> set[str]:
    slugger = Slugger()
    slugs = set()
    for ln in lines:
        if ln.in_code:
            continue
        m = HEADING_RE.match(ln.raw)
        if m and not ln.raw.startswith("    "):
            slugs.add(slugger.slug(m.group(2)))
    return slugs


def is_index_file(path: Path) -> bool:
    return path.name in ("README.md", "STYLE.md")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Repository model with cached docs for link resolution
# ---------------------------------------------------------------------------

class Repo:
    def __init__(self) -> None:
        self.cache: dict[Path, Doc | None] = {}

    def doc(self, path: Path) -> Doc | None:
        path = path.resolve()
        if path not in self.cache:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                self.cache[path] = None
            else:
                lines = parse_lines(text)
                self.cache[path] = Doc(path, lines, collect_slugs(lines))
        return self.cache[path]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

Problem = tuple[str, int, str]  # (file, line, message)


def check_common(doc: Doc, repo: Repo, problems: list[Problem], urls: dict[str, list[str]]) -> None:
    f = rel(doc.path)
    in_display_math = in_math_fence = False
    for ln in doc.lines:
        if ln.fence == "open":
            in_math_fence = ln.raw.strip() == "```math"
        if not ln.in_code or (in_math_fence and ln.fence == "body"):
            if m := BLOCKED_MACRO_RE.search(strip_inline_code(ln.raw)):
                problems.append((f, ln.no, f"GitHub blocks this math macro: {m.group(0)}"))
        if ln.in_code:
            continue
        line = strip_inline_code(ln.raw)

        # Citation-line marker.
        if REF_RE.search(line):
            problems.append((f, ln.no, "academic citation field is banned (no Ref lines)"))

        # Banned filler phrases (skip text in inline code and quoted examples).
        prose = re.sub(r"\"[^\"]*\"|“[^”]*”", " ", line)
        for rx in BANNED_RE:
            m = rx.search(prose)
            if m:
                problems.append((f, ln.no, f"banned filler phrase: {m.group(0)!r}"))

        # LaTeX hygiene.
        in_display_math = check_math_line(f, ln.no, line, in_display_math, problems)

        # Links.
        for m in LINK_RE.finditer(line):
            target = m.group("target").strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1].strip()
            check_link(doc, ln.no, target, repo, problems, urls)
    if in_display_math:
        problems.append((f, len(doc.lines), "unclosed $$ display-math block"))


def check_math_line(f: str, no: int, line: str, in_display: bool, problems: list[Problem]) -> bool:
    """Check $ balance on one (inline-code-stripped) line. Returns whether a
    $$ display block is still open after this line."""
    s = line.replace("\\\\", "  ").replace("\\$", "  ")  # drop \\ and \$
    if s.strip() == "$$":
        return not in_display
    if in_display:
        if "$$" not in s:
            return True
        _, _, after = s.partition("$$")  # "...x^2 $$" closes the block
        in_display, s = False, after
    if s.count("$$") % 2 == 1:  # "$$ x^2" opens a block that continues
        before, _, _ = s.rpartition("$$")
        if before.replace("$$", "").count("$") % 2:
            problems.append((f, no, "unbalanced inline $ before an opening $$"))
        return True
    inline = re.sub(r"\$\$.*?\$\$", " MATH ", s)
    if inline.count("$") % 2:
        problems.append((f, no, "unbalanced $ (escape currency as \\$ or put it in backticks)"))
        return False
    spans = re.findall(r"\$([^$]+)\$", inline)
    for body in spans:
        if body[:1].isspace() or body[-1:].isspace():
            problems.append((f, no, f"inline math has a space just inside its $ delimiters: ${body}$"))
            break
    if TABLE_ROW_RE.match(line):
        for body in spans:
            if re.search(r"(?<!\\)\|", body):
                problems.append((f, no, f"raw | inside math in a table row (use \\mid or \\Vert): ${body}$"))
                break
    return False


def check_link(doc: Doc, no: int, target: str, repo: Repo, problems: list[Problem], urls: dict[str, list[str]]) -> None:
    f = rel(doc.path)
    if not target:
        problems.append((f, no, "empty link target"))
        return
    low = target.lower()
    if low.startswith(("http://", "https://")):
        host = (urllib.parse.urlsplit(target).hostname or "").lower()
        if host not in PLACEHOLDER_HOSTS and not host.endswith(".example.com"):
            urls.setdefault(target, []).append(f"{f}:{no}")
        return
    if re.match(r"^[a-z][a-z0-9+.-]*:", low):  # mailto:, ftp:, etc.
        return
    path_part, _, anchor = target.partition("#")
    path_part = urllib.parse.unquote(path_part)
    anchor = urllib.parse.unquote(anchor)
    if path_part:
        if path_part.startswith("/"):
            dest = (REPO_ROOT / path_part.lstrip("/")).resolve()
        else:
            dest = (doc.path.parent / path_part).resolve()
        if not dest.exists():
            problems.append((f, no, f"broken link: {target} (missing {rel(dest)})"))
            return
    else:
        dest = doc.path
    if anchor:
        if dest.is_dir() or dest.suffix.lower() != ".md":
            return
        target_doc = repo.doc(dest)
        if target_doc is None:
            problems.append((f, no, f"cannot read link target: {rel(dest)}"))
            return
        if anchor not in target_doc.slugs:
            hint = ""
            if anchor.lower() in target_doc.slugs:
                hint = f" (case mismatch: use #{anchor.lower()})"
            problems.append((f, no, f"missing anchor #{anchor} in {rel(dest)}{hint}"))


def count_words(text: str) -> int:
    text = re.sub(r"\$\$.*?\$\$|\$[^$]+\$", " MATH ", text)  # math expr = 1 word
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`]", "", text)
    return len([w for w in text.split() if re.search(r"\w", w)])


def check_topic(doc: Doc, problems: list[Problem]) -> None:
    f = rel(doc.path)
    lines = doc.lines
    first_card = next(
        (i for i, ln in enumerate(lines) if not ln.in_code and ln.raw.startswith("### ")), None
    )
    if first_card is None:
        problems.append((f, 1, "topic file has no ### concept cards"))
        return

    # File header: '# Title' + '> Scope ...' line (2 non-blank lines max).
    header = [ln for ln in lines[:first_card] if ln.raw.strip() and not HR_RE.match(ln.raw)]
    for ln in header:
        if ln.in_code or not (ln.raw.startswith("# ") or ln.raw.startswith(">")):
            problems.append((f, ln.no, "prose before the first card (header is '# Title' + '> Scope' only)"))
    if len(header) > 2:
        problems.append((f, header[0].no, f"file header has {len(header)} non-blank lines (max 2)"))

    # Split into cards.
    starts = [i for i, ln in enumerate(lines) if not ln.in_code and ln.raw.startswith("### ")]
    starts.append(len(lines))
    for a, b in zip(starts, starts[1:]):
        check_card(f, lines[a], lines[a + 1 : b], problems)


def check_card(f: str, head: Line, body: list[Line], problems: list[Problem]) -> None:
    name = head.raw[4:].strip()
    has_what = has_example = has_gotchas = False
    example_block_lines: int | None = None
    gotcha_bullets = 0
    what_words, what_no = 0, head.no
    section = None  # last field label seen
    in_math_block = False
    prev_blank = True  # the heading ends a block
    i = 0
    while i < len(body):
        ln = body[i]
        raw = ln.raw
        s = raw.strip()
        if ln.fence == "open":
            j = i + 1
            while j < len(body) and body[j].fence == "body":
                j += 1
            if section == "example" and example_block_lines is None:
                example_block_lines = j - i - 1
            i = j + 1  # skip the closing fence (or run off the end if unclosed)
            prev_blank = False
            continue
        if ln.in_code:  # stray body/close line (should not happen)
            i += 1
            continue
        if not s:
            prev_blank = True
            i += 1
            continue
        was_blank, prev_blank = prev_blank, False
        if s == "$$":
            in_math_block = not in_math_block
            i += 1
            continue
        if in_math_block:
            i += 1
            continue
        if raw.startswith("## "):
            section = None  # optional group divider between cards
        elif raw.startswith("# "):
            problems.append((f, ln.no, f"[{name}] H1 heading after the file header"))
        elif FIELD_RE.match(s):
            m = WHAT_RE.match(s)
            if m:
                has_what = True
                section = "what"
                what_words, what_no = count_words(m.group(1)), ln.no
            elif EXAMPLE_RE.match(s):
                has_example = True
                section = "example"
            elif GOTCHAS_RE.match(s):
                has_gotchas = True
                section = "gotchas"
            else:
                section = "other"
        elif BULLET_RE.match(raw):
            if section == "gotchas" and not raw.startswith((" ", "\t")):
                gotcha_bullets += 1
        elif HR_RE.match(raw) or s.startswith("$$") or TABLE_ROW_RE.match(raw) or s.startswith(">"):
            pass
        elif not was_blank:
            # Continuation line of the field/bullet paragraph above.
            if section == "what":
                what_words += count_words(s)
        else:
            problems.append((f, ln.no, f"[{name}] stray prose paragraph in/between cards: {s[:60]!r}"))
        i += 1

    if not has_what:
        problems.append((f, head.no, f"[{name}] missing **What:**"))
    elif what_words > MAX_WHAT_WORDS:
        problems.append((f, what_no, f"[{name}] What is {what_words} words (max {MAX_WHAT_WORDS})"))
    if not has_example:
        problems.append((f, head.no, f"[{name}] missing **Example:**"))
    elif example_block_lines is None:
        problems.append((f, head.no, f"[{name}] **Example:** has no fenced code block"))
    elif example_block_lines > MAX_EXAMPLE_LINES:
        problems.append(
            (f, head.no, f"[{name}] Example block is {example_block_lines} lines (max {MAX_EXAMPLE_LINES})")
        )
    if not has_gotchas:
        problems.append((f, head.no, f"[{name}] missing **Gotchas & Edge Cases:**"))
    elif gotcha_bullets < MIN_GOTCHA_BULLETS:
        problems.append(
            (f, head.no, f"[{name}] Gotchas & Edge Cases has {gotcha_bullets} bullet(s) (min {MIN_GOTCHA_BULLETS})")
        )


# ---------------------------------------------------------------------------
# URL checking
# ---------------------------------------------------------------------------

def fetch_status(url: str, timeout: float = 12.0) -> tuple[bool, str]:
    """HEAD first; on any HEAD failure retry with GET (reading 1 byte).
    urllib follows redirects, so the final status is what gets judged."""
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
    last = "unknown error"
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = resp.status
                if method == "GET":
                    resp.read(1)
            if 200 <= code < 400:
                return True, f"{code} {method}"
            last = f"HTTP {code} ({method})"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} ({method})"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            reason = getattr(e, "reason", e)
            last = f"{type(e).__name__}: {reason} ({method})"
    return False, last


def check_urls(urls: dict[str, list[str]]) -> int:
    if not urls:
        print("No external URLs to check.")
        return 0
    failures = 0
    cert_failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(fetch_status, u): u for u in sorted(urls)}
        results = {}
        for fut in concurrent.futures.as_completed(futures):
            results[futures[fut]] = fut.result()
    for url in sorted(results):
        ok, info = results[url]
        if ok:
            print(f"  OK   {info:<12} {url}")
        else:
            failures += 1
            if "CERTIFICATE_VERIFY_FAILED" in info:
                cert_failures += 1
            print(f"  FAIL {info} {url}  <- {', '.join(urls[url])}")
    print(f"Checked {len(results)} unique URL(s): {failures} failed.")
    if failures and cert_failures == failures:
        print(
            "All failures are TLS certificate errors: your Python likely lacks CA certs "
            "(macOS python.org builds: run 'Install Certificates.command'). Not disabling verification."
        )
    return failures


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def discover() -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in sorted(filenames):
            if name.endswith(".md"):
                out.append(Path(dirpath) / name)
    return out


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p)
        if not path.is_absolute():
            path = (Path.cwd() / path)
        if path.is_dir():
            out.extend(sorted(x for x in path.rglob("*.md") if ".git" not in x.parts))
        elif path.suffix.lower() == ".md":
            out.append(path)
        else:
            print(f"skip (not a Markdown file): {p}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Markdown files or directories (default: whole repo)")
    ap.add_argument("--check-urls", action="store_true", help="HTTP-verify external links")
    args = ap.parse_args(argv)

    files = expand(args.paths) if args.paths else discover()
    repo = Repo()
    problems: list[Problem] = []
    urls: dict[str, list[str]] = {}
    for path in files:
        doc = repo.doc(path)
        if doc is None:
            problems.append((rel(path), 0, "cannot read file"))
            continue
        bad_fence = unclosed_fence(doc.lines)
        if bad_fence is not None:
            problems.append((rel(path), bad_fence.no, "unclosed code fence (swallows the rest of the file)"))
        check_common(doc, repo, problems, urls)
        if not is_index_file(path):
            check_topic(doc, problems)

    for f, no, msg in problems:
        print(f"{f}:{no}: {msg}")
    print(f"Linted {len(files)} file(s): {len(problems)} problem(s).")

    url_failures = 0
    if args.check_urls:
        url_failures = check_urls(urls)
    return 1 if problems or url_failures else 0


if __name__ == "__main__":
    sys.exit(main())
