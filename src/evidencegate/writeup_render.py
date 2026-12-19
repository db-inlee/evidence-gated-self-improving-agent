"""원고 렌더러와 검사 도구 (Ticket 007 §1 검사 1~4).

    uv run python -m evidencegate.writeup_render render   # DOCUMENTS 템플릿 → 출력(지금 README.md)
    uv run python -m evidencegate.writeup_render check    # 템플릿·출력·paper/*.tex 검사

자리표시자: Markdown 원본은 `{{키}}`와 `{{table:t1}}`, LaTeX 원본은 `\\R{키}`. 키는
`writeup/generated/values.json`에 있어야 한다.

검사(원본 기준):
- number: 자리표시자 밖의 숫자는 허용 목록(이름과 식별자)만. 코드(펜스 블록, 인라인 코드),
  링크 대상, LaTeX 주석과 경로·인용·치수 인자는 보지 않는다.
- key: 자리표시자의 키가 values.json(표는 tables의 id)에 있다.
- placement: kind = exploratory 값은 제목에 Exploratory 또는 Appendix가 들어간 절 안에서만.
- banned: 금지 표현(단어 경계, 대소문자 무시). 용어 허용 목록은 `Evidence-Safe` 하나이고, 큰따옴표
  안 원문 인용은 뺀다. 렌더 결과에도 같은 검사를 한다. 뺀 인용구는 check가 파일·줄과 함께 모두
  `note:`로 낸다(우회 통로가 되지 않게, 실패는 아님). 한국어 문서(`lang="ko"`)는 `BANNED_KO`를 부분
  문자열로 더 찾고, 허용 용어는 `Evidence-Safe`와 "확증 연구"다(Ticket 011 §3).
README.md는 템플릿 렌더 결과와 바이트까지 같아야 한다.
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evidencegate.analysis import REPO_ROOT
from evidencegate.writeup_artifacts import NAME_PATTERNS as NAME_PATTERNS
from evidencegate.writeup_artifacts import build_tables, fill, table_md

TEMPLATE_PATH = Path("writeup/README.template")
README_PATH = Path("README.md")


@dataclass(frozen=True)
class Document:
    """렌더·검사하는 문서 하나: 템플릿, 출력(저장소 기준), 언어(en/ko)."""

    template: Path
    output: Path
    lang: str


# Ticket 011 §1~§3: 쌍 목록. 한국어판(lang="ko")은 한국어 금지 표현도 검사한다.
DOCUMENTS: tuple[Document, ...] = (
    Document(TEMPLATE_PATH, README_PATH, "en"),
    Document(Path("writeup/study-1-mean-gates.template"), Path("docs/study-1-mean-gates.md"), "en"),
    Document(Path("writeup/study-2-cell-gate.template"), Path("docs/study-2-cell-gate.md"), "en"),
    Document(  # Ticket 013 1단계 감사(탐색)
        Path("writeup/study-2-cell-gate-audit.template"),
        Path("docs/study-2-cell-gate-audit.md"),
        "en",
    ),
    Document(  # Ticket 013 모의와 009b 재생(탐색)
        Path("writeup/study-2-gate-simulation.template"),
        Path("docs/study-2-gate-simulation.md"),
        "en",
    ),
    Document(  # Ticket 014 확증 연구 D
        Path("writeup/study-3-confirmatory-cell-margin.template"),
        Path("docs/study-3-confirmatory-cell-margin.md"),
        "en",
    ),
    Document(Path("writeup/README.ko.template"), Path("README.ko.md"), "ko"),
)
VALUES_PATH = Path("writeup/generated/values.json")
TABLES_PATH = Path("writeup/generated/tables.json")
PAPER_DIR = Path("paper")

# Ticket 007 원칙 3. 순서대로 긴 것부터 찾는다.
BANNED = (
    "true effect",
    "demonstrates that",
    "first to",
    "proves",
    "guarantees",
    "first",
    "significant",
    "statistically",
    "robust",
    "safe",
    "always",
    "never",
)
ALLOWED_TERMS = ("Evidence-Safe",)
# Ticket 011 §3: 한국어 금지 표현(보고서 2026-11-10-06 6.3 초안 그대로). 조사가 붙으므로
# 단어 경계 없이 부분 문자열로 찾고, 한국어 문서에는 영어 목록도 함께 적용한다.
BANNED_KO = (
    "진짜 효과",
    "참 효과",
    "실제 효과",
    "증명",
    "입증",
    "보장",
    "확증했다",
    "최초",
    "처음으로",
    "유의미",
    "통계적으로 유의",
    "유의하게",
    "강건",
    "견고",
    "안전",
    "항상",
    "결코",
    "절대로",
    "반드시",
    "획기적",
    "압도적",
    "명백히",
    "확실히",
)
ALLOWED_TERMS_KO = ("Evidence-Safe", "확증 연구")
BANNED_RE = re.compile(
    r"\b(?:" + "|".join(p.replace(" ", r"\s+") for p in BANNED) + r")\b", re.IGNORECASE
)
EXPLORATORY_SECTION = re.compile(r"exploratory|appendix", re.IGNORECASE)

# 자리표시자 밖에 올 수 있는 숫자 섞인 이름(`NAME_PATTERNS`, 표 검사와 같은 목록)과 식별자
# (Ticket 007 §1, Ticket 011 §1 허용 목록)
OTHER_PATTERNS: tuple[str, ...] = (
    r"\b10\.\d{4,9}/[^\s,;)]+",  # DOI
    r"\b\d{4}\.\d{4,5}(?:v\d+)?\b",  # arXiv ID
    r"\bsha256\b",  # 해시 알고리즘 이름
    r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b",  # 커밋·파일 해시
    r"\b20(?:1[5-9]|2[0-6])\b",  # 연도
    r"§\s*\d+(?:-\d+)*",
    r"\bSection\s+\d+(?:\.\d+)*",
)
ALLOWED_PATTERNS = tuple(re.compile(p) for p in (*NAME_PATTERNS, *OTHER_PATTERNS))
MD_LINE_START = (re.compile(r"^\s*\d+[.)]\s"), re.compile(r"^#{1,6}\s+\d+(?:\.\d+)*\.?\s"))
MD_PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")
TEX_PLACEHOLDER = re.compile(r"\\R\{([^{}]+)\}")
TEX_EXEMPT_ARGS = re.compile(
    r"\\(?:cite[tp]?|ref|eqref|label|input|include|includegraphics|url|href|usepackage|"
    r"documentclass|bibliography|bibliographystyle)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
TEX_DIMENSION = re.compile(r"-?\d*\.?\d+\s*(?:\\(?:line|text|column)width|pt|mm|cm|in|em|ex)\b")


@dataclass(frozen=True)
class Violation:
    rule: str  # number / key / placement / banned / readme
    line: int
    text: str


# ---------------------------------------------------------------------------
# 원본 정리
# ---------------------------------------------------------------------------


def _md_lines(text: str) -> list[str]:
    """펜스 코드 블록 줄은 빈 줄로(줄 번호 유지), 인라인 코드와 링크 대상은 지운다."""
    out = []
    fenced = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            out.append("")
            continue
        if fenced:
            out.append("")
            continue
        line = re.sub(r"`[^`]*`", "", line)
        line = re.sub(r"\]\([^)]*\)", "]", line)
        out.append(line)
    return out


def _tex_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = re.sub(r"(?<!\\)%.*", "", line)
        out.append(TEX_EXEMPT_ARGS.sub("", line))
    return out


QUOTES = (re.compile(r"“[^”]*”"), re.compile(r'"[^"]*"'), re.compile(r"``.*?''"))


def _strip_quotes(line: str) -> str:
    for quote in QUOTES:
        line = quote.sub("", line)
    return line


def quoted_segments(text: str, fmt: str) -> list[tuple[int, str]]:
    """금지 표현 검사에서 원문 인용으로 뺀 큰따옴표 구간(줄 번호, 구간). check가 note로 낸다."""
    lines = _md_lines(text) if fmt == "md" else _tex_lines(text)
    out = []
    for number, line in enumerate(lines, start=1):
        for quote in QUOTES:
            out += [(number, m.group(0)) for m in quote.finditer(line)]
            line = quote.sub("", line)
    return out


# ---------------------------------------------------------------------------
# 검사
# ---------------------------------------------------------------------------


def _banned_in(line: str, lang: str = "en") -> list[str]:
    for term in ALLOWED_TERMS_KO if lang == "ko" else ALLOWED_TERMS:
        line = line.replace(term, "")
    bare = _strip_quotes(line)
    found = [m.group(0) for m in BANNED_RE.finditer(bare)]
    if lang == "ko":
        found += [phrase for phrase in BANNED_KO for _ in range(bare.count(phrase))]
    return found


def check_source(
    text: str, fmt: str, values: Mapping[str, Mapping[str, str]], lang: str = "en"
) -> list[Violation]:
    if fmt not in ("md", "tex"):
        raise ValueError(f"unknown format {fmt!r}")
    lines = _md_lines(text) if fmt == "md" else _tex_lines(text)
    placeholder = MD_PLACEHOLDER if fmt == "md" else TEX_PLACEHOLDER
    tables = build_tables(values)
    exploratory_tables = {
        table_id
        for table_id, table in tables.items()
        if any(
            values[k]["kind"] == "exploratory"
            for row in table["rows"]
            for cell in row
            for k in MD_PLACEHOLDER.findall(cell)
        )
    }
    out: list[Violation] = []
    headings: list[tuple[int, str]] = []  # md: (수준, 제목)
    tex_section = ""
    tex_subsection = ""
    appendix = False
    for number, line in enumerate(lines, start=1):
        if fmt == "md":
            heading = re.match(r"^(#{1,6})\s+(.*)", line)
            if heading:
                level = len(heading.group(1))
                headings = [h for h in headings if h[0] < level] + [(level, heading.group(2))]
            in_exploratory = any(EXPLORATORY_SECTION.search(h[1]) for h in headings)
        else:
            if re.search(r"\\appendix\b", line):
                appendix = True
            section = re.search(r"\\section\*?\{([^{}]*)\}", line)
            if section:
                tex_section, tex_subsection = section.group(1), ""
            subsection = re.search(r"\\subsection\*?\{([^{}]*)\}", line)
            if subsection:
                tex_subsection = subsection.group(1)
            in_exploratory = appendix or bool(
                EXPLORATORY_SECTION.search(tex_section)
                or EXPLORATORY_SECTION.search(tex_subsection)
            )

        for match in placeholder.finditer(line):
            key = match.group(1)
            if key.startswith("table:"):
                table_id = key.removeprefix("table:")
                if table_id not in tables:
                    out.append(Violation("key", number, key))
                elif table_id in exploratory_tables and not in_exploratory:
                    out.append(Violation("placement", number, key))
                continue
            if key not in values:
                out.append(Violation("key", number, key))
            elif values[key]["kind"] == "exploratory" and not in_exploratory:
                out.append(Violation("placement", number, key))

        bare = placeholder.sub("", line)
        for word in _banned_in(bare, lang):
            out.append(Violation("banned", number, word))
        if fmt == "tex":
            bare = TEX_DIMENSION.sub("", bare)
        for pattern in ALLOWED_PATTERNS:
            bare = pattern.sub("", bare)
        if fmt == "md":
            for pattern in MD_LINE_START:
                bare = pattern.sub("", bare)
        if re.search(r"\d", bare):
            out.append(Violation("number", number, line.strip()))
    return out


def check_rendered(text: str, lang: str = "en") -> list[Violation]:
    """렌더 결과의 금지 표현(값의 표시 문구까지 포함). 코드는 보지 않는다."""
    out = []
    for number, line in enumerate(_md_lines(text), start=1):
        for word in _banned_in(line, lang):
            out.append(Violation("banned", number, word))
    return out


# ---------------------------------------------------------------------------
# 렌더
# ---------------------------------------------------------------------------


def render_markdown(
    template: str, values: Mapping[str, Mapping[str, str]], tables: Mapping[str, Any]
) -> str:
    def table(match: re.Match[str]) -> str:
        table_id = match.group(1)
        if table_id not in tables:
            raise KeyError(f"unknown table {table_id}")
        return table_md(tables[table_id], values).rstrip("\n")

    with_tables = re.sub(r"\{\{table:([^{}]+)\}\}", table, template)
    return fill(with_tables, values)


# ---------------------------------------------------------------------------
# 명령
# ---------------------------------------------------------------------------


def _load(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    values_path = root / VALUES_PATH
    recorded = values_path.with_name("values.json.sha256").read_text().split()[0]
    actual = hashlib.sha256(values_path.read_bytes()).hexdigest()
    if actual != recorded:
        raise ValueError(f"{values_path} sha256 {actual} does not match {recorded}")
    values = json.loads(values_path.read_text(encoding="utf-8"))
    tables = json.loads((root / TABLES_PATH).read_text(encoding="utf-8"))
    return values, tables


def _report(path: Path, root: Path, violations: Sequence[Violation]) -> None:
    for v in violations:
        print(f"{path.relative_to(root)}:{v.line}: {v.rule}: {v.text}", file=sys.stderr)


def _notes(path: Path, root: Path, quotes: Sequence[tuple[int, str]]) -> None:
    for line, segment in quotes:
        print(f"note: {path.relative_to(root)}:{line}: quoted: {segment}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evidencegate-writeup-render")
    parser.add_argument("command", choices=("render", "check"))
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root = args.root
    try:
        values, tables = _load(root)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.command == "render":
        for doc in DOCUMENTS:
            template_path = root / doc.template
            if not template_path.exists():
                print(f"error: no template at {template_path}", file=sys.stderr)
                return 1
            out = root / doc.output
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                render_markdown(template_path.read_text(encoding="utf-8"), values, tables),
                encoding="utf-8",
            )
            print(f"rendered {doc.output}")
        return 0

    failed = False
    for doc in DOCUMENTS:
        template_path, out = root / doc.template, root / doc.output
        if not template_path.exists():
            print(f"note: no template at {doc.template}; {doc.output} checks skipped")
            continue
        template = template_path.read_text(encoding="utf-8")
        found = check_source(template, "md", values, doc.lang)
        _report(template_path, root, found)
        _notes(template_path, root, quoted_segments(template, "md"))
        rendered = render_markdown(template, values, tables)
        found_rendered = check_rendered(rendered, doc.lang)
        _report(out, root, found_rendered)
        mismatch = not out.exists() or out.read_text(encoding="utf-8") != rendered
        if mismatch:
            print(f"{doc.output}: readme: differs from the rendered template", file=sys.stderr)
        failed = failed or bool(found or found_rendered or mismatch)
    paper = root / PAPER_DIR
    for tex in sorted(paper.rglob("*.tex")) if paper.exists() else []:
        source = tex.read_text(encoding="utf-8")
        found = check_source(source, "tex", values)
        _report(tex, root, found)
        _notes(tex, root, quoted_segments(source, "tex"))
        failed = failed or bool(found)
    print("check failed" if failed else "check ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
