"""Shared parser and normalizer for the owner-value contract markdown surface."""

import re

_EMOJI_RE = re.compile(
    "["
    "\U0001f000-\U0001ffff"
    "\U00002600-\U000027bf"
    "\U0001fa00-\U0001fa9f"
    "‍️︎"
    "]+",
    flags=re.UNICODE,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")
_TABLE_ROW_RE = re.compile(r"^\s*\|")


def normalize_label(raw: str) -> str:
    """Strip whitespace, backticks, ** bold markers, and emoji from a label string."""
    result = _EMOJI_RE.sub("", raw)
    result = result.replace("**", "")
    result = result.replace("`", "")
    return result.strip()


def parse_contract_table(text: str) -> dict:
    """Parse the first markdown table under the 'Owner-value contract' section.

    Returns an ordered name-to-status mapping, or {} when no such section or
    table exists.
    """
    lines = text.splitlines()

    section_start = None
    section_level = None
    for i, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m and "Owner-value contract" in m.group(2):
            section_start = i + 1
            section_level = len(m.group(1))
            break

    if section_start is None:
        return {}

    section_lines = []
    for i in range(section_start, len(lines)):
        m = _HEADING_RE.match(lines[i])
        if m and len(m.group(1)) <= section_level:
            break
        section_lines.append(lines[i])

    table_lines = []
    in_table = False
    for line in section_lines:
        if _TABLE_ROW_RE.match(line):
            in_table = True
            table_lines.append(line)
        elif in_table:
            break

    if len(table_lines) < 3:
        return {}

    def _split_row(line: str) -> list[str]:
        cells = line.split("|")
        if cells and not cells[0].strip():
            cells = cells[1:]
        if cells and not cells[-1].strip():
            cells = cells[:-1]
        return [c.strip() for c in cells]

    header = _split_row(table_lines[0])
    name_col = status_col = None
    for i, h in enumerate(header):
        h_lower = h.lower()
        if "name" in h_lower:
            name_col = i
        if "status" in h_lower:
            status_col = i

    if name_col is None or status_col is None:
        return {}

    result: dict[str, str] = {}
    max_col = max(name_col, status_col)
    for row_line in table_lines[2:]:
        cells = _split_row(row_line)
        if len(cells) > max_col:
            result[cells[name_col]] = normalize_label(cells[status_col])

    return result
