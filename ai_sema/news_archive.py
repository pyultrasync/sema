"""Point-in-time append-only JSONL news archive.

Records are written once and never mutated. Each line is a JSON object.
The archive grows monotonically; deduplication is enforced at append time.
"""

import json
import os

DEFAULT_ARCHIVE_PATH = "state/news_archive.jsonl"
ARCHIVE_PATH_ENV_VAR = "NEWS_ARCHIVE_PATH"


def _record_key(record: dict):
    link = (record.get("link") or "").strip()
    if link:
        return ("link", link)
    return ("tp", record.get("title", ""), record.get("published_ts"))


def _published_ts(record: dict) -> float:
    return float(record.get("published_ts") or 0.0)


def append_news(records, path: str) -> int:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    existing = load_archive(path)
    seen = {_record_key(r) for r in existing}
    count = 0
    with open(path, "a", encoding="utf-8") as fh:
        for record in records:
            key = _record_key(record)
            if key in seen:
                continue
            seen.add(key)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_archive(path: str) -> list:
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return sorted(records, key=_published_ts)


def records_as_of(archive: list, ts) -> list:
    cutoff = float(ts)
    return [r for r in sorted(archive, key=_published_ts) if _published_ts(r) <= cutoff]


def resolve_archive_path(path=None) -> str:
    if path is not None:
        return path
    value = os.environ.get(ARCHIVE_PATH_ENV_VAR, "")
    return value if value.strip() else DEFAULT_ARCHIVE_PATH


def collect(path=None) -> int:
    path = resolve_archive_path(path)
    from ai_sema.news import fetch_news
    records = fetch_news()
    return append_news(records, path)


if __name__ == "__main__":
    count = collect()
    print(count)
