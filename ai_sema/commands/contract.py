"""Rendering helpers for the owner-value contract CLI command."""
from __future__ import annotations

import click

from ai_sema.owner_value_contract import BOOKKEEPING_COMMANDS


def entries_to_dicts(entries) -> list[dict]:
    """Convert raw owner_value_contract() entries to plain dicts for JSON output."""
    result = []
    for entry in entries:
        d: dict = {"name": entry["name"], "status": entry["status"]}
        if "stats" in entry:
            d["stats"] = entry["stats"]
        elif "oos_skill" in entry:
            d["oos_skill"] = entry["oos_skill"]
        result.append(d)
    return result


def render_text(entries) -> None:
    """Print each entry's name, status, commands and figures, then the bookkeeping commands."""
    for entry in entries:
        click.echo(f"{entry['name']} [{entry['status']}]")
        click.echo(f"  commands: {', '.join(entry['commands'])}")
        figures = entry.get("stats") or entry.get("oos_skill") or {}
        for key, value in figures.items():
            click.echo(f"  {key}: {value}")
    click.echo(f"bookkeeping commands (no validation label): {', '.join(BOOKKEEPING_COMMANDS)}")
