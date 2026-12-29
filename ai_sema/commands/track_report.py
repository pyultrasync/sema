"""Track-report command: absolute P&L from the paper ledger."""
from __future__ import annotations

import click

from ai_sema import ledger as _ledger
from ai_sema.pnl import compute_pnl


@click.command("track-report")
def track_report() -> None:
    """Render absolute P&L per basket (entry price vs. latest recorded price)."""
    records = _ledger.read_records()
    result = compute_pnl(records)

    click.echo("validation_status: unvalidated")
    click.echo("")

    if result.n_days == 0:
        click.echo("No equity records in ledger.")
        return

    pnl_str = f"+{result.pnl:.2f}" if result.pnl >= 0 else f"{result.pnl:.2f}"
    click.echo(f"entry_price:   {result.entry_price:.2f}")
    click.echo(f"latest_price:  {result.latest_price:.2f}")
    click.echo(f"pnl:           {pnl_str}")
    click.echo(f"n_days:        {result.n_days}")
