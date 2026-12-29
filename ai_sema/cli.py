"""Top-level CLI group for ai_sema."""
from __future__ import annotations

import json

import click

from ai_sema.commands.evaluate_trials import evaluate_trials
from ai_sema.commands.track_report import track_report
from ai_sema.composite import owner_value_contract


@click.group()
def cli() -> None:
    """ai_sema command-line tools."""


@click.command("daily-summary")
def daily_summary_cmd() -> None:
    """Print the daily portfolio summary including tracked baskets."""
    from ai_sema import ledger as _ledger
    from ai_sema.daily_summary import build_daily_summary
    from ai_sema.owner_value_contract import UNVALIDATED, format_owner_value_status

    records = _ledger.read_records()
    baskets = {"Paper Ledger": (records, UNVALIDATED)}
    click.echo(build_daily_summary(records, baskets=baskets))
    click.echo(format_owner_value_status())


@cli.command("contract")
@click.option("--json", "as_json", is_flag=True, default=False)
@click.pass_context
def contract_cmd(ctx: click.Context, as_json: bool) -> None:
    """Surface the owner-value contract."""
    from ai_sema.commands.contract import entries_to_dicts, render_text

    entries = owner_value_contract()
    if entries is None:
        click.echo("owner-value contract unavailable: None")
        ctx.exit(2)
        return
    if not entries:
        click.echo("owner-value contract unavailable: empty")
        ctx.exit(2)
        return
    if as_json:
        click.echo(json.dumps(entries_to_dicts(entries)))
    else:
        render_text(entries)


@click.group("experiments")
def experiments_cmd() -> None:
    """List or show recorded experiments."""


@click.command("list")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.pass_context
def experiments_list_cmd(ctx: click.Context, registry_path: str | None) -> None:
    """List every experiment record."""
    from ai_sema.experiment_registry import ExperimentRegistry, RecordError

    try:
        records = ExperimentRegistry(registry_path).records()
    except RecordError as exc:
        click.echo(f"experiments: {exc}")
        ctx.exit(2)
        return
    if not records:
        click.echo("no experiment records")
        return
    for record in records:
        click.echo(f"{record.record_id}  {record.hypothesis_id}  {record.verdict}")


@click.command("show")
@click.argument("record_id")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.pass_context
def experiments_show_cmd(ctx: click.Context, record_id: str, registry_path: str | None) -> None:
    """Show every field of one experiment record."""
    from ai_sema.experiment_registry import ExperimentRegistry, RecordError

    try:
        record = ExperimentRegistry(registry_path).get(record_id)
    except RecordError as exc:
        click.echo(f"experiments: {exc}")
        ctx.exit(2)
        return
    click.echo(f"record_id: {record.record_id}")
    for key, value in record.to_dict().items():
        shown = json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
        click.echo(f"{key}: {shown}")


@click.command("count")
@click.argument("paths", nargs=-1, required=True)
@click.pass_context
def experiments_count_cmd(ctx: click.Context, paths: tuple[str, ...]) -> None:
    """Count recorded trials per hypothesis in the handed registry files; read-only."""
    from ai_sema.trial_count import count_trials

    result = count_trials(list(paths))
    for path, counts in result.per_file.items():
        for hypothesis, n in counts.items():
            click.echo(f"{path}  {hypothesis}  {n}")
    for hypothesis, n in result.totals.items():
        click.echo(f"total  {hypothesis}  {n}")
    for path, reason in result.refused:
        click.echo(f"refused  {path}  {reason}")
    if result.refused:
        ctx.exit(2)


@click.command("trend-record")
@click.pass_context
def trend_record_cmd(ctx: click.Context) -> None:
    """Print the trend book's live forward record beside DBMF; read-only."""
    from ai_sema import trend_book_store
    from ai_sema.trend_book_ledger import LedgerUnreadable
    from ai_sema.trend_book_record import report_lines

    path = trend_book_store.DEFAULT_ROOT.parent / trend_book_store.LEDGER_NAME
    try:
        lines = report_lines(path, trend_book_store._today())
    except LedgerUnreadable as exc:
        click.echo(f"trend-record: {exc}")
        ctx.exit(2)
        return
    click.echo("\n".join(lines))


@click.command("trend-book")
@click.pass_context
def trend_book_cmd(ctx: click.Context) -> None:
    """Print the current trend book exactly as the bot's trend reply shows it; needs no bot settings."""
    import logging
    import warnings

    from ai_sema import trend_book_store
    from telegram_bot import config
    from telegram_bot.formatting import format_trend_reply

    config.load_dotenv()  # before the build, which picks the price source from the data key
    logging.getLogger().addHandler(logging.NullHandler())  # else Python prints log records to stderr
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            record = trend_book_store.current_book()
    except trend_book_store.TrendBookUnavailable as exc:
        click.echo(f"trend-book: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(format_trend_reply(record))


@click.command("trend-send")
@click.pass_context
def trend_send_cmd(ctx: click.Context) -> None:
    """Record this month's trend book and send it to the configured Telegram chat, once per calendar month."""
    from telegram_bot.monthly_trend import MonthlySendFailed, send_month

    try:
        line = send_month()
    except MonthlySendFailed as exc:
        click.echo(f"trend-send: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(f"trend-send: {line}")


@click.command("universe-snapshot")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def universe_snapshot_cmd(ctx: click.Context, store_root: str | None) -> None:
    """Build the month-end US stock universe since 1998 and save it to the snapshot store."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.month_end_universe import UniverseBuildError, build_and_save

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        name = build_and_save(root=root)
    except UniverseBuildError as exc:
        click.echo(f"universe-snapshot: {exc}")
        ctx.exit(2)
        return
    click.echo(f"saved {name}")


@click.command("listing-metadata")
@click.option("--as-of", "as_of", default=None, help="Universe as-of month-end, YYYY-MM-DD (required).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def listing_metadata_cmd(ctx, as_of, store_root) -> None:
    """Read back the listing-metadata copy saved with the universe for one as-of month-end; read-only."""
    import datetime
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.month_end_universe import load_listing_metadata

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        if as_of is None or len(as_of) != 10:
            raise ValueError(as_of)
        day = datetime.date.fromisoformat(as_of)
    except ValueError:
        click.echo("listing-metadata: usage: listing-metadata --as-of YYYY-MM-DD [--store-root PATH]", err=True)
        ctx.exit(2)
        return
    try:
        name, frame = load_listing_metadata(day, root)
    except snapshot_store.SnapshotNotFoundError as exc:
        click.echo(f"listing-metadata: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(f"{name} rows={len(frame)}")


@click.command("return-panel")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def return_panel_cmd(ctx: click.Context, store_root: str | None) -> None:
    """Build or extend the month-end adjusted-return panel for the universe and two index proxies."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.month_end_returns import PanelBuildError, build_and_save

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        name = build_and_save(root=root)
    except PanelBuildError as exc:
        click.echo(f"return-panel: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(f"panel {name}")


@click.command("stock-basket")
@click.option("--month", default=None, help="Basket month YYYY-MM (required).")
@click.option("--top-n", "top_n", type=int, default=20, help="Names held (default 20).")
@click.option("--name-cap", "name_cap", type=float, default=0.10, help="Per-name cap, fraction of budget.")
@click.option("--sector-cap", "sector_cap", type=float, default=0.30, help="Per-sector cap, fraction of budget.")
@click.option("--budget", type=float, default=1.0, help="Budget the weights plus cash sum to.")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def stock_basket_cmd(ctx, month, top_n, name_cap, sector_cap, budget, store_root) -> None:
    """Print the EXPERIMENTAL capped, volatility-scaled, trend-gated momentum basket at a month."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.stock_momentum_basket import (
        BasketConfig,
        BasketRefused,
        load_and_build,
        render_result,
    )

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        config = BasketConfig(top_n=top_n, name_cap=name_cap, sector_cap=sector_cap, budget=budget)
        result = load_and_build(month, config, root=root)
    except BasketRefused as exc:
        click.echo("stock-basket: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    click.echo(render_result(result, config))


@click.command("snapshot-purge")
@click.option("--provider", default=None, help="Provider whose snapshots are deleted: eodhd, sharadar or yahoo.")
@click.option("--dry-run", "dry_run", is_flag=True, default=False, help="List the snapshots that would be deleted; delete nothing.")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def snapshot_purge_cmd(ctx, provider, dry_run, store_root) -> None:
    """Delete every held snapshot of one provider, by hand."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.snapshot_purge import PurgeRefused, purge

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        paths = purge(provider, root=root, dry_run=dry_run)
    except PurgeRefused as exc:
        click.echo(f"snapshot-purge: {exc}", err=True)
        ctx.exit(2)
        return
    verb = "would delete" if dry_run else "deleted"
    for path in paths:
        click.echo(f"{verb} {path}")
    if not paths:
        click.echo(f"no {provider} snapshots under {root}")


@click.command("snapshot-refresh")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def snapshot_refresh_cmd(ctx, store_root) -> None:
    """Extend the month-end universe and return-panel snapshots to the latest complete month, by hand."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.snapshot_refresh import RefreshRefused, refresh

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        names = refresh(root=root)
    except RefreshRefused as exc:
        click.echo(f"snapshot-refresh: {exc}", err=True)
        ctx.exit(2)
        return
    for name in names:
        click.echo(f"saved {name}")
    if not names:
        click.echo(f"snapshot-refresh: up to date; no complete month to add under {root}")


@click.command("feature-panel")
@click.option("--end-month", "end_month", default=None, help="Last formation month YYYY-MM (required).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.pass_context
def feature_panel_cmd(ctx, end_month, store_root, registry_path) -> None:
    """Build the leak-safe month-end feature panel from the saved universe and return panel."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.experiment_registry import ExperimentRegistry
    from ai_sema.feature_panel import FeaturePanelRefused, build_and_save

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        name = build_and_save(end_month=end_month, root=root, registry=ExperimentRegistry(registry_path))
    except FeaturePanelRefused as exc:
        click.echo(f"feature-panel: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(f"saved {name}")


@click.command("daily-panel")
@click.option("--start", default=None, help="First date YYYY-MM-DD (required).")
@click.option("--end", default=None, help="Last date YYYY-MM-DD (required).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.pass_context
def daily_panel_cmd(ctx, start, end, store_root, registry_path) -> None:
    """Build the survivorship-free daily price panel from the SEP bulk export, off unless AI_SEMA_DAILY_PANEL is on."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.daily_panel import DailyPanelRefused, build_and_save
    from ai_sema.experiment_registry import ExperimentRegistry

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        name = build_and_save(start=start, end=end, root=root, registry=ExperimentRegistry(registry_path))
    except DailyPanelRefused as exc:
        click.echo(f"daily-panel: {exc}", err=True)
        ctx.exit(2)
        return
    click.echo(f"saved {name}")


@click.command("score-panel")
@click.option("--end-month", "end_month", default=None, help="Last scored formation month YYYY-MM (default 2017-11; cannot pass the 2017-12 realised cap).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def score_panel_cmd(ctx, end_month, store_root) -> None:
    """Train walk-forward ridge, boosted-tree, boosted-ranker and MLP-ensemble scores on the saved feature panel, by hand."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.score_trainer import (
        DEFAULT_END_MONTH,
        ScoreTrainerRefused,
        build_and_save,
    )

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        name = build_and_save(end_month=DEFAULT_END_MONTH if end_month is None else end_month, root=root)
    except ScoreTrainerRefused as exc:
        click.echo("score-panel: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    click.echo(f"saved {name}")


@click.command("search-loop")
@click.option("--registry", "registry_path", default=None, help="Trial registry file (required; the default registry is refused).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--family", "families", multiple=True, help="Walk-forward family to search; repeatable (default all).")
@click.option("--per-family", "per_family", type=int, default=3, help="Candidates per family (default 3).")
@click.pass_context
def search_loop_cmd(ctx, registry_path, store_root, families, per_family) -> None:
    """Search walk-forward candidates over 2004-01..2012-11, off unless AI_SEMA_SEARCH_LOOP is on."""
    from pathlib import Path

    from ai_sema import score_evaluator, score_trainer, snapshot_store
    from ai_sema.search_loop import SearchRefused, run_from_store

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        result = run_from_store(registry_path, root, tuple(families), per_family)
    except (SearchRefused, score_trainer.ScoreTrainerRefused, score_evaluator.EvaluationRefused) as exc:
        click.echo("search-loop: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    champion = result.champion.family if result.champion else "none"
    click.echo(f"trials {len(result.steps)}; outcome {result.outcome.action} ({result.outcome.reason}); champion {champion}")


@click.command("final-readiness")
@click.argument("request_file")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.option("--holdout-policy", "policy_path", default=None, help="Holdout policy file (default holdout_policy.json).")
@click.pass_context
def final_readiness_cmd(ctx, request_file, store_root, registry_path, policy_path) -> None:
    """Check by hand whether a final evaluation request is ready; read-only, computes no result, writes nothing."""
    from pathlib import Path

    from ai_sema import holdout, snapshot_store
    from ai_sema.experiment_registry import ExperimentRegistry
    from ai_sema.final_readiness import check, render

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    policy = holdout.DEFAULT_POLICY_PATH if policy_path is None else Path(policy_path)
    try:
        result = check(Path(request_file), snapshot_root=root, registry=ExperimentRegistry(registry_path), holdout_policy_path=policy)
    except holdout.HoldoutPolicyError as exc:
        click.echo(f"final-readiness: {exc}", err=True)
        ctx.exit(2)
        return
    for line in render(result):
        click.echo(line)
    if not result.ready:
        ctx.exit(1)


@click.command("snapshot-fingerprint")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--universe", "universe_name", default=None, help="Universe snapshot name; give with --panel to list universe tickers missing from the panel.")
@click.option("--panel", "panel_name", default=None, help="Return-panel snapshot name; give with --universe.")
@click.pass_context
def snapshot_fingerprint_cmd(ctx, store_root, universe_name, panel_name) -> None:
    """List every held snapshot's fingerprint, by hand; read-only, writes nothing."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.snapshot_fingerprint import USAGE, FingerprintRefused, fingerprints, missing_tickers, render, render_missing

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    if (universe_name is None) != (panel_name is None):
        click.echo(f"snapshot-fingerprint: usage: {USAGE}", err=True)
        ctx.exit(2)
        return
    for line in render(fingerprints(root), root):
        click.echo(line)
    if universe_name is None:
        return
    try:
        missing = missing_tickers(universe_name, panel_name, root)
    except FingerprintRefused as exc:
        click.echo(f"snapshot-fingerprint: {exc}", err=True)
        ctx.exit(2)
        return
    for line in render_missing(universe_name, panel_name, missing):
        click.echo(line)


@click.command("month-end-rebuild")
@click.option("--month-end", "month_end", default=None, help="End of the last complete calendar month, YYYY-MM-DD (required).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.option("--resume", "resume", is_flag=True, default=False, help="Keep finished one-year downloads under state/rebuild-downloads and reuse them and today's universe snapshot on a rerun.")
@click.pass_context
def month_end_rebuild_cmd(ctx, month_end, store_root, resume) -> None:
    """Rebuild the month-end universe, then the return panel, once from scratch, by hand."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.month_end_rebuild import RebuildRefused, rebuild

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        names = rebuild(month_end, root=root, resume=resume)
    except RebuildRefused as exc:
        click.echo("month-end-rebuild: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    for name in names:
        click.echo(f"saved {name}")


@click.command("postmortem-audit")
@click.option("--question", "question_path", required=True, help="Question file (JSON object), registered beforehand under hypothesis postmortem-audit-questions.")
@click.option("--request", "request_path", required=True, help="Recorded run configuration: the runner's stock-momentum-basket request file.")
@click.option("--tickers", "tickers_path", required=True, help="Revised-ticker list, one per line.")
@click.option("--store-root", "store_root", default=None, help="Directory holding the recorded panel and universe snapshots named in the request (default state/snapshots).")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.option("--holdout-policy", "policy_path", default=None, help="Holdout policy file (default holdout_policy.json).")
@click.pass_context
def postmortem_audit_cmd(ctx, question_path, request_path, tickers_path, store_root, registry_path, policy_path) -> None:
    """Read-only post-mortem audit: revised-ticker exposure, delisting-haircut counts and drifted turnover; counts and percentages only, writes nothing."""
    from pathlib import Path

    from ai_sema import holdout, snapshot_store
    from ai_sema.experiment_registry import ExperimentRegistry
    from ai_sema.postmortem_audit import NAME, AuditRefused, audit

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    policy = holdout.DEFAULT_POLICY_PATH if policy_path is None else Path(policy_path)
    try:
        lines = audit(
            Path(question_path), Path(request_path), Path(tickers_path),
            snapshot_root=root, registry=ExperimentRegistry(registry_path), holdout_policy_path=policy,
        )
    except AuditRefused as exc:
        click.echo(f"{NAME}: {exc.reason}: {exc.detail}", err=True)
        ctx.exit(2)
        return
    for line in lines:
        click.echo(line)


@click.command("composite-shadow")
@click.option("--month", "months", multiple=True, help="Formation month YYYY-MM inside 2018-01..2026-09; repeatable (default every block month in the feature panel).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def composite_shadow_cmd(ctx, months, store_root) -> None:
    """Read-only learned-ranker kill test: unfitted equal-weight composite vs the momentum input; writes nothing."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.composite_shadow import NAME, ShadowRefused, render_report, run_from_store

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        result = run_from_store(root, tuple(months))
    except ShadowRefused as exc:
        click.echo(f"{NAME}: {exc.reason}: {exc.detail}", err=True)
        ctx.exit(2)
        return
    for line in render_report(result):
        click.echo(line)


@click.command("confirmation-promote")
@click.option("--family", required=True, help="Champion walk-forward family (one of score_trainer.FAMILIES).")
@click.option("--feature", "features", multiple=True, help="Feature column; repeatable (default all).")
@click.option("--depth", type=int, default=None)
@click.option("--learning-rate", "learning_rate", type=float, default=None)
@click.option("--regularisation", type=float, default=None)
@click.option("--seed", type=int, default=None)
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def confirmation_promote_cmd(ctx, family, features, depth, learning_rate, regularisation, seed, registry_path, store_root) -> None:
    """Promote one champion configuration to the 2013-2017 confirmation block; budget of six; on by default."""
    from pathlib import Path

    from ai_sema import (
        confirmation_promotion,
        score_evaluator,
        score_trainer,
        snapshot_store,
    )
    from ai_sema.confirmation_promotion import BLOCK, BUDGET, NAME, PromotionRefused

    settings = {
        k: v
        for k, v in (("depth", depth), ("learning_rate", learning_rate), ("regularisation", regularisation), ("seed", seed))
        if v is not None
    }
    if features:
        settings["features"] = tuple(features)
    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        config = score_trainer.training_config(family, **settings)
        result = confirmation_promotion.run_from_store(registry_path, root, config)
    except (PromotionRefused, score_trainer.ScoreTrainerRefused, score_evaluator.EvaluationRefused) as exc:
        click.echo(f"{NAME}: " + " ".join(str(exc).split()), err=True)
        ctx.exit(2)
        return
    click.echo(f"record {result.record_id} run {result.run_id} config {result.config_digest[:12]}")
    click.echo(f"read block {BLOCK}: formation {result.months[0]}..{result.months[-1]}")
    click.echo(f"promotion {result.promotion} of {BUDGET}; trial count {result.trial_count}; bar {result.bar:.2f}")
    click.echo(f"rank_ic_mean {result.rank_ic_mean}; rank_ic_t {result.rank_ic_t}; verdict {result.verdict}")


@click.command("block-reads")
@click.option("--registry", "registry_path", default=None, help="Registry file (default ~/.ai_sema/experiments.jsonl).")
@click.pass_context
def experiments_block_reads_cmd(ctx, registry_path) -> None:
    """List which recorded runs have read the 2013-2017 confirmation block; read-only."""
    from ai_sema.confirmation_promotion import BLOCK, block_reads
    from ai_sema.experiment_registry import ExperimentRegistry, RecordError

    try:
        reads = block_reads(ExperimentRegistry(registry_path))
    except RecordError as exc:
        click.echo(f"experiments: {exc}")
        ctx.exit(2)
        return
    if not reads:
        click.echo("no experiment records")
        return
    for r in reads:
        click.echo(f"{r.record_id}  {r.hypothesis_id}  {'read' if r.read_block else 'not-read'} {BLOCK}")


@click.command("trend-settings-check")
@click.option("--start", default=None, help="First price month YYYY-MM (default 2007-04).")
@click.option("--end", default=None, help="Last price month YYYY-MM (default 2026-06).")
@click.option("--store-root", "store_root", default=None, help="Snapshot store root (default state/snapshots).")
@click.pass_context
def trend_settings_check_cmd(ctx, start, end, store_root) -> None:
    """Test the trend book's lookback, volatility window and cap without hindsight; read-only, changes nothing."""
    from pathlib import Path

    from ai_sema import snapshot_store
    from ai_sema.trend_settings_check import (
        DEFAULT_END,
        DEFAULT_START,
        NAME,
        SettingsCheckRefused,
        run_from_store,
    )

    root = snapshot_store.DEFAULT_ROOT if store_root is None else Path(store_root)
    try:
        lines = run_from_store(start or DEFAULT_START, end or DEFAULT_END, root)
    except SettingsCheckRefused as exc:
        click.echo(f"{NAME}: {exc}", err=True)
        ctx.exit(2)
        return
    for line in lines:
        click.echo(line)


cli.add_command(track_report)
cli.add_command(trend_record_cmd)
cli.add_command(trend_book_cmd)
cli.add_command(trend_send_cmd)
cli.add_command(daily_summary_cmd)
experiments_cmd.add_command(experiments_list_cmd)
experiments_cmd.add_command(experiments_show_cmd)
experiments_cmd.add_command(experiments_count_cmd)
experiments_cmd.add_command(experiments_block_reads_cmd)
cli.add_command(experiments_cmd)
cli.add_command(universe_snapshot_cmd)
cli.add_command(listing_metadata_cmd)
cli.add_command(return_panel_cmd)
cli.add_command(stock_basket_cmd)
cli.add_command(snapshot_purge_cmd)
cli.add_command(snapshot_refresh_cmd)
cli.add_command(feature_panel_cmd)
cli.add_command(daily_panel_cmd)
cli.add_command(score_panel_cmd)
cli.add_command(evaluate_trials)
cli.add_command(search_loop_cmd)
cli.add_command(final_readiness_cmd)
cli.add_command(snapshot_fingerprint_cmd)
cli.add_command(month_end_rebuild_cmd)
cli.add_command(postmortem_audit_cmd)
cli.add_command(composite_shadow_cmd)
cli.add_command(confirmation_promote_cmd)
cli.add_command(trend_settings_check_cmd)
