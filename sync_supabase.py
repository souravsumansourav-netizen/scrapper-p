import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from scraper import extract_product
from scraper.sku_resolver import ResolverBlockedError, resolve_tanishq_url

IST = timezone(timedelta(hours=5, minutes=30))
STALE_RUNNING_MINUTES = 30
RETRY_DELAY_SECONDS = 3.0

# Tanishq's firewall temporarily blocks a server that sends too many requests. Go slowly,
# and when a run of SKUs in a row comes back blocked, pause; if it is still blocked after
# the pauses, stop so the workflow can start again on a different GitHub server.
PACE_SECONDS = (4.0, 8.0)  # wait between SKUs
BLOCK_STREAK_LIMIT = 8  # blocked SKUs in a row before pausing
BLOCK_COOLDOWN_MINUTES = 15
MAX_COOLDOWNS = 2
CRASH_STREAK_LIMIT = 5  # unexpected errors in a row (e.g. Supabase down) before giving up
MIN_SUCCESS_RATE = 0.2  # below this (with enough SKUs tried) the run counts as blocked
MIN_TRIED_FOR_RATE = 20
EXIT_BLOCKED = 2  # tells the workflow to retry on a new server
BLOCK_MARKERS = ("http 403", "http 429", "no price found on page")


def _is_blocked(payload: Dict[str, Any]) -> bool:
    """A refused request (403/429) or a page with no price, which is what the block page looks like."""
    if payload.get("scrape_status") != "error":
        return False
    err = (payload.get("scrape_error") or "").lower()
    return any(marker in err for marker in BLOCK_MARKERS)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_noon_ist_utc() -> datetime:
    now_ist = datetime.now(IST)
    noon_ist = now_ist.replace(hour=12, minute=0, second=0, microsecond=0)
    return noon_ist.astimezone(timezone.utc)


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        cleaned = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _get_supabase_client() -> Any:
    from supabase import create_client

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in environment.")
    return create_client(url, key)


def _reset_stale_running(client: Any) -> int:
    """Reset any `running` rows older than 30 minutes back to `queued`."""
    cutoff_utc = datetime.now(timezone.utc) - timedelta(minutes=STALE_RUNNING_MINUTES)
    running_resp = (
        client.table("sku_market_data")
        .select("*")
        .eq("scrape_status", "running")
        .execute()
    )
    reset_count = 0
    for row in running_resp.data or []:
        code = (row.get("sku_code") or "").strip().upper()
        if not code:
            continue
        ts_dt = (
            _parse_iso(row.get("updated_at"))
            or _parse_iso(row.get("scraped_at"))
            or _parse_iso(row.get("created_at"))
        )
        if ts_dt is not None and ts_dt < cutoff_utc:
            client.table("sku_market_data").update({"scrape_status": "queued"}).eq("sku_code", code).execute()
            reset_count += 1
    return reset_count


def _collect_queued_skus(client: Any) -> List[Dict[str, Optional[str]]]:
    """Return deduplicated list of {sku_code, product_url} where scrape_status = 'queued'."""
    targets: Dict[str, Optional[str]] = {}

    queued_rows = _fetch_all(
        client, "sku_market_data", "sku_code, product_url", lambda q: q.eq("scrape_status", "queued")
    )
    for row in queued_rows:
        code = (row.get("sku_code") or "").strip().upper()
        if code and code not in targets:
            targets[code] = row.get("product_url")

    return [{"sku_code": code, "product_url": url} for code, url in targets.items()]


PAGE_SIZE = 1000  # Supabase returns at most 1,000 rows per request
LOOKUP_CHUNK = 200  # SKU codes per `in` lookup, keeps request URLs short

# Intelligence SKUs worth keeping fresh: every tier except Low Potential, plus the
# top of each category. ~1,000-1,500 SKUs; all 13k would take ~25h at ~7s per SKU.
INTEL_TIERS = ("Proven Winner", "Rising Star", "Fading Winner", "Hidden Gem", "Watchlist")
INTEL_TOP_PER_CATEGORY = 50


def _fetch_all(client: Any, table: str, columns: str, apply_filters=None) -> List[Dict[str, Any]]:
    """Read every matching row, page by page (a single select stops at 1,000 rows)."""
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        query = client.table(table).select(columns)
        if apply_filters is not None:
            query = apply_filters(query)
        batch = query.order("sku_code").range(offset, offset + PAGE_SIZE - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE


def _market_rows(client: Any, codes: List[str]) -> Dict[str, Dict[str, Any]]:
    """Look up sku_market_data for many codes in small chunks."""
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(codes), LOOKUP_CHUNK):
        resp = (
            client.table("sku_market_data")
            .select("sku_code, product_url, scraped_at, scrape_status, price, stock_status")
            .in_("sku_code", codes[i : i + LOOKUP_CHUNK])
            .execute()
        )
        for r in resp.data or []:
            code = (r.get("sku_code") or "").strip().upper()
            if code:
                out[code] = r
    return out


def _last_noon_ist_utc() -> datetime:
    """Most recent 12:00 PM IST that has already passed (a late run after midnight
    should not treat everything scraped yesterday afternoon as stale)."""
    noon = _today_noon_ist_utc()
    return noon if datetime.now(timezone.utc) >= noon else noon - timedelta(days=1)


def _stale_targets(client: Any, codes: List[str], cutoff_utc: datetime) -> List[Dict[str, Optional[str]]]:
    """Codes with no data yet, or scraped before the cutoff. No-data first, then oldest first.

    A SKU whose only scrape failed (e.g. blocked) has a scraped_at but no price or stock;
    it still counts as having no data, so a retry run picks it up the same day.
    """
    market = _market_rows(client, codes)
    never, stale = [], []
    for code in codes:
        row = market.get(code)
        scraped_dt = _parse_iso(row.get("scraped_at")) if row else None
        item = {"sku_code": code, "product_url": row.get("product_url") if row else None}
        no_data = bool(row) and row.get("scrape_status") == "error" and row.get("price") is None and (
            row.get("stock_status") in (None, "unknown")
        )
        if scraped_dt is None or no_data:
            never.append(item)
        elif scraped_dt < cutoff_utc:
            stale.append((scraped_dt, item))
    stale.sort(key=lambda t: t[0])
    return never + [item for _, item in stale]


def _dedupe_codes(rows: List[Dict[str, Any]]) -> List[str]:
    return list(dict.fromkeys(
        code for code in ((r.get("sku_code") or "").strip().upper() for r in rows) if code
    ))


def _collect_intel_codes(client: Any) -> List[str]:
    """Intelligence SKUs to keep fresh: non-Low-Potential tiers plus each category's top N."""
    try:
        rows = _fetch_all(client, "sku_intelligence_scores", "sku_code, tier, category_rank")
    except Exception as exc:  # noqa: BLE001 - intelligence tables may not exist yet
        print(f"(skipping intelligence SKUs: {exc})")
        return []
    wanted = [
        r for r in rows
        if r.get("tier") in INTEL_TIERS
        or (r.get("category_rank") is not None and int(r["category_rank"]) <= INTEL_TOP_PER_CATEGORY)
    ]
    return _dedupe_codes(wanted)


def _collect_daily_skus(client: Any, include_intel: bool = True) -> List[Dict[str, Optional[str]]]:
    """Untriaged Triage SKUs first, then priority Intelligence SKUs, each not scraped since the last 12:00 PM IST."""
    cutoff_utc = _last_noon_ist_utc()

    untriaged_codes = _dedupe_codes(
        _fetch_all(client, "skus", "sku_code", lambda q: q.eq("triaged", False))
    )
    targets = _stale_targets(client, untriaged_codes, cutoff_utc) if untriaged_codes else []
    print(f"Triage: {len(untriaged_codes)} untriaged SKU(s), {len(targets)} due for scraping.")

    if include_intel:
        in_triage = set(untriaged_codes)
        intel_codes = [c for c in _collect_intel_codes(client) if c not in in_triage]
        intel_targets = _stale_targets(client, intel_codes, cutoff_utc) if intel_codes else []
        print(f"Intelligence: {len(intel_codes)} priority SKU(s), {len(intel_targets)} due for scraping.")
        targets.extend(intel_targets)

    return targets


def _format_scrape_error(extracted: Dict[str, Any]) -> str:
    """Return a specific, diagnostic error reason for failed extractions."""
    raw_err = (extracted.get("error") or "").strip()
    if raw_err:
        lower = raw_err.lower()
        if "http 403" in lower:
            return f"HTTP 403 blocked ({raw_err})"
        if "http 429" in lower:
            return f"HTTP 429 rate-limited ({raw_err})"
        if "timeout" in lower or "timed out" in lower:
            return f"Playwright timeout ({raw_err})"
        return raw_err

    if extracted.get("price") is None:
        return "No price found on page"
    return "No stock or price data extracted"


def _attempt_scrape(sku_code: str, cached_url: Optional[str]) -> Dict[str, Any]:
    """Run one attempt of SKU URL resolution + product extraction."""
    try:
        product_url = cached_url or resolve_tanishq_url(sku_code)
    except ResolverBlockedError as exc:
        return {
            "sku_code": sku_code,
            "product_url": None,
            "price": None,
            "currency": None,
            "stock_status": "unknown",
            "scrape_status": "error",
            "scrape_error": str(exc),
            "scraped_at": _utc_now_iso(),
        }

    if not product_url:
        return {
            "sku_code": sku_code,
            "product_url": None,
            "price": None,
            "currency": None,
            "stock_status": "not_found",
            "scrape_status": "done",
            "scrape_error": None,
            "scraped_at": _utc_now_iso(),
        }

    extracted = extract_product(product_url)
    err = extracted.get("error")
    has_core = extracted.get("price") is not None or extracted.get("stock_status") != "unknown"
    is_done = has_core and not err
    return {
        "sku_code": sku_code,
        "product_url": product_url,
        "price": extracted.get("price"),
        "currency": extracted.get("currency"),
        "stock_status": extracted.get("stock_status", "unknown"),
        "scrape_status": "done" if is_done else "error",
        "scrape_error": None if is_done else _format_scrape_error(extracted),
        "scraped_at": _utc_now_iso(),
    }


def _has_existing_good_data(client: Any, sku_code: str) -> bool:
    """Return True if sku_market_data already has a non-null price or resolved stock_status."""
    resp = (
        client.table("sku_market_data")
        .select("price, stock_status")
        .eq("sku_code", sku_code)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return False
    row = rows[0]
    return row.get("price") is not None or row.get("stock_status") not in (None, "unknown")


def _process_sku(
    sku_code: str,
    cached_url: Optional[str],
    client: Optional[Any],
    dry_run: bool,
) -> Dict[str, Any]:
    if not dry_run and client is not None:
        client.table("sku_market_data").upsert(
            {"sku_code": sku_code, "scrape_status": "running"},
            on_conflict="sku_code",
        ).execute()

    payload = _attempt_scrape(sku_code, cached_url)

    # Automatic 1x retry after 3s on transient error (not when blocked: retrying at once
    # only adds requests while the firewall is refusing them)
    if payload["scrape_status"] == "error" and not _is_blocked(payload):
        time.sleep(RETRY_DELAY_SECONDS)
        payload = _attempt_scrape(sku_code, cached_url)

    if not dry_run and client is not None:
        if payload["scrape_status"] == "error" and _has_existing_good_data(client, sku_code):
            # Preserve existing price, currency, stock_status, product_url, and scraped_at.
            client.table("sku_market_data").update(
                {
                    "scrape_status": "error",
                    "scrape_error": payload["scrape_error"],
                }
            ).eq("sku_code", sku_code).execute()
        else:
            client.table("sku_market_data").upsert(payload, on_conflict="sku_code").execute()
            if payload["scrape_status"] == "done":
                _record_snapshot(client, payload)

    return payload


def _record_snapshot(client: Any, payload: Dict[str, Any]) -> None:
    """Append price/stock to sku_market_snapshots so history builds up for the intelligence model.

    Never fails the scrape: if the table is missing (migration 0020 not applied) we just log.
    """
    try:
        client.table("sku_market_snapshots").insert(
            {
                "sku_code": payload["sku_code"],
                "scraped_at": payload["scraped_at"],
                "price": payload.get("price"),
                "currency": payload.get("currency"),
                "stock_status": payload.get("stock_status"),
            }
        ).execute()
    except Exception as exc:  # noqa: BLE001
        print(f"  (snapshot not recorded for {payload['sku_code']}: {exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Tanishq product market data with Supabase.")
    parser.add_argument(
        "--mode",
        choices=["queued", "daily"],
        default="queued",
        help="Sync mode: 'queued' (only scrape_status='queued') or 'daily' (stale untriaged SKUs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run SKU -> URL -> extract_product locally without reading/writing Supabase.",
    )
    parser.add_argument(
        "--skus",
        type=str,
        default="",
        help="Comma-separated SKU codes (used with --dry-run).",
    )
    parser.add_argument(
        "--no-intel",
        action="store_true",
        help="Daily mode: scrape Triage SKUs only, skip priority Intelligence SKUs.",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=330.0,
        help="Stop starting new scrapes after this many minutes (GitHub jobs are killed at 360).",
    )
    args = parser.parse_args()

    if args.dry_run:
        raw_skus = [s.strip().upper() for s in args.skus.split(",") if s.strip()]
        if not raw_skus:
            print("Provide --skus when using --dry-run (e.g. --skus 501002SFSAAA2A,50D3PTSBGAAA09)", file=sys.stderr)
            sys.exit(1)
        deduped = list(dict.fromkeys(raw_skus))
        results = []
        for idx, code in enumerate(deduped):
            if idx > 0:
                time.sleep(random.uniform(1.5, 3.0))
            results.append(_process_sku(code, None, None, dry_run=True))
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    client = _get_supabase_client()
    reset_count = _reset_stale_running(client)
    if reset_count:
        print(f"Reset {reset_count} stale 'running' SKU(s) back to 'queued'.")

    targets = (
        _collect_queued_skus(client)
        if args.mode == "queued"
        else _collect_daily_skus(client, include_intel=not args.no_intel)
    )
    print(f"[mode={args.mode}] Found {len(targets)} unique SKU(s) to process.")

    # Stop cleanly before GitHub's 6-hour job limit; tomorrow's run picks up the rest
    # (never-scraped and oldest first).
    deadline = time.monotonic() + args.max_minutes * 60
    counts = {"done": 0, "blocked": 0, "error": 0, "crashed": 0}
    block_streak = crash_streak = cooldowns = 0
    blocked_codes: List[str] = []
    stop_reason = ""
    for idx, item in enumerate(targets, start=1):
        if time.monotonic() >= deadline:
            stop_reason = f"time budget of {args.max_minutes:.0f} min reached"
            print(f"Time budget reached; {len(targets) - idx + 1} SKU(s) left for the next run.")
            break
        if idx > 1:
            time.sleep(random.uniform(*PACE_SECONDS))
        code = item["sku_code"]
        print(f"[{idx}/{len(targets)}] Processing {code}...")
        try:
            res = _process_sku(code, item.get("product_url"), client, dry_run=False)
        except Exception as exc:  # noqa: BLE001 - one bad SKU must not end the whole run
            counts["crashed"] += 1
            crash_streak += 1
            print(f"  -> crashed: {type(exc).__name__}: {exc}")
            if crash_streak >= CRASH_STREAK_LIMIT:
                stop_reason = f"{crash_streak} unexpected errors in a row"
                break
            continue
        crash_streak = 0
        print(
            f"  -> status={res['scrape_status']} price={res['price']} "
            f"stock={res['stock_status']} url={res['product_url']}"
        )

        if res["scrape_status"] == "done":
            counts["done"] += 1
            block_streak = 0
            continue
        if not _is_blocked(res):
            counts["error"] += 1
            continue

        counts["blocked"] += 1
        blocked_codes.append(code)
        block_streak += 1
        if block_streak < BLOCK_STREAK_LIMIT:
            continue
        if cooldowns >= MAX_COOLDOWNS:
            stop_reason = f"still blocked after {cooldowns} pause(s)"
            print(f"Blocked by the site; stopping so the workflow can retry on a new server.")
            break
        cooldowns += 1
        block_streak = 0
        print(f"{BLOCK_STREAK_LIMIT} SKUs blocked in a row; pausing {BLOCK_COOLDOWN_MINUTES} min "
              f"(pause {cooldowns}/{MAX_COOLDOWNS}).")
        time.sleep(BLOCK_COOLDOWN_MINUTES * 60)

    tried = sum(counts.values())
    low_success = tried >= MIN_TRIED_FOR_RATE and counts["done"] / tried < MIN_SUCCESS_RATE
    blocked = stop_reason.startswith("still blocked") or (low_success and counts["blocked"] > counts["error"])
    crashed = stop_reason.endswith("in a row") and not blocked

    summary = (
        f"Scrape summary: {tried} of {len(targets)} SKU(s) tried - {counts['done']} done, "
        f"{counts['blocked']} blocked by the site, {counts['error']} other errors, "
        f"{counts['crashed']} crashed. Pauses used: {cooldowns}."
        + (f" Stopped: {stop_reason}." if stop_reason else "")
    )
    print(summary)
    _write_github_summary(summary, blocked)

    if blocked:
        if args.mode == "queued":
            # Put blocked requests back in the queue so the retry run scrapes them.
            _requeue(client, blocked_codes)
        _set_github_output("blocked", "true")
        sys.exit(EXIT_BLOCKED)
    if crashed:
        sys.exit(1)


def _requeue(client: Any, codes: List[str]) -> None:
    for i in range(0, len(codes), LOOKUP_CHUNK):
        try:
            client.table("sku_market_data").update({"scrape_status": "queued"}).in_(
                "sku_code", codes[i : i + LOOKUP_CHUNK]
            ).execute()
        except Exception as exc:  # noqa: BLE001
            print(f"(could not re-queue blocked SKUs: {exc})")


def _write_github_summary(summary: str, blocked: bool) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"### Scrape SKUs\n\n{summary}\n")
        if blocked:
            fh.write("\n**Tanishq blocked this server.** A retry on a new server is started if attempts remain.\n")


def _set_github_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


if __name__ == "__main__":
    main()
