"""Refresh the Tanishq live feed in Supabase.

    python -m feed.run_feed            # read tanishq.co.in and save to Supabase
    python -m feed.run_feed --dry-run  # read and print a summary, write nothing

Every product listed under All Jewellery (Tanishq and Mia) is saved to
tanishq_feed_products with its price and stock. Changes since the last refresh are
written to tanishq_feed_events: new products, out of stock, back in stock, big price
changes, and products no longer listed. Coins, gift cards and other non-jewellery
items are skipped.

Exit codes: 0 ok, 2 blocked by the site (the workflow then retries on a new server).
"""
import argparse
import collections
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from feed import tanishq_listing
from feed.tanishq_listing import fetch_catalog

EXIT_BLOCKED = 2
PAGE = 1000
WRITE_CHUNK = 500
# A refresh must list at least this share of the products the last full refresh listed
# before missing products are marked delisted (protects against a half-finished read).
COMPLETE_SHARE = 0.9
# Gold prices move daily, so only log price changes at least this big.
PRICE_CHANGE_SHARE = 0.05

# Checked against category and jewellery type (broad) and the product name (narrow:
# "Bar Pendant" is jewellery, "Gold Bar" in the category is not).
NON_JEWELLERY_CATEGORY = re.compile(
    r"\b(coins?|gift\s*cards?|e-?gift|vouchers?|bars?|bullion|biscuits?|accessor(y|ies)|"
    r"jewell?ery\s*(box|cleaner|care)|cleaning|polish(ing)?\s*cloth|utensils?|idols?|frames?)\b",
    re.IGNORECASE,
)
NON_JEWELLERY_NAME = re.compile(r"\b(gift\s*cards?|e-?gift|vouchers?)\b", re.IGNORECASE)
NON_JEWELLERY_SKU_PREFIXES = ("600", "800", "EGC", "AMOUNTGC")


def is_jewellery(p: Dict[str, Any]) -> bool:
    sku = p["sku_code"]
    if sku.startswith(NON_JEWELLERY_SKU_PREFIXES):
        return False
    cat = " ".join(str(p.get(k) or "") for k in ("category", "jewellery_type"))
    return not (NON_JEWELLERY_CATEGORY.search(cat) or NON_JEWELLERY_NAME.search(p.get("name") or ""))


def brand_label(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    return "Mia" if "mia" in raw.lower() else ("Tanishq" if "tanishq" in raw.lower() else raw)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ts(value: Optional[str]) -> datetime:
    """Parse a Supabase or Python ISO timestamp (Python 3.9 is fussy about fractions)."""
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    m = re.match(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})", value)
    return datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}+00:00") if m else datetime.min.replace(tzinfo=timezone.utc)


def _client() -> Any:
    from supabase import create_client

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set.")
    return create_client(url, key)


def _fetch_existing(client: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for start in range(0, 10_000_000, PAGE):
        rows = (
            client.table("tanishq_feed_products")
            .select("sku_code, price, stock_status, first_seen_at, last_seen_at, stock_changed_at, last_in_stock_at")
            .order("sku_code")
            .range(start, start + PAGE - 1)
            .execute()
            .data
            or []
        )
        for r in rows:
            out[r["sku_code"]] = r
        if len(rows) < PAGE:
            return out
    return out


def _write(client: Any, table: str, rows: List[Dict[str, Any]], upsert: bool) -> None:
    for i in range(0, len(rows), WRITE_CHUNK):
        chunk = rows[i : i + WRITE_CHUNK]
        q = client.table(table)
        (q.upsert(chunk, on_conflict="sku_code") if upsert else q.insert(chunk)).execute()


def build_changes(
    seen: Dict[str, Dict[str, Any]],
    existing: Dict[str, Dict[str, Any]],
    run_id: Optional[int],
    now: str,
    complete: bool,
    chain_started: Optional[str] = None,
    mode: str = "full",
) -> tuple:
    """Rows to upsert, events to insert, products to mark delisted, and counts.

    A refresh can take several attempts (each resumes where the last was blocked). Once
    the last attempt finishes, products not seen since the first attempt began are:
      - full mode: delisted (the whole catalogue was read and they were not in it)
      - in-stock mode: marked out of stock if they were in stock (the whole in-stock
        section was read and they were not in it)
    Returns (rows, events, delisted, went_out, counts).
    """
    chain_start = _ts(chain_started or now)
    rows, events, delisted, went_out = [], [], [], []
    counts = collections.Counter()

    def event(sku: str, kind: str, old: Optional[Dict[str, Any]], new_status: str, new_price: Any) -> None:
        events.append({
            "run_id": run_id, "sku_code": sku, "event": kind, "at": now,
            "old_status": old.get("stock_status") if old else None, "new_status": new_status,
            "old_price": old.get("price") if old else None, "new_price": new_price,
        })

    for sku, p in seen.items():
        old = existing.get(sku)
        status = p["stock_status"]
        # Every row carries the same columns: bulk upserts take the column list from the first row.
        row = {
            **p, "last_seen_at": now, "last_run_id": run_id, "updated_at": now,
            "first_seen_at": (old or {}).get("first_seen_at") or now,
            "stock_changed_at": (old or {}).get("stock_changed_at") or now,
            "last_in_stock_at": now if status == "in_stock" else (old or {}).get("last_in_stock_at"),
        }
        counts[status] += 1
        if old is None:
            row.update(first_seen_at=now, stock_changed_at=now)
            counts["new"] += 1
            event(sku, "new", None, status, p["price"])
        else:
            old_status = old.get("stock_status")
            if old_status != status:
                row["stock_changed_at"] = now
                if old_status == "delisted":
                    kind = "relisted"
                elif status == "out_of_stock":
                    kind = "out_of_stock"
                else:
                    kind = "back_in_stock"
                counts[f"ev_{kind}"] += 1
                event(sku, kind, old, status, p["price"])
            old_price = old.get("price")
            if old_price and p["price"] and abs(float(p["price"]) - float(old_price)) / float(old_price) >= PRICE_CHANGE_SHARE:
                counts["price_change"] += 1
                event(sku, "price_change", old, status, p["price"])
        rows.append(row)

    if complete:
        for sku, old in existing.items():
            if sku in seen or _ts(old.get("last_seen_at")) >= chain_start:
                continue
            if mode == "full" and old.get("stock_status") != "delisted":
                counts["delisted"] += 1
                delisted.append(sku)
                event(sku, "delisted", old, "delisted", old.get("price"))
            elif mode == "instock" and old.get("stock_status") == "in_stock":
                counts["ev_out_of_stock"] += 1
                went_out.append(sku)
                event(sku, "out_of_stock", old, "out_of_stock", old.get("price"))
    return rows, events, delisted, went_out, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh the Tanishq live feed.")
    parser.add_argument("--dry-run", action="store_true", help="Read the site and print a summary; write nothing.")
    parser.add_argument("--mode", choices=["instock", "full"], default="instock",
                        help="instock: only the in-stock section (~25 pages, every 12 h); full: whole catalogue (daily).")
    parser.add_argument("--max-pages", type=int, default=300)
    parser.add_argument("--start", type=int, default=0, help="Listing offset to resume from (set by the retry).")
    parser.add_argument("--chain-started", default="", help="When the first attempt of this refresh began.")
    args = parser.parse_args()
    chain_started = args.chain_started or _now()

    client = None if args.dry_run else _client()
    run_id = None
    if client is not None:
        try:
            run_id = client.table("tanishq_feed_runs").insert({"status": "running", "mode": args.mode}).execute().data[0]["id"]
        except Exception:  # noqa: BLE001 - `mode` column arrives with migration 0027
            run_id = client.table("tanishq_feed_runs").insert({"status": "running"}).execute().data[0]["id"]

    # Proxies (if configured) are for the small in-stock refresh. The full read is ~8x
    # bigger, so it only uses them when FEED_PROXY_FULL=true (keeps free proxy plans in budget).
    if args.mode == "full" and os.environ.get("FEED_PROXY_FULL", "").lower() != "true":
        os.environ["FEED_USE_PROXY"] = "false"
    conn = tanishq_listing._connection()
    print(f"Connection: {conn.describe()}")
    if args.start:
        print(f"Resuming at listing offset {args.start} (refresh began {chain_started}).")
    raw, pages, error, next_start = fetch_catalog(
        max_pages=args.max_pages, start_offset=args.start, in_stock_only=args.mode == "instock"
    )
    seen: Dict[str, Dict[str, Any]] = {}
    skipped = collections.Counter()
    for sku, p in raw.items():
        if not is_jewellery(p):
            skipped[p.get("category") or "?"] += 1
            continue
        p["brand"] = brand_label(p.get("brand"))
        if p["stock_status"] not in ("in_stock", "out_of_stock"):
            skipped[f"stock={p['stock_status']}"] += 1
            continue
        seen[sku] = p

    by_status = collections.Counter(p["stock_status"] for p in seen.values())
    by_brand = collections.Counter(p.get("brand") for p in seen.values())
    print(f"Read {len(raw)} products in {pages} page(s); kept {len(seen)} jewellery "
          f"({dict(by_status)}), brands {dict(by_brand)}; skipped {sum(skipped.values())} {dict(skipped)}")
    if error:
        print(f"Stopped early: {error}")
    if conn.proxy_requests:
        print(f"Proxy use: {conn.proxy_usage()}")

    if args.dry_run:
        print(json.dumps(collections.Counter(p.get("category") for p in seen.values()).most_common(), indent=1))
        sys.exit(EXIT_BLOCKED if error and not seen else 0)

    now = _now()
    existing = _fetch_existing(client)
    listed_before = sum(1 for r in existing.values() if r.get("stock_status") != "delisted")
    seen_in_chain = len(seen) + sum(
        1 for sku, r in existing.items() if sku not in seen and _ts(r.get("last_seen_at")) >= _ts(chain_started)
    )
    if args.mode == "instock":
        # Reaching the end of the in-stock section is what makes this read complete.
        complete = error is None
    else:
        complete = error is None and seen_in_chain >= COMPLETE_SHARE * listed_before
    if error is None and not complete:
        print(f"Only {seen_in_chain} products vs {listed_before} last time; not marking missing ones delisted.")

    rows, events, delisted, went_out, counts = build_changes(
        seen, existing, run_id, now, complete, chain_started, args.mode
    )
    _write(client, "tanishq_feed_products", rows, upsert=True)
    for i in range(0, len(delisted), 200):
        client.table("tanishq_feed_products").update({
            "stock_status": "delisted", "stock_changed_at": now, "last_run_id": run_id, "updated_at": now,
        }).in_("sku_code", delisted[i : i + 200]).execute()
    for i in range(0, len(went_out), 200):
        client.table("tanishq_feed_products").update({
            "stock_status": "out_of_stock", "stock_changed_at": now, "last_run_id": run_id, "updated_at": now,
        }).in_("sku_code", went_out[i : i + 200]).execute()
    _write(client, "tanishq_feed_events", events, upsert=False)

    status = "ok" if complete else ("failed" if not seen else "partial")
    client.table("tanishq_feed_runs").update({
        "finished_at": _now(), "status": status, "pages": pages, "products_seen": len(seen),
        "in_stock": counts["in_stock"], "out_of_stock": counts["out_of_stock"],
        "new_products": counts["new"], "went_out_of_stock": counts["ev_out_of_stock"],
        "back_in_stock": counts["ev_back_in_stock"], "price_changes": counts["price_change"],
        "delisted": counts["delisted"], "error": error,
    }).eq("id", run_id).execute()

    summary = (f"Feed refresh ({args.mode}) {status}: {len(seen)} products ({counts['in_stock']} in stock, "
               f"{counts['out_of_stock']} out of stock); {counts['new']} new, "
               f"{counts['ev_out_of_stock']} went out of stock, "
               f"{counts['ev_back_in_stock']} back in stock, {counts['ev_relisted']} relisted, {counts['price_change']} price changes, "
               f"{counts['delisted']} delisted."
               + (f" Proxy use: {conn.proxy_usage()}." if conn.proxy_requests else ""))
    print(summary)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"### Tanishq feed\n\n{summary}\n" + (f"\nStopped early: {error}\n" if error else ""))
    if error:
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(f"blocked=true\nnext_start={next_start}\nchain_started={chain_started}\n")
        sys.exit(EXIT_BLOCKED)


if __name__ == "__main__":
    main()
