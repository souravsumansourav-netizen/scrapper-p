"""Read the whole tanishq.co.in jewellery catalogue from its category listing pages.

Each listing request returns up to 200 product tiles, and every tile carries the
site's own analytics data (SKU, name, price, category, brand, stock status...).
So the full catalogue (~14k products) is about 70 requests, not one per product.
"""
import html
import json
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from curl_cffi import requests as curl_requests

GRID_URL = "https://www.tanishq.co.in/on/demandware.store/Sites-Tanishq-Site/en_IN/Search-UpdateGrid"
ALL_JEWELLERY_CGID = "tq-all-jewellery"
PAGE_SIZE = 200
MAX_PAGES = 300  # safety stop (60k products; the catalogue is ~42.5k incl. out of stock)
import os as _os

# Seconds between pages. GitHub servers get blocked sooner, so the workflow sets a slower pace.
PACE_SECONDS = (float(_os.environ.get("FEED_PACE_MIN", 3)), float(_os.environ.get("FEED_PACE_MAX", 6)))
RETRY_WAITS = (20, 60, 180)  # seconds to wait before each retry of a failed page
HEADERS = {
    "Accept": "text/html,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
    "X-Requested-With": "XMLHttpRequest",
}

_TILE_SPLIT = re.compile(r'(?=<div class="product-tile[\s"])')
_GTM = re.compile(r'data-gtmdata="([^"]+)"')
_HREF = re.compile(r'href="(https://www\.tanishq\.co\.in/product/[^"]+)"')
_IMG = re.compile(r'<img[^>]+src="([^"]+)"')


class ListingBlocked(Exception):
    """The site refused us (403/429/block page) even after retries."""


def _clean_image(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    url = html.unescape(url)
    return url.split("?")[0] + "?sw=480&sh=480"


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_tiles(page_html: str) -> List[Dict[str, Any]]:
    """Product dicts from one listing page."""
    products = []
    for chunk in _TILE_SPLIT.split(page_html)[1:]:
        head = chunk[: chunk.find(">") + 1]
        m = _GTM.search(head)
        if not m:
            continue
        try:
            d = json.loads(html.unescape(m.group(1)))
        except ValueError:
            continue
        sku = str(d.get("item_id") or "").strip().upper()
        if not sku:
            continue
        href = _HREF.search(chunk)
        img = _IMG.search(chunk)
        stock = str(d.get("stockStatus") or d.get("item_category4") or "").strip().lower()
        products.append({
            "sku_code": sku,
            "name": (d.get("item_name") or "").strip() or None,
            "brand": (d.get("item_brand") or "").strip() or None,
            "category": (d.get("item_category") or "").strip() or None,
            "gender": (d.get("item_category2") or "").strip() or None,
            "jewellery_type": (d.get("item_category3") or "").strip() or None,
            "metal_colour": (d.get("item_category5") or "").strip() or None,
            "karatage": (str(d.get("karatage") or "").strip() or None),
            "price_band": (d.get("priceRange") or "").strip() or None,
            "price": _to_float(d.get("price")),
            "currency": (d.get("currency") or "INR").strip(),
            "stock_status": "in_stock" if stock == "in stock" else ("out_of_stock" if "out" in stock else (stock or "unknown")),
            "product_url": html.unescape(href.group(1)) if href else None,
            "image_url": _clean_image(img.group(1) if img else None),
        })
    return products


def _get_page(start: int, cgid: str) -> Tuple[str, int]:
    params = {"cgid": cgid, "start": start, "sz": PAGE_SIZE}
    last_error = ""
    for attempt, wait in enumerate((0, *RETRY_WAITS)):
        if wait:
            print(f"  retrying page start={start} in {wait}s ({last_error})", flush=True)
            time.sleep(wait)
        try:
            resp = curl_requests.get(GRID_URL, params=params, headers=HEADERS, impersonate="chrome", timeout=60)
        except Exception as exc:  # noqa: BLE001 - network resets are common; retry
            last_error = f"{type(exc).__name__}: {exc}"[:200]
            continue
        if resp.status_code in (403, 429) or "Access Blocked" in resp.text[:5000]:
            last_error = f"HTTP {resp.status_code} (blocked)"
            continue
        if resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            continue
        return resp.text, resp.status_code
    raise ListingBlocked(f"page start={start} failed after retries: {last_error}")


# Tanishq lists in-stock products first (~4.7k of ~42.5k, in the first ~24 pages). In
# in-stock mode we stop once this many pages in a row have no in-stock product.
IN_STOCK_END_PAGES = 3


def fetch_catalog(
    cgid: str = ALL_JEWELLERY_CGID,
    max_pages: int = MAX_PAGES,
    start_offset: int = 0,
    in_stock_only: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], int, Optional[str], int]:
    """Products in the category from `start_offset` on, keyed by SKU.

    in_stock_only: stop after IN_STOCK_END_PAGES pages in a row with no in-stock product,
    i.e. once the in-stock section of the listing is over (~25 requests instead of ~213).

    Returns (products, pages_read, error, next_start). On a block part-way through, returns
    what was read so far with the error and the offset to resume from.
    """
    pages_without_stock = 0
    products: Dict[str, Dict[str, Any]] = {}
    start = start_offset
    for page in range(1, max_pages + 1):
        if page > 1:
            time.sleep(random.uniform(*PACE_SECONDS))
        try:
            page_html, _ = _get_page(start, cgid)
        except ListingBlocked as exc:
            return products, page - 1, str(exc), start
        tiles = parse_tiles(page_html)
        new = 0
        for p in tiles:
            if p["sku_code"] not in products:
                products[p["sku_code"]] = p
                new += 1
        print(f"page {page} start={start}: {len(tiles)} tiles, {new} new, {len(products)} total", flush=True)
        if not tiles:
            return products, page, None, start
        start += PAGE_SIZE
        if in_stock_only:
            pages_without_stock = 0 if any(t["stock_status"] == "in_stock" for t in tiles) else pages_without_stock + 1
            if pages_without_stock >= IN_STOCK_END_PAGES:
                print(f"In-stock section over ({IN_STOCK_END_PAGES} pages with none in stock).", flush=True)
                return products, page, None, start
    return products, max_pages, f"stopped at the {max_pages}-page limit; catalogue may be incomplete", start
