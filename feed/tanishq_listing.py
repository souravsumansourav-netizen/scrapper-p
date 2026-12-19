"""Read the whole tanishq.co.in jewellery catalogue from its category listing pages.

Each listing request returns up to 200 product tiles, and every tile carries the
site's own analytics data (SKU, name, price, category, brand, stock status...).
So the full catalogue (~42.5k products incl. out of stock) is ~213 requests, and the
in-stock section ~27, not one request per product.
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


# --- Proxy fallback -------------------------------------------------------------------
# Tanishq's firewall refuses GitHub's servers. When FEED_PROXY_LIST is set (a GitHub
# secret: one proxy per line, as Webshare lists them, `host:port:username:password`, or
# full `http://user:pass@host:port` URLs), a blocked request is retried through the
# proxies, rotating to the next one whenever a proxy is refused too. Once the direct
# connection has been blocked in a run, the rest of the run goes through the proxies.
# Credentials are never printed; proxies are referred to by number.

def _parse_proxies(raw: str) -> List[str]:
    out = []
    for line in re.split(r"[\n,]+", raw or ""):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "://" in line:
            out.append(line)
            continue
        parts = line.split(":")
        if len(parts) == 4:
            host, port, user, password = parts
            out.append(f"http://{user}:{password}@{host}:{port}")
        elif len(parts) == 2:
            out.append(f"http://{line}")
    return out


class _Connection:
    """Direct first; proxies after the first block. Tracks rough data used via proxies."""

    def __init__(self) -> None:
        self.proxies = _parse_proxies(_os.environ.get("FEED_PROXY_LIST", ""))
        self.allow_proxy = bool(self.proxies) and _os.environ.get("FEED_USE_PROXY", "true").lower() != "false"
        self.via_proxy = _os.environ.get("FEED_PROXY_FIRST", "").lower() == "true" and self.allow_proxy
        self.next_proxy = random.randrange(len(self.proxies)) if self.proxies else 0
        self.dead: set = set()
        self.strikes: Dict[int, int] = {}  # refusals per proxy; rotating proxies get a new IP each try
        self.proxy_bytes = 0  # decoded bytes received through proxies
        self.proxy_requests = 0
        self.proxy_cap_bytes = int(float(_os.environ.get("FEED_PROXY_MAX_MB", 60)) * 1024 * 1024 * WIRE_RATIO)

    def describe(self) -> str:
        if not self.proxies:
            return "direct only (no FEED_PROXY_LIST)"
        if not self.allow_proxy:
            return f"direct only ({len(self.proxies)} proxies available but not used in this mode)"
        return f"direct, then {len(self.proxies)} proxies if blocked"

    def proxy_usage(self) -> str:
        mb = self.proxy_bytes / WIRE_RATIO / 1024 / 1024
        return f"{self.proxy_requests} request(s) via proxy, ~{mb:.1f} MB of proxy data"

    def pick(self) -> Optional[Tuple[int, str]]:
        live = [i for i in range(len(self.proxies)) if i not in self.dead]
        if not live:
            return None
        i = live[self.next_proxy % len(live)]
        self.next_proxy += 1
        return i, self.proxies[i]


# A proxy is set aside after this many refusals in a row. Rotating residential proxies come
# out through a different home connection on each request, so one refusal says little.
PROXY_STRIKES = 3

# Listing pages compress ~25x on the wire (3 MB of HTML -> ~100 KB), which is what proxy
# providers bill. Used only to estimate data use.
WIRE_RATIO = 25
_conn: Optional[_Connection] = None


def _connection() -> _Connection:
    global _conn
    if _conn is None:
        _conn = _Connection()
    return _conn


def _is_block(resp: Any) -> bool:
    return resp.status_code in (403, 429) or "Access Blocked" in resp.text[:5000]


def _get_page(start: int, cgid: str) -> Tuple[str, int]:
    params = {"cgid": cgid, "start": start, "sz": PAGE_SIZE}
    conn = _connection()
    last_error = ""

    if not conn.via_proxy:
        for wait in (0, *RETRY_WAITS):
            if wait:
                # With proxies ready, don't sit out a block: switch over instead.
                if conn.allow_proxy and "blocked" in last_error:
                    break
                print(f"  retrying page start={start} in {wait}s ({last_error})", flush=True)
                time.sleep(wait)
            try:
                resp = curl_requests.get(GRID_URL, params=params, headers=HEADERS, impersonate="chrome", timeout=60)
            except Exception as exc:  # noqa: BLE001 - network resets are common; retry
                last_error = f"{type(exc).__name__}: {exc}"[:200]
                continue
            if _is_block(resp):
                last_error = f"HTTP {resp.status_code} (blocked)"
                continue
            if resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                continue
            return resp.text, resp.status_code
        if not conn.allow_proxy:
            raise ListingBlocked(f"page start={start} failed after retries: {last_error}")
        print(f"  direct connection {last_error or 'failing'}; switching to proxies for the rest of this run", flush=True)
        conn.via_proxy = True

    # Through the proxies: each refused proxy is set aside and the next one tried.
    tries = 0
    max_tries = min(40, max(10, len(conn.proxies) * PROXY_STRIKES))
    while tries < max_tries:
        if conn.proxy_bytes >= conn.proxy_cap_bytes:
            raise ListingBlocked(f"page start={start}: proxy data cap reached ({conn.proxy_usage()})")
        picked = conn.pick()
        if picked is None:
            break
        idx, url = picked
        tries += 1
        try:
            resp = curl_requests.get(
                GRID_URL, params=params, headers=HEADERS, impersonate="chrome", timeout=60,
                proxies={"http": url, "https": url},
            )
        except Exception as exc:  # noqa: BLE001
            last_error = f"proxy #{idx + 1}: {type(exc).__name__}"
            print(f"  {last_error} failed to connect; trying another", flush=True)
            if tries >= len(conn.proxies):
                conn.dead.add(idx)
            continue
        conn.proxy_requests += 1
        conn.proxy_bytes += len(resp.content)
        if _is_block(resp):
            conn.strikes[idx] = conn.strikes.get(idx, 0) + 1
            last_error = f"proxy #{idx + 1}: HTTP {resp.status_code} (blocked)"
            if conn.strikes[idx] >= PROXY_STRIKES:
                conn.dead.add(idx)
                print(f"  {last_error}; refused {PROXY_STRIKES} times, setting it aside", flush=True)
            else:
                print(f"  {last_error}; trying again shortly", flush=True)
            time.sleep(random.uniform(3, 7))
            continue
        if resp.status_code in (407,):
            last_error = f"proxy #{idx + 1}: HTTP 407 (proxy login rejected - check FEED_PROXY_LIST)"
            print(f"  {last_error}", flush=True)
            conn.dead.add(idx)
            continue
        if resp.status_code >= 500:
            last_error = f"proxy #{idx + 1}: HTTP {resp.status_code}"
            time.sleep(5)
            continue
        conn.strikes[idx] = 0  # a success clears its record
        return resp.text, resp.status_code
    alive = len(conn.proxies) - len(conn.dead)
    raise ListingBlocked(f"page start={start} failed via proxies ({alive} of {len(conn.proxies)} still usable): {last_error}")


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
