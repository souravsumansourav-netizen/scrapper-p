from typing import Any, Dict, Optional
from bs4 import BeautifulSoup, Tag

from scraper.models import (
    STOCK_IN_STOCK_ONLINE,
    STOCK_IN_STOCK_STORE_ONLY,
    STOCK_OUT_OF_STOCK,
    STOCK_UNKNOWN,
)
from scraper.normalizer import normalize_currency, normalize_price
from scraper.parsers.base import first_text


def _is_hidden_or_modal(el: Tag) -> bool:
    """Return True if element or an ancestor is a hidden container or modal template."""
    for parent in [el, *el.parents]:
        if not isinstance(parent, Tag):
            continue
        classes = " ".join(parent.get("class") or []).lower()
        if any(c in classes for c in ("modal", "d-none", "hide", "hidden")):
            return True
        style = (parent.get("style") or "").replace(" ", "").lower()
        if "display:none" in style:
            return True
    return False


def _is_disabled(el: Tag) -> bool:
    classes = " ".join(el.get("class") or []).lower()
    return el.has_attr("disabled") or "disabled" in classes or el.get("aria-disabled") == "true"


def _stock_from_orderable(value: Optional[str]) -> str:
    v = (value or "").strip().lower()
    if v == "true":
        return STOCK_IN_STOCK_ONLINE
    if v == "false":
        return STOCK_OUT_OF_STOCK
    return STOCK_UNKNOWN


def _stock_from_availability_text(value: Optional[str]) -> str:
    v = (value or "").strip().lower()
    if not v:
        return STOCK_UNKNOWN
    if "store" in v:
        return STOCK_IN_STOCK_STORE_ONLY
    if "out" in v or "unavailable" in v or "sold" in v:
        return STOCK_OUT_OF_STOCK
    if "in stock" in v or "instock" in v:
        return STOCK_IN_STOCK_ONLINE
    return STOCK_UNKNOWN


def server_stock_status(soup: BeautifulSoup) -> str:
    """Stock as the server decided it, before any script runs.

    Tanishq's Add to Cart button is injected by a personalisation/A-B script, so whether
    it is visible depends on timing and on which test variant loads. The page itself
    carries the real answer: `<input id="isOrderable">` and `data-availabilitystatus`.
    A product that cannot be ordered online shows "Out Of Stock" + Notify Me + Find In Store.
    """
    orderable = soup.select_one("input#isOrderable")
    if orderable is not None:
        status = _stock_from_orderable(orderable.get("value"))
        if status != STOCK_UNKNOWN:
            return status
    for el in soup.select("[data-availabilitystatus]"):
        status = _stock_from_availability_text(el.get("data-availabilitystatus"))
        if status != STOCK_UNKNOWN:
            return status
    return STOCK_UNKNOWN


def detect_tanishq_stock_playwright(page: Any) -> str:
    """Stock from the live page: the server flags first, then visible buttons/text."""
    try:
        status = _stock_from_orderable(page.locator("input#isOrderable").first.get_attribute("value", timeout=1000))
        if status != STOCK_UNKNOWN:
            return status
    except Exception:
        pass

    # Active, visible Add to Cart / Add to Bag / Buy Now
    add_selectors = [
        "button.add-to-cart",
        "button[class*='add-to-cart']",
        "button.add-to-bag",
        "button[class*='add-to-bag']",
    ]
    for sel in add_selectors:
        loc = page.locator(sel)
        count = loc.count()
        for i in range(min(count, 5)):
            item = loc.nth(i)
            try:
                if not item.is_visible():
                    continue
                txt = (item.inner_text() or "").strip().lower()
                if any(k in txt for k in ("add to cart", "add to bag", "buy now")):
                    return STOCK_IN_STOCK_ONLINE if item.is_enabled() else STOCK_OUT_OF_STOCK
            except Exception:
                continue

    # Visible out-of-stock notice / Notify Me. "Find In Store" is not a signal on its own:
    # every Tanishq product page has a Find In Store button (and a promo banner with one).
    unavail_loc = page.locator(
        "text=/out of stock|cannot be added to your cart|currently unavailable|sold out|notify me/i"
    )
    for i in range(min(unavail_loc.count(), 3)):
        try:
            if unavail_loc.nth(i).is_visible():
                return STOCK_OUT_OF_STOCK
        except Exception:
            continue

    return STOCK_UNKNOWN


def parse_tanishq(soup: BeautifulSoup, url: str) -> Dict[str, Any]:
    """Domain-specific parser for tanishq.co.in product pages.

    Stock comes from the server's own flags (see `server_stock_status`). Only if the
    page has none and no Add to Cart button is in the raw HTML do we escalate to
    Tier 3 Playwright.
    """
    title = first_text(
        soup,
        [
            "h1.product-name",
            "h1.pdp-product-name",
            "h1[class*='product']",
            "h1",
        ],
    )

    price_text = first_text(
        soup,
        [
            ".prices .sales .value",
            ".price .sales .value",
            "span.sales .value",
            ".product-price .value",
            "[data-price]",
            ".pdp-price",
        ],
    )
    price = normalize_price(price_text)
    currency = normalize_currency(None, price_text) or ("INR" if price is not None else None)

    stock_status = server_stock_status(soup)
    for btn in ([] if stock_status != STOCK_UNKNOWN else soup.select("button.add-to-cart, button[class*='add-to-cart']")):
        if _is_hidden_or_modal(btn):
            continue
        btn_text = btn.get_text(" ", strip=True).lower()
        if any(k in btn_text for k in ("add to cart", "add to bag", "buy now")):
            stock_status = STOCK_OUT_OF_STOCK if _is_disabled(btn) else STOCK_IN_STOCK_ONLINE
            break

    return {
        "title": title,
        "price": price,
        "currency": currency,
        "stock_status": stock_status,
        "requires_tier3": stock_status == STOCK_UNKNOWN,
    }
