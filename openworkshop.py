import asyncio
import logging
import os
from threading import Condition
from typing import Any, Callable

import aiohttp
from cachetools import TLRUCache, cached

from tools import plural_ru

logger = logging.getLogger(__name__)
API_URL = os.environ.get("OPENWORKSHOP_API_URL", "https://api.openworkshop.miskler.ru").rstrip("/")
MODS_PARAMS = {
    "page_size": "10",
    "page": "0",
    "sort": "-downloads",
    "show_not_public": "false",
    "adult": "0",
    "include": ["short_description", "game"],
}
CardData = tuple[dict[str, str] | None, dict[str, Any] | None]


def _format_number(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _plural_form(value: int, form1: str, form2: str, form5: str) -> str:
    return plural_ru(value, form1, form2, form5).split(" ", maxsplit=1)[1]


def _format_count(value: int, form1: str, form2: str, form5: str) -> str:
    return f"{_format_number(value)} {_plural_form(value, form1, form2, form5)}"


def _format_float(value: float, digits: int = 1) -> str:
    formatted = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return formatted.replace(".", ",")


def _format_bytes(size_bytes: int) -> str:
    units = ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ", "ПиБ")
    value = float(max(size_bytes, 0))
    unit_index = 0

    while value >= 1024 and unit_index < len(units) - 1:
        value /= 1024
        unit_index += 1

    if unit_index == 0:
        return f"{_format_number(int(value))} {units[unit_index]}"
    return f"{_format_float(value, 2)} {units[unit_index]}"


def _build_stats(payload: dict[str, Any]) -> dict[str, str]:
    resources = payload["resources_size_bytes"]
    total = payload["database_size_direct_bytes"] + resources
    return {
        "mods_count_word": _format_count(payload["mods_count"], "мод", "мода", "модов"),
        "users_count_word": _format_number(payload["users_count"]),
        "resources_size_word": _format_bytes(resources),
        "total_storage_word": _format_bytes(total),
    }


def _build_mods(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload["items"]
    if not isinstance(items, list):
        raise ValueError("Invalid list of mods")
    mods = []
    for item in items:
        # Manager uses 0 for public visibility. The card is shared by all visitors.
        if item["public"] != 0 or item["adult"] or item["condition"] != "published":
            continue
        size = item["size_direct"]
        mods.append(
            {
                "id": item["id"],
                "name": item["name"],
                "short_description": item["short_description"] or "Описание отсутствует",
                "game": (item.get("game") or {}).get("name") or "—",
                "size_word": _format_bytes(size) if size is not None else "—",
                "downloads_word": _format_count(
                    item["downloads"], "загрузка", "загрузки", "загрузок"
                ),
            }
        )
    return {
        "mods": mods,
        "mods_total_word": _format_count(payload["pagination"]["total"], "мод", "мода", "модов"),
    }


async def _fetch(
    session: aiohttp.ClientSession,
    path: str,
    parse: Callable[[dict[str, Any]], dict[str, Any]],
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        async with session.get(f"{API_URL}/{path}", params=params) as response:
            response.raise_for_status()
            return parse(await response.json())
    except aiohttp.ClientResponseError as exc:
        logger.warning("OpenWorkshop %s: HTTP %s", path, exc.status)
    except (
        aiohttp.ClientError,
        TimeoutError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        logger.warning("OpenWorkshop %s: %s", path, type(exc).__name__)
    return None


async def _fetch_card() -> CardData:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as session:
        stats, mods = await asyncio.gather(
            _fetch(session, "catalog/statistics", _build_stats),
            _fetch(session, "mods", _build_mods, MODS_PARAMS),
        )
        return stats, mods


def _expires(_key: object, data: CardData, now: float) -> float:
    # Partial cards are useful for this response only. Retry on the next visit.
    return now + 180 if all(data) else now


@cached(cache=TLRUCache(maxsize=1, ttu=_expires), condition=Condition())
def load_openworkshop() -> CardData:
    return asyncio.run(_fetch_card())
