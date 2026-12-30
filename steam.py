import asyncio
from heapq import nlargest
from typing import Any, Dict

import aiohttp

from tools import humanize_timestamp, plural_ru

STEAM_API = "https://api.steampowered.com"


async def steam_get(
    session: aiohttp.ClientSession, interface: str, method: str, version: str = "v1", **params: Any
) -> Dict[str, Any]:
    url = f"{STEAM_API}/{interface}/{method}/{version}"
    async with session.get(url, params=params) as resp:
        resp.raise_for_status()
        return dict(await resp.json())


def humanize_playtime(ts: int) -> str:
    value: float = float(ts * 60)
    if value < 0:
        return "не играл"
    if value < 5:
        return "пару минут"

    units = (
        (60.0, "секунду", "секунды", "секунд"),
        (60.0, "минуту", "минуты", "минут"),
        (float("inf"), "час", "часа", "часов"),
    )

    for limit, f1, f2, f5 in units:
        if value < limit:
            return plural_ru(int(value), f1, f2, f5)
        value /= limit

    return "UNKNOWN ERROR HP"


async def get_user_data(api_key: str, steam_id: str) -> Dict[str, Any]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12)) as session:
        # Получаем пользователя, бейджи и игры
        user, badges, games = await asyncio.gather(
            steam_get(session, "ISteamUser", "GetPlayerSummaries", steamids=steam_id, key=api_key),
            steam_get(session, "IPlayerService", "GetBadges", steamid=steam_id, key=api_key),
            steam_get(
                session,
                "IPlayerService",
                "GetOwnedGames",
                steamid=steam_id,
                key=api_key,
                include_appinfo=1,
                include_played_free_games=1,
            ),
        )

        user = user["response"]["players"]["player"][0]
        badges = badges["response"]
        games = games["response"]["games"]

        real_state = [
            "offline",
            "online",
            "занят",
            "отошел",
            "спит",
            "торгует",
            "ищет игру",
            "играет в {game}",
        ]
        online_state = ["offline", "online", "busy", "away", "away", "online", "online", "busy"]
        user["onlineState"] = online_state[user["personastate"]].replace(" ", "")
        if "gameextrainfo" in user:
            user["lastlog"] = real_state[-1].format(game=user["gameextrainfo"])
        else:
            if user["personastate"] == 0:
                user["lastlog"] = humanize_timestamp(user["lastlogoff"], tz_offset=0)
            else:
                user["lastlog"] = real_state[user["personastate"]]

        user["timecreated_word"] = humanize_timestamp(user["timecreated"])

        badges["player_level_word"] = f"{badges['player_level']} уровень"
        badges["percent"] = round(
            100
            / (badges["player_xp"] + badges["player_xp_needed_to_level_up"])
            * badges["player_xp"],
            1,
        )

        top_games = nlargest(20, games, key=lambda game: game.get("playtime_forever", 0))

        for g in top_games:
            g["vlogo"] = (
                f"https://steamcdn-a.akamaihd.net/steam/apps/{g['appid']}/library_600x900.jpg"
            )
            g["playtime_word"] = humanize_playtime(int(g["playtime_forever"]))
            g["gamelink"] = (
                f"https://store.steampowered.com/app/{g['appid']}/{g['name'].replace(' ', '_')}"
            )

        return {"user": user, "badges": badges, "games": top_games}
