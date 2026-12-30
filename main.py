import asyncio
import json
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from cachetools.func import ttl_cache
from flask import Flask, Response, abort, render_template, request, send_from_directory
from flask_minify import Minify  # type: ignore[import-untyped]

from github import fetch_github_data
from image_sizes import avatar_size
from openworkshop import load_openworkshop
from pswp import render_pswp_description, wrap_media
from steam import get_user_data
from telemetry import setup_telemetry
from tools import plural_ru, render_md

app = Flask(__name__)
setup_telemetry(app)
Minify(
    app=app,
    html=True,
    js=True,
    cssless=True,
    caching_limit=8,
    static=True,
    bypass_caching=["^get_cv_ok$"],
)

ROOT = Path(app.root_path)
CONFIG = ROOT / "configs"
PAPERS = ROOT / "static" / "papers"
TIMELINE = CONFIG / "timeline.json"


@lru_cache(maxsize=1)
def secrets() -> dict[str, Any]:
    with (CONFIG / "secrets.json").open(encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)
        return data


@lru_cache(maxsize=1)
def _panel(today: date, modified_ns: int) -> dict[str, Any]:
    info: dict[str, Any] = json.loads((CONFIG / "info_panel.json").read_text(encoding="utf-8"))
    birth = date.fromisoformat(info["age"])
    age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
    info["age"] = plural_ru(age, "год", "года", "лет")
    avatar = info["avatar"]
    for item in (avatar, *avatar["extra"]):
        item["size"] = avatar_size(ROOT / "static" / item["url"])
    return info


@lru_cache(maxsize=1)
def _navigation(modified_ns: int) -> Any:
    return json.loads((CONFIG / "navigation.json").read_text(encoding="utf-8"))


@app.context_processor
def inject_config() -> dict[str, Any]:
    return {
        "info_panel": _panel(date.today(), (CONFIG / "info_panel.json").stat().st_mtime_ns),
        "navigation": _navigation((CONFIG / "navigation.json").stat().st_mtime_ns),
        "rybbit_site_id": os.environ.get("RYBBIT_SITE_ID", ""),
    }


@app.route("/healthz")
def healthz() -> Response:
    return Response("ok\n", mimetype="text/plain")


# WSGI requests do not share an asyncio loop. Cache the completed public data
# outside the loop and coalesce concurrent misses for each profile.
@ttl_cache(maxsize=1, ttl=240)
def _steam_data() -> dict[str, Any]:
    config = secrets()
    return asyncio.run(get_user_data(config["steam"], config["steam_id"]))


@app.route("/cards/steam")
def steam() -> str:
    steam_data = _steam_data()

    return render_template(
        "cards/steam.html",
        steam_user=steam_data["user"],
        steam_badges=steam_data["badges"],
        steam_games=steam_data["games"],
    )


@ttl_cache(maxsize=1, ttl=240)
def _github_data() -> dict[str, Any]:
    config = secrets()
    return asyncio.run(fetch_github_data(config["github"], config["github_id"]))


@app.route("/cards/github")
def github() -> str:
    result = _github_data()

    return render_template(
        "cards/github.html",
        contributions=result["monthly_contributions"],
        organizations=result["organizations"],
        profile=result["profile"],
        repositories=result["repositories"],
    )


@app.route("/cards/openworkshop")
def openworkshop() -> str:
    ow_stats, ow_mods = load_openworkshop()

    return render_template(
        "cards/openworkshop.html",
        ow=ow_stats,
        ow_mods=ow_mods,
    )


@app.route("/")
def home() -> str:
    return render_template("index.html")


@app.route("/get/cv")
def get_cv() -> str:
    return render_template("get_cv.html")


@app.route("/get/cv/ok")
def get_cv_ok() -> str:
    password = request.args.get("psw")

    if password and password == str(secrets()["password_cv"]):
        return render_template("cv.txt")
    else:
        abort(403, description="Неверный пароль")


@lru_cache(maxsize=1)
def _experience(today: date, modified_ns: int) -> list[dict[str, Any]]:
    exp: list[dict[str, Any]] = json.loads(TIMELINE.read_text(encoding="utf-8"))
    for entry in exp:
        if isinstance(entry.get("description"), list):
            entry["description"] = render_md(render_pswp_description(entry["description"]))

        timeline = entry["timeline"]
        if "point" not in timeline and timeline["to"].upper() == "NOW":
            timeline["to"] = today.strftime("%d.%m.%Y")
            timeline["now"] = True
    return exp


@app.route("/experience")
def experience() -> str:
    exp = _experience(date.today(), TIMELINE.stat().st_mtime_ns)
    return render_template("experience.html", experience=exp, experience_per_day="0.65")


@lru_cache(maxsize=16)
def _paper(path: Path, modified_ns: int) -> str:
    return wrap_media(render_md(path.read_text(encoding="utf-8")))


@app.route("/papers/<path:slug>")
def papers(slug: str) -> str:
    path = (PAPERS / slug / "paper.md").resolve()
    if not path.is_relative_to(PAPERS) or not path.is_file():
        abort(404, description="Статья не найдена")
    html = _paper(path, path.stat().st_mtime_ns)
    return render_template("paper.html", pape=html, page_type="paper", paper_slug=slug)


@app.route("/robots.txt")
def robots() -> Response:
    return send_from_directory(ROOT / "static", "robots.txt")


# ------------------------
# Errors
# ------------------------


@app.errorhandler(404)
def error_404(e: Any) -> tuple[str, int]:
    return (
        render_template(
            "error.html",
            code=404,
            title="Страница не найдена",
            message=e.description
            or ("Данной страницы не существует, " "она удалена или адрес введён неверно"),
        ),
        404,
    )


@app.errorhandler(403)
def error_403(e: Any) -> tuple[str, int]:
    return (
        render_template(
            "error.html",
            code=403,
            title="Доступ заблокирован",
            message=e.description or ("Доступ заблокирован, обратитесь к администратору"),
        ),
        403,
    )


@app.errorhandler(500)
def error_500(e: Any) -> tuple[str, int]:
    return (
        render_template(
            "error.html",
            code=500,
            title="Внутренняя ошибка сервера",
            message="Произошла ошибка при обработке запроса",
        ),
        500,
    )


if __name__ == "__main__":
    app.run(debug=True)
