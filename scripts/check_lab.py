"""Необязательный сквозной тест панели. Игровые файлы не используются."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from tempfile import TemporaryDirectory
from threading import Thread
from playwright.sync_api import sync_playwright
from mario_ai.studio import Studio
from mario_ai.server import make_server
from mario_ai.lab import service
from test_engine import Fake, LEVELS


class Game(Fake):
    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


service.Snes = Game
with TemporaryDirectory() as tmp, sync_playwright() as pw:
    root = Path(tmp)
    for name in LEVELS + ["one.sfc", "core.dll"]:
        p = root / "game" / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(name)
    studio = Studio(root, core=root / "game/core.dll")
    with make_server(studio, 0) as srv:
        Thread(target=srv.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=os.environ.get("MARIOML_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "response",
            lambda r: errors.append((r.url, r.status)) if r.status >= 400 else None,
        )

        def goto(x):
            page.locator(".links").get_by_text(x, exact=True).click()
            page.wait_for_timeout(160)

        def button(x):
            page.locator("main").get_by_role("button", name=x, exact=True).first.click()
            page.wait_for_timeout(300)

        def field(x):
            return page.get_by_label(x, exact=True).first

        try:
            url = f"http://127.0.0.1:{srv.server_port}/"
            page.goto(url)
            page.wait_for_selector(".stack")
            assert page.locator(".links button").all_text_contents() == [
                "Модели",
                "Обучение",
                "Результаты",
            ]
            field("Название").fill("Контрольная сеть")
            button("Настроить слои")
            field("Шаблон или сохранённая сеть").select_option("Recurrent")
            page.wait_for_timeout(320)
            button("Сохранить")
            button("Создать модель")
            assert field("Название").input_value() == "Контрольная сеть"
            button("Создать модель")
            with page.expect_download() as info:
                page.get_by_text("Экспорт NPZ").click()
            assert service.Network.load(info.value.path()).a["memory"] == 16
            button("Обучить")
            field("Эпох за запуск").fill("2")
            page.get_by_text("Программа, награды и дополнительные настройки").click()
            field("Элита").fill("1")
            field("Скрещивание").fill("1")
            for k in ["Слабая мутация", "Сильная мутация", "Случайные"]:
                field(k).fill("0")
            field("Пул родителей").fill("2")
            field("Проверка каждые N поколений").fill("1")
            field("Добавлять лидера в библиотеку каждые N поколений").fill("1")
            button("Запустить обучение")
            page.get_by_text("Лидер · эпоха", exact=False).first.wait_for(timeout=15000)
            field("Эпох за запуск").fill("1")
            button("Продолжить обучение")
            page.get_by_text("Эпохи 3 / 3", exact=False).first.wait_for()
            assert studio.lab.store.all("experiment")[0]["epochs"] == 3
            goto("Результаты")
            button("Подробная статистика")
            page.get_by_text("Навыки модели").wait_for()
            button("История весов")
            page.locator(".plot").wait_for()
            goto("Результаты")
            button("Забеги")
            page.wait_for_selector(".screen img")
            assert page.locator(".network .observation img").count() == 4
            assert page.locator(".network .unit").count() == 12 + 16 + 24 + 16
            assert page.locator(".network .output").count() == 4
            button("+1")
            button("Показать цвет")
            button("Создать MP4 со схемой")
            page.get_by_text("Скачать MP4").first.wait_for(timeout=15000)
            goto("Результаты")
            button("Сравнить модели")
            for box in page.locator("main .checks input").all():
                box.check()
            page.wait_for_timeout(500)
            button("Общий тест")
            button("Протестировать модель")
            page.wait_for_selector(".clip .screen img", timeout=12000)
            goto("Результаты")
            button("Сравнить модели")
            field("Условия измерений").select_option(index=1)
            button("Смотреть вместе")
            page.wait_for_selector(".clip .screen img")
            page.wait_for_timeout(400)
            page.set_viewport_size({"width": 390, "height": 844})
            for name in page.locator(".links button").all_text_contents():
                goto(name)
                assert page.evaluate("document.documentElement.scrollWidth") <= 390, (
                    name
                )
            page.goto(url + "?legacy")
            page.wait_for_selector(".brand")
            print("Ошибки браузера", errors)
            assert not errors
        except Exception:
            print(errors, page.locator("body").inner_text()[-1200:])
            raise
        finally:
            browser.close()
            srv.shutdown()
