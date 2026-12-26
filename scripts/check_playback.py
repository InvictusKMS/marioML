"""Проверка непрерывности показа при медленном чтении и обновлении журнала."""

import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import numpy as np
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from mario_ai.lab import service
from mario_ai.server import make_server
from mario_ai.studio import Studio
from test_engine import CFG, LEVELS, STAGE, Engine, Fake, setup


class ScrollingFrames(Fake):
    pixels = (
        np.random.default_rng(5)
        .integers(0, 16, (28, 64, 3), dtype=np.uint8)
        .repeat(8, 0)
        .repeat(8, 1)
        * 16
    )

    def color_frame(self):
        return self.pixels[:, self.i : self.i + 256]

    def play_keys(self, keys, tick):
        self.i += 1
        self.s = replace(self.s, x=self.i)
        tick(self.s)
        return self.s


def run(root):
    store, exp = setup(root / "logs" / "lab")
    exp["cfg"] = dict(CFG, stages=[dict(STAGE, limit=6, levels=LEVELS[:1])], validate=0)
    Engine(store, exp, ScrollingFrames(), LEVELS).run(1)
    original = service.packets
    requests = []

    def delayed(store, row, start, count, **opts):
        requests.append(start)
        if start:
            time.sleep(0.18)
        yield from original(store, row, start, count, **opts)

    with (
        patch.object(service, "packets", delayed),
        make_server(Studio(root), 0) as srv,
        sync_playwright() as pw,
    ):
        worker = Thread(target=srv.serve_forever)
        worker.start()
        browser = pw.chromium.launch(executable_path=os.environ.get("MARIOML_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(15000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        try:
            page.goto(f"http://127.0.0.1:{srv.server_port}/")
            page.locator(".links").get_by_text("Результаты").click()
            page.get_by_role("button", name="Забеги", exact=True).click()
            page.wait_for_selector(".screen img")
            page.locator(".watch button.primary").scroll_into_view_if_needed()
            page.evaluate("""() => {
              const screen=document.querySelector('.screen');
              const image=screen.querySelector('img');
              const sample = window.sample = {blanks:0, reset:false, start:performance.now()};
              new MutationObserver(() => {
                if (!screen.querySelector('img')) sample.blanks++;
                if (!image.isConnected) sample.reset=true;
              }).observe(document.querySelector('main'),{childList:true,subtree:true});
            }""")
            play = page.locator(".watch button.primary")
            slider = page.get_by_label("Кадр записи")
            play.click()
            page.wait_for_timeout(400)
            # The next completed run is shorter. It must not replace this one.
            Engine(store, exp, Fake(), LEVELS).run(1)
            page.get_by_text("Журнал · 2").wait_for()
            expect(slider).to_have_value("179", timeout=14000)
            expect(play).to_have_text("Смотреть")
            assert requests == [0, 60, 120], requests
            print(
                "Время просмотра 180 кадров, мс",
                page.evaluate("Math.round(performance.now()-sample.start)"),
            )
            page.get_by_label("Скорость").select_option("2")
            play.click()
            expect(play).to_have_text("Пауза")
            page.get_by_text("Кадр 180 / 180", exact=False).wait_for(state="hidden")
            expect(slider).to_have_value("179", timeout=10000)
            expect(play).to_have_text("Смотреть")

            slider.fill("5")
            slider.fill("81")
            page.get_by_text("Кадр 82 / 180", exact=False).wait_for()
            page.get_by_role("button", name="+1", exact=True).click()
            expect(slider).to_have_value("82")
            page.get_by_role("button", name="−1", exact=True).click()
            expect(slider).to_have_value("81")
            play.click()
            page.wait_for_timeout(250)
            play.click()
            paused = slider.input_value()
            page.wait_for_timeout(400)
            expect(slider).to_have_value(paused)
            assert page.evaluate("sample.blanks===0 && !sample.reset")
            assert not errors and not page.locator("[role=alert]").count(), errors
            page.locator("tbody tr").first.click()
            page.get_by_text("Кадр 1 / 6", exact=False).wait_for()
            print("Проверены буфер, смена скорости, перемотка, пауза и смена забега.")
        finally:
            browser.close()
            srv.shutdown()
            worker.join()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
