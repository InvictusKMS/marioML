"""Проверить десять синхронных повторов на движущихся тестовых кадрах без ROM."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from check_playback import ScrollingFrames
from test_engine import CFG, LEVELS, STAGE, Engine, setup

from mario_ai.server import make_server
from mario_ai.studio import Studio


class TestSignal(ScrollingFrames):
    """A moving test chart with a distinct signal for each recording."""

    def color_frame(self):
        if os.environ.get("MARIOML_NOISE"):
            return super().color_frame()
        image = np.empty((224, 256, 3), np.uint8)
        image[:] = [26, 37, 55]
        image[::28] = [58, 70, 90]
        image[:, ::32] = [58, 70, 90]
        x = np.arange(256)
        y = 112 + np.rint(
            54 * np.sin((x + self.i * 3) * 0.022 + self.signal * 0.62)
        ).astype(int)
        for shift in range(-3, 4):
            image[y + shift, x] = [57, 220, 184]
        marker = (self.i * 2 + 90 + 7 * self.signal) % 256
        image[:, marker : marker + 2] = [249, 146, 88]
        image[y[marker] - 6 : y[marker] + 7, max(0, marker - 6) : marker + 7] = [
            255,
            207,
            114,
        ]
        return image


def run(root):
    store, exp = setup(root / "logs" / "lab")
    exp["cfg"] = dict(CFG, record="milestones", validate=0)
    engine = Engine(store, exp, TestSignal(), LEVELS)

    def record(index):
        # Synthetic sparse history. Test the real recorder and the real player.
        engine.game.signal = index
        epoch = 1 + index * 100
        candidate = engine.prepare(epoch, index)
        engine.attempt(
            candidate, LEVELS[0], dict(STAGE, limit=4 if index else 1), "train"
        )
        exp["epochs"] = epoch
        store.put("experiment", exp)

    for index in range(10):
        record(index)
    with make_server(Studio(root), 0) as srv, sync_playwright() as pw:
        worker = Thread(target=srv.serve_forever)
        worker.start()
        browser = pw.chromium.launch(executable_path=os.environ.get("MARIOML_CHROMIUM"))
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.set_default_timeout(20000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def button(label):
            return page.get_by_role("button", name=label, exact=True)

        def screen(name):
            if folder := os.environ.get("MARIOML_SCREENSHOTS"):
                page.screenshot(path=Path(folder) / (name + ".png"))

        try:
            page.goto(f"http://127.0.0.1:{srv.server_port}/")
            button("Модели").wait_for()
            button("Обучить").wait_for()
            screen("models")
            button("Обучить").click()
            screen("start")
            button("Результаты").click()
            clips = page.locator(".clip")
            slider = page.get_by_label("Общий кадр")
            expect(page.locator(".clip img")).to_have_count(10)
            assert page.locator(".clipTitle b").all_text_contents() == [
                f"Эпоха {1 + i * 100}" for i in range(10)
            ]
            assert len(set(clips.evaluate_all("els=>els.map(e=>e.offsetTop)"))) == 1
            assert page.locator(".clipRow").evaluate(
                "el=>el.scrollWidth<=el.clientWidth"
            )
            button("Показать цвет").click()
            page.evaluate("""() => {
              const canvases = [...document.querySelectorAll('.mini canvas')];
              const images = [...document.querySelectorAll('.clip img')];
              const initial = canvases.map(c=>c.toDataURL());
              const sample = window.sample = {frames:0, reset:false, skew:false, gaps:[], last: performance.now()};
              new MutationObserver(()=>{
                sample.frames++;
                sample.gaps.push(Math.round(performance.now()-sample.last));
                sample.last=performance.now();
                const step=Number(images[1].parentElement?.dataset.frame);
                for (const [i,el] of images.entries()){
                  if(!el.isConnected || !canvases[i].isConnected) sample.reset=true;
                  const t = String(i ? step : Math.min(29,step));
                  if (el.parentElement?.dataset.frame!==t || canvases[i].parentElement?.dataset.frame!==t) sample.skew=true;
                }
              }).observe(document.querySelector('.clipRow'),{attributes:true,subtree:true,childList:true});
              window.verify = () => canvases.map((c,i)=>c.toDataURL()!==initial[i]);
            }""")
            screen("gallery")
            page.evaluate("sample.last=performance.now()")
            start = perf_counter()
            button("Смотреть вместе").click()
            record(10)
            expect(slider).to_have_value("119", timeout=35000)
            print("Десять записей, 120 кадров, с", round(perf_counter() - start, 2))
            print(
                page.evaluate(
                    "({...sample,gaps: sample.gaps.sort((a,b)=>b-a).slice(0,4)})"
                )
            )
            assert page.evaluate(
                "!sample.reset && !sample.skew && verify().every(Boolean)"
            )
            expect(button("Смотреть вместе")).to_be_visible()
            screen("gallery_end")
            slider.fill("5")
            expect(page.locator(".mini").first).to_have_attribute("data-frame", "5")
            button("Следующий кадр").click()
            expect(page.locator(".mini").last).to_have_attribute("data-frame", "6")
            button("Смотреть вместе").click()
            button("Пауза").click()
            paused = slider.input_value()
            page.wait_for_timeout(200)
            expect(slider).to_have_value(paused)
            button("Следующие записи").click()
            expect(clips).to_have_count(1)
            expect(clips.first).to_contain_text("Эпоха 1001")
            page.wait_for_selector(".clip img")
            assert page.locator(".plot svg").evaluate("""el=>{
                const chart=el.getBoundingClientRect();
                return chart.top>=el.previousElementSibling.getBoundingClientRect().bottom &&
                chart.bottom<=el.nextElementSibling.getBoundingClientRect().top;
            }""")
            screen("single")
            button("Предыдущие записи").click()
            clips.nth(1).click()
            page.locator(".network").wait_for()
            page.get_by_label("Кадр записи").fill("89")
            expect(page.locator(".network")).to_have_attribute("data-frame", "89")
            assert page.locator(".observation img").evaluate_all(
                "els=>els.map(el=>el.alt)"
            ) == [f"Вход {i + 1} · кадр {i + 87}" for i in range(4)]
            button("Показать цвет").click()
            assert page.locator(".networkScroll").evaluate(
                "el=>el.scrollWidth<=el.clientWidth"
            )
            screen("decision")
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            screen("mobile")
            button("Результаты").first.click()
            expect(page.locator(".clip img")).to_have_count(10)
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            screen("mobile_gallery")
            assert not errors and not page.locator("[role=alert]").count(), errors
        except Exception:
            print(errors, page.locator("body").inner_text()[:900])
            raise
        finally:
            browser.close()
            srv.shutdown()
            worker.join()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
