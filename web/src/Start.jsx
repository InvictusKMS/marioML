import { useState } from "react";
import {
  Check,
  FilePlus2,
  Folder,
  Play,
  X,
  Gamepad2,
  Flag,
  Settings2,
  ChevronDown,
} from "lucide-react";
import { fmt } from "./api";

// Original pixel landscape for the empty workspace.
export function Landscape() {
  const mountains = (points, color) => (
    <path
      fill={color}
      d={
        points
          .map(([x, y], i) => (i ? "H" + x + "V" + y : "M" + x + " " + y))
          .join("") + "V76H0Z"
      }
    />
  );
  const cloud = (x, y) => (
    <path
      transform={`translate(${x} ${y})`}
      d="M0 6h3V3h4V1h7v2h3v2h3v3H0z"
      fill="#fffaf0"
    />
  );
  return (
    <svg
      className="scene"
      aria-hidden="true"
      viewBox="0 6 224 70"
      preserveAspectRatio="none"
      shapeRendering="crispEdges"
    >
      <defs>
        <pattern id="tiles" width="8" height="8" patternUnits="userSpaceOnUse">
          <path fill="#803b2f" d="M0 0h8v8H0z" />
          <path fill="#a3533d" d="M0 0h4v4H0zM4 4h4v4H4z" />
        </pattern>
      </defs>
      <path fill="#ffe3c4" d="M0 0h224v76H0z" />
      <path
        fill="#fff8d6"
        d="M121 10h12v2h4v3h3v4h2v12h-2v4h-3v3h-4v2h-12v-2h-4v-3h-3v-4h-2V19h2v-4h3v-3h4z"
      />
      {cloud(48, 17)}
      {cloud(90, 6)}
      {cloud(150, 21)}
      {cloud(199, 9)}
      {mountains(
        [
          [0, 50],
          [48, 44],
          [63, 40],
          [68, 36],
          [73, 32],
          [78, 28],
          [83, 24],
          [93, 28],
          [98, 32],
          [103, 36],
          [108, 41],
          [118, 38],
          [125, 35],
          [132, 30],
          [138, 26],
          [144, 29],
          [149, 33],
          [155, 37],
          [161, 40],
          [192, 35],
          [205, 30],
          [211, 26],
          [216, 22],
        ],
        "#fbc397",
      )}
      {mountains(
        [
          [0, 60],
          [40, 51],
          [67, 47],
          [75, 43],
          [83, 39],
          [91, 35],
          [99, 31],
          [105, 27],
          [114, 31],
          [119, 35],
          [124, 39],
          [130, 43],
          [135, 47],
          [143, 50],
          [165, 45],
          [174, 41],
          [186, 44],
          [204, 39],
          [217, 35],
        ],
        "#ee9367",
      )}
      {mountains(
        [
          [0, 72],
          [54, 60],
          [76, 56],
          [83, 53],
          [90, 50],
          [96, 47],
          [104, 51],
          [112, 54],
          [123, 57],
          [136, 60],
          [160, 56],
          [179, 48],
          [194, 43],
          [202, 40],
          [211, 36],
          [220, 35],
        ],
        "#c86345",
      )}
      <path fill="#452f2d" d="M180 14h1v34h-1zM179 12h3v3h-3z" />
      <path fill="#fff" d="M181 16h15v9h-15z" />
      {Array.from({ length: 15 }, (_, i) => (
        <rect
          key={i}
          x={181 + (i % 5) * 3}
          y={16 + Math.floor(i / 5) * 3}
          width="3"
          height="3"
          fill={i % 2 ? "white" : "#392d29"}
        />
      ))}
      <path fill="url(#tiles)" d="M60 72h44v-8h24v-8h24v-8h72v28H60z" />
      <path
        stroke="#ffb94b"
        strokeWidth="2"
        fill="none"
        d="M60 72h44v-8h24v-8h24v-8h72"
      />
      {[107, 123, 139].map((x, i) => (
        <g key={x} transform={`translate(${x} ${50 - i * 5})`}>
          <path fill="#aa5125" d="M1 0h3v1h1v5H4v1H1V6H0V1h1z" />
          <path fill="#ffcd43" d="M1 1h3v5H1z" />
          <path fill="white" d="M1 1h1v3H1z" />
        </g>
      ))}
    </svg>
  );
}
export function Welcome() {
  return (
    <div className="welcome">
      <Landscape />
      <div>
        <div className="eyebrow">SUPER MARIO WORLD &nbsp; / &nbsp; SNES</div>
        <h1>Первая тренировка</h1>
        <p>
          Выберите старт уровня и число эпох. Результаты каждого забега
          сохранятся на этом компьютере.
        </p>
      </div>
    </div>
  );
}
function Num({ label, name, value, min = 1 }) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max="1000000"
        required
        name={name}
        defaultValue={value}
      />
    </label>
  );
}
export function Setup({ cat, series, data, resume, submit, cancel, busy }) {
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [source, setSource] = useState(resume ? "" : series || "");
  const multi = cat.states.some((s) => /^levels\/[^/]+$/.test(s));
  const ready = cat.states.length && cat.roms.length;
  let defaultName = "training",
    index = 1;
  while (cat.series.includes(defaultName)) defaultName = "training-" + ++index;
  const config = data?.config;
  const count = data?.rows.length || 0;
  const target = resume ? 500 : 1000;
  async function send(e) {
    e.preventDefault();
    const args = Object.fromEntries(new FormData(e.target));
    setPending(true);
    try {
      await submit("train", {
        ...args,
        epochs: Number(args.epochs) + (resume ? count : 0),
        series: resume ? series : args.series.trim(),
        new: !resume,
        defer: !!args.defer,
      });
    } catch (e) {
      setError(e.message);
    } finally {
      setPending(false);
    }
  }
  return (
    <form className="panel form" onSubmit={send}>
      <div className="between">
        <h2>{resume ? "Продолжить обучение" : "Новая серия"}</h2>
        {cancel && (
          <button
            aria-label="Закрыть"
            type="button"
            className="bare"
            onClick={cancel}
          >
            <X />
          </button>
        )}
      </div>
      {resume ? (
        <div className="callout">
          <strong>{series}</strong> · завершено эпох {fmt(count)}
          <p>
            После продолжения обучение начнётся с эпохи №{count + 1}. Сохранятся
            уровни и настройки серии.
          </p>
          {config?.version === 1 && (
            <p>
              В этой серии нет бонусов за сбор. Чтобы включить их, создайте
              новую серию с весами лидера.
            </p>
          )}
        </div>
      ) : (
        <>
          <div className="fields">
            <label>
              Название серии
              <input
                required
                name="series"
                maxLength={48}
                defaultValue={defaultName}
              />
            </label>
            <label>
              Стартовые веса
              <select
                name="source"
                onChange={(e) => setSource(e.target.value)}
                value={source}
              >
                <option value="">Случайные</option>
                {cat.series.map((n) => (
                  <option key={n} value={n}>
                    Лидер · {n}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="fields">
            <label>
              Файл игры
              <select name="rom" required>
                {!cat.roms.length && <option value="">Нет файла игры</option>}
                {cat.roms.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <label>
              Старт уровня
              <select name="state" required>
                {multi && <option value="@levels">Все из game/levels</option>}
                {!cat.states.length && <option value="">Нет сохранений</option>}
                {cat.states.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
          </div>
        </>
      )}
      <div className="fields">
        <Num
          name="epochs"
          label="Эпох за запуск"
          value={target}
          min={1}
        />
        {!resume && <Num name="limit" label="Лимит забега, с" value={30} />}
      </div>
      {!resume && (
        <details>
          <summary>
            <Settings2 size={16} />
            Дополнительные настройки
            <ChevronDown size={16} />
          </summary>
          <div className="fields">
            <Num label="Простой, с" name="stall" value={3} />
            <Num label="Начальное число" name="seed" value={42} />
            <Num
              label="Награда за монету"
              name="coin-reward"
              value={cat.rewards.coin}
              min={0}
            />
            <Num
              label="Награда за ягоду"
              name="berry-reward"
              value={cat.rewards.berry}
              min={0}
            />
          </div>
          <p>
            Финиш +{fmt(cat.rewards.goal)} · смерть −15 · время −0,1 за секунду
          </p>
        </details>
      )}
      <label className="check">
        <input type="checkbox" name="defer" />
        Отложить запись цветного видео
      </label>
      {error && <p role="alert">{error}</p>}
      {!ready && (
        <p className="hint">
          Добавьте игру и стартовое сохранение в папку game.
        </p>
      )}
      <button className="primary" disabled={!ready || pending || busy}>
        <Play size={16} fill="currentColor" />
        {resume ? "Продолжить" : "Начать обучение"}
      </button>
    </form>
  );
}
export function Checklist({ cat }) {
  return (
    <aside className="panel guide">
      <h2>Файлы для запуска</h2>
      {[
        [
          Gamepad2,
          "Игра",
          cat.roms,
          "Скопируйте свой файл .sfc или .smc в папку game.",
        ],
        [
          Flag,
          "Старт уровня",
          cat.states,
          "Войдите в уровень в Snes9x, сохраните состояние и скопируйте файл .000–.009 в game.",
        ],
      ].map(([Icon, title, files, help]) => (
        <div className="guideItem" key={title}>
          <Icon />
          <div>
            <b>{title}</b>
            <p>{files.length ? files.join(", ") : help}</p>
          </div>
          {files.length ? <Check className="green" /> : <Folder />}
        </div>
      ))}
      <div className="guideItem">
        <FilePlus2 />
        <div>
          <b>Несколько уровней</b>
          <p>
            Положите разные сохранения в <code>game/levels</code>. Одна сеть
            пройдёт все старты за эпоху.
          </p>
        </div>
      </div>
      <small>Панель проверяет папку автоматически.</small>
    </aside>
  );
}
