import { useState } from "react";
import {
  Pause,
  Play,
  ChevronLeft,
  ChevronRight,
  Maximize2,
} from "lucide-react";
import { usePlayback } from "./playback";
import { MiniNetwork } from "./Network";
import { Field, buttons } from "./Builder";
import { options } from "./Training";
import { fmt, outcomes } from "./api";

const PAGE_SIZE = 10;
const symbols = { right: "→", left: "←", up: "↑", down: "↓" };

function Clip({ row, title, packet, open, gray }) {
  const step = packet?.step;
  return (
    <button
      className="clip"
      onClick={() => open(row)}
      aria-label={"Открыть забег · " + title}
      title={title + " · " + outcomes[row.reason]}
    >
      <div className="clipTitle">
        <b>{title}</b>
        <Maximize2 size={13} />
      </div>
      <div className="mini" data-frame={packet?.frame}>
        {packet && <MiniNetwork packet={packet} />}
      </div>
      <div className="keys" aria-label="Нажатые кнопки">
        {step?.pressed.length
          ? step.pressed.map((k) => (
              <b key={k} title={buttons[k]}>
                {symbols[k] || k.toUpperCase()}
              </b>
            ))
          : "—"}
      </div>
      <div className="screen" data-frame={packet?.frame}>
        {step && (
          <img
            alt={"Запись · " + title}
            style={{ filter: gray ? "grayscale(1)" : "none" }}
            src={"data:image/jpeg;base64," + step.image}
          />
        )}
      </div>
      <div className="clipFoot">
        <span>{fmt(step?.distance)} пкс</span>
        <small>
          {packet?.frame === row.frames - 1
            ? outcomes[row.reason]
            : fmt((packet?.frame ?? 0) / 30, 1) + " с"}
        </small>
      </div>
    </button>
  );
}

function Timeline({ clips, names, open, pin, gray, toggle }) {
  const frames = Math.max(...clips.map((r) => r.frames));
  const {
    packet,
    pos,
    playing,
    error,
    toggle: play,
    seek,
    rate,
  } = usePlayback({
    id: clips.map((r) => r.id).join(","),
    frames,
    comparison: true,
  });
  function move(target) {
    pin(clips);
    seek(target);
  }
  return (
    <>
      <div className="clipRow" style={{ "--clips": clips.length }}>
        {clips.map((r, i) => (
          <Clip
            key={r.id}
            row={r}
            packet={packet?.tracks[i]}
            open={open}
            gray={gray}
            title={r.split === "test" ? names[r.model] : "Эпоха " + r.epoch}
          />
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      <div className="timeline">
        <button
          className="primary"
          disabled={!packet && !error}
          onClick={() => {
            pin(clips);
            play();
          }}
        >
          {playing ? <Pause size={15} /> : <Play size={15} />}
          {playing
            ? "Пауза"
            : clips.length > 1
              ? "Смотреть вместе"
              : "Смотреть"}
        </button>
        <div className="tools">
          <button aria-label="Предыдущий кадр" onClick={() => move(pos - 1)}>
            <ChevronLeft size={16} />
          </button>
          <button aria-label="Следующий кадр" onClick={() => move(pos + 1)}>
            <ChevronRight size={16} />
          </button>
        </div>
        <input
          aria-label="Общий кадр"
          type="range"
          min="0"
          max={frames - 1}
          value={pos}
          onChange={(e) => move(+e.target.value)}
        />
        <small>
          Кадр {(packet?.frame ?? 0) + 1} / {frames}
        </small>
        <select
          aria-label="Скорость сравнения"
          defaultValue="1"
          onChange={(e) => rate(+e.target.value)}
        >
          {[0.25, 0.5, 1, 1.5, 2].map((k) => (
            <option key={k} value={k}>
              {k}×
            </option>
          ))}
        </select>
        <button onClick={() => toggle(!gray)}>
          {gray ? "Показать цвет" : "Чёрно-белый режим"}
        </button>
      </div>
    </>
  );
}

export function Gallery({ env, exp, rows, open }) {
  const [level, choose] = useState(""),
    [page, to] = useState(0),
    [pinned, pin] = useState(null),
    [gray, toggle] = useState(true),
    [all, setAll] = useState(false);
  const videos = rows.filter(
    (r) => r.recorded && r.split === (exp.test ? "test" : "train"),
  );
  const levels = [...new Set(videos.map((r) => r.start))];
  const start = level || levels[0];
  const available = videos.filter(
    (r) => r.start === start && (exp.test || all || (r.epoch - 1) % 100 === 0),
  );
  const visible = available.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const clips = pinned || visible;
  function changePage(value) {
    pin(null);
    to(value);
  }
  return (
    <section className={"gallery" + (clips.length <= 2 ? " few" : "")}>
      <div className="between">
        <div>
          <h2>{exp.test ? "Модели на одном старте" : "Видео по эпохам"}</h2>
          <small>
            {exp.test || all
              ? start
              : "Шаг 100 · эпохи 1, 101, 201…" + (start ? " · " + start : "")}
          </small>
        </div>
        <div className="tools">
          {levels.length > 1 && (
            <Field
              label="Старт для сравнения"
              value={start}
              options={options(levels)}
              onChange={(v) => {
                choose(v);
                changePage(0);
              }}
            />
          )}
          {!exp.test && videos.length > 0 && (
            <select
              aria-label="Показать записи"
              value={all ? "all" : "milestones"}
              onChange={(e) => {
                setAll(e.target.value === "all");
                changePage(0);
              }}
            >
              <option value="milestones">С шагом 100</option>
              <option value="all">Все эпохи</option>
            </select>
          )}
          {available.length > PAGE_SIZE && (
            <>
              <button
                aria-label="Предыдущие записи"
                disabled={!page}
                onClick={() => changePage(page - 1)}
              >
                <ChevronLeft size={16} />
              </button>
              <small>
                {page + 1} / {Math.ceil(available.length / PAGE_SIZE)}
              </small>
              <button
                aria-label="Следующие записи"
                disabled={(page + 1) * PAGE_SIZE >= available.length}
                onClick={() => changePage(page + 1)}
              >
                <ChevronRight size={16} />
              </button>
            </>
          )}
          {pinned && visible.length > clips.length && (
            <button onClick={() => pin(null)}>Добавить новые записи</button>
          )}
        </div>
      </div>
      {clips.length ? (
        <Timeline
          key={clips.map((r) => r.id).join(",")}
          clips={clips}
          names={options(env.models)}
          open={open}
          pin={pin}
          gray={gray}
          toggle={toggle}
        />
      ) : (
        <p>
          {!exp.test && exp.cfg.record === "off"
            ? "Для этого эксперимента запись обучения отключена."
            : !rows.length
              ? "Здесь появится первая запись забега."
              : "Для этого старта нет записей выбранных эпох."}
        </p>
      )}
    </section>
  );
}
