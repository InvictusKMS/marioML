import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Pause,
  Play,
  ChevronLeft,
  ChevronRight,
  Download,
  Film,
} from "lucide-react";
import {
  api,
  decode,
  fileURL,
  fmt,
  labels,
  offline,
  outcomes,
  pad,
} from "./api";

function Pixels({ pixels, index }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    const ctx = ref.current.getContext("2d"),
      image = ctx.createImageData(84, 84);
    for (let i = 0; i < 84 * 84; i++) {
      const shade = pixels[index * 84 * 84 + i];
      image.data[i * 4] = image.data[i * 4 + 1] = image.data[i * 4 + 2] = shade;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }, [pixels, index]);
  return <canvas width={84} height={84} ref={ref} />;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function Network({ chunk, step }) {
  const { hidden, scores, pressed } = step;
  const [focus, setFocus] = useState(null);
  const { buttons, weights, bias } = chunk;
  const order = ["left", "right", "y", "b"]
    .map((b) => buttons.indexOf(b))
    .filter((i) => i >= 0);
  const active =
    focus ?? order.reduce((a, b) => (scores[a] >= scores[b] ? a : b));
  const terms = weights.map((w) => w.map((v, n) => v * hidden[n]));
  const logit = terms[active].reduce((s, v) => s + v, bias[active]);
  const impact = terms[active].map(
    (v) => 100 * (sigmoid(logit) - sigmoid(logit - v)),
  );
  const strongest = impact.reduce(
    (a, v, i) => (Math.abs(v) > Math.abs(impact[a]) ? i : a),
    0,
  );
  const peak = Math.max(0.01, ...terms.flat().map(Math.abs));
  return (
    <div className="network">
      <div className="between">
        <b>12 нейронов</b>
        <b>Действия</b>
      </div>
      <div className="graph">
        <svg viewBox="0 0 220 360" preserveAspectRatio="none">
          {order.map((idx, j) =>
            terms[idx].map((v, i) => {
              const x = 30 * i + 15,
                y = (360 * (j + 0.5)) / order.length,
                scale = Math.sqrt(Math.abs(v) / peak);
              return (
                <path
                  key={idx + "-" + i}
                  d={`M3 ${x} C100 ${x} 125 ${y} 220 ${y}`}
                  fill="none"
                  stroke={v > 0 ? "#0c9476" : "#e64a27"}
                  strokeWidth={0.45 + scale * 2.1}
                  opacity={scale * (idx === active ? 0.97 : 0.26)}
                />
              );
            }),
          )}
        </svg>
        <div className="units">
          {hidden.map((v, i) => (
            <div key={i} title={"Активация " + fmt(v, 5)}>
              <small>N{String(i + 1).padStart(2, "0")}</small>
              <span style={{ background: v < 0 ? "#ffe5dc" : "#dbf3ec" }}>
                <i
                  style={{
                    transform: "scale(" + Math.sqrt(Math.abs(v)) + ")",
                    background: v < 0 ? "#e64a27" : "#0c9476",
                  }}
                />
              </span>
            </div>
          ))}
        </div>
        <div className="choices">
          {order.map((i) => (
            <div key={i}>
              <button
                className={
                  (pressed[i] ? "down " : "") + (active === i ? "focused" : "")
                }
                aria-pressed={focus === i}
                onClick={() => setFocus(focus === i ? null : i)}
              >
                <span className="inline">
                  <kbd>
                    {buttons[i] === "left" ? (
                      <ArrowLeft size={15} />
                    ) : buttons[i] === "right" ? (
                      <ArrowRight size={15} />
                    ) : (
                      buttons[i].toUpperCase()
                    )}
                  </kbd>
                  {labels[buttons[i]]}
                </span>
                <strong>{fmt(scores[i] * 100)}%</strong>
                <span className="meter">
                  <i style={{ width: scores[i] * 100 + "%" }} />
                </span>
              </button>
            </div>
          ))}
        </div>
      </div>
      <div className="impact">
        <div className="between">
          <b>{labels[buttons[active]]}</b>
          <small>Вклад в оценку</small>
        </div>
        <p>
          {Math.abs(impact[strongest]) < 0.005 ? (
            "Вклад каждого нейрона меньше 0,005 п. п."
          ) : (
            <>
              Сильнее всего влияет{" "}
              <b>N{String(strongest + 1).padStart(2, "0")}</b> &nbsp;
              <b className={impact[strongest] > 0 ? "green" : "accent"}>
                {impact[strongest] > 0 ? "+" : ""}
                {fmt(impact[strongest], 2)} п. п.
              </b>
            </>
          )}
        </p>
        <div className="terms">
          {impact.map((v, i) => (
            <span key={i} title={`N${i + 1} · ${fmt(v, 3)} п. п.`}>
              <i
                style={{
                  height:
                    (Math.abs(v) / (Math.max(...impact.map(Math.abs)) || 1)) *
                      49 +
                    "%",
                  background: v < 0 ? "#e64a27" : "#0c9476",
                  [v < 0 ? "top" : "bottom"]: "50%",
                }}
              />
            </span>
          ))}
        </div>
        <small>
          Выберите действие для разбора. Зелёные линии усиливают сигнал, красные
          ослабляют.
        </small>
      </div>
    </div>
  );
}

function Playback({ query, run, cat }) {
  const [frame, setFrame] = useState(0),
    [playing, setPlaying] = useState(false),
    [speed, setSpeed] = useState(1);
  const [cache, setCache] = useState({}),
    [error, setError] = useState("");
  const page = Math.floor(frame / cat.page),
    chunk = cache[page],
    last = run.frames - 1;
  const offset = frame % cat.page;
  const step = chunk?.steps[offset];
  useEffect(() => {
    let disposed = false;
    const ctrl = new AbortController();
    async function load() {
      for (const id of [page, page + 1]) {
        if (id * cat.page > last || cache[id]) continue;
        try {
          const result = await api(
            "frames",
            { ...query, page: id },
            null,
            ctrl.signal,
          );
          if (disposed) return;
          result.pixels = decode(result.images);
          delete result.images;
          setCache((old) =>
            Object.fromEntries(
              Object.entries({ ...old, [id]: result }).filter(
                ([k]) => Math.abs(+k - page) <= 1,
              ),
            ),
          );
        } catch (e) {
          if (!disposed && id === page) {
            setError(e.message);
            setPlaying(false);
          }
        }
      }
    }
    setError("");
    load();
    return () => {
      disposed = true;
      ctrl.abort();
    };
  }, [page]);
  // Anchor playback to wall time rather than the refresh rate of the monitor.
  useEffect(() => {
    if (!playing || !chunk) return;
    const start = performance.now(),
      origin = frame;
    let id;
    function tick(t) {
      const next = Math.min(
        last,
        origin + Math.floor((Math.max(0, t - start) * speed * cat.fps) / 1000),
      );
      setFrame(next);
      if (next >= last) setPlaying(false);
      else id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, chunk, speed]);
  const seek = (n) => {
    setPlaying(false);
    setFrame(Math.max(0, Math.min(n, last)));
  };
  function toggle() {
    if (frame === last) setFrame(0);
    setPlaying(!playing);
  }
  return (
    <>
      <div className="playback">
        <div className="screen">
          <div className="between">
            <h3>
              Кадр {frame + 1} <small>/ {run.frames}</small>
            </h3>
            <span>
              {fmt(frame / cat.fps, 2)} с &nbsp; · &nbsp; {fmt(step?.distance)}{" "}
              px
            </span>
          </div>
          <button
            className="viewport"
            onClick={toggle}
            aria-label="Воспроизведение"
            disabled={!step}
          >
            {step ? (
              <Pixels pixels={chunk.pixels} index={offset + 3} />
            ) : (
              <span>{error || "Читаем кадры…"}</span>
            )}
          </button>
          <input
            type="range"
            min={0}
            max={last}
            value={frame}
            aria-label="Кадр записи"
            onChange={(e) => seek(+e.target.value)}
          />
          <div className="between control">
            <div className="inline">
              <button
                aria-label="Предыдущий кадр"
                disabled={!frame}
                onClick={() => seek(frame - 1)}
              >
                <ChevronLeft />
              </button>
              <button
                className="primary"
                aria-label={playing ? "Пауза" : "Смотреть"}
                disabled={!step}
                onClick={toggle}
              >
                {playing ? (
                  <Pause size={16} fill="currentColor" />
                ) : (
                  <Play size={16} fill="currentColor" />
                )}
              </button>
              <button
                aria-label="Следующий кадр"
                disabled={frame === last}
                onClick={() => seek(frame + 1)}
              >
                <ChevronRight />
              </button>
            </div>
            <select
              aria-label="Скорость"
              value={speed}
              onChange={(e) => setSpeed(+e.target.value)}
            >
              {[0.25, 0.5, 1, 2].map((s) => (
                <option key={s} value={s}>
                  {fmt(s, 2)}×
                </option>
              ))}
            </select>
          </div>
          <div className="between">
            <b>Вход сети</b>
            <small>4 × 84 × 84</small>
          </div>
          <div className="stack">
            {step &&
              [0, 1, 2, 3].map((i) => (
                <div key={i}>
                  <Pixels pixels={chunk.pixels} index={offset + i} />
                  <small>#{Math.max(1, frame + i - 2)}</small>
                </div>
              ))}
          </div>
        </div>
        {step && <Network chunk={chunk} step={step} />}
      </div>
      <div className="pressed">
        <span>Нажатые кнопки</span>
        <b>
          {step
            ? chunk.buttons
                .filter((b, i) => step.pressed[i])
                .map((b) => labels[b])
                .join(" + ") || "Нет нажатий"
            : "—"}
        </b>
      </div>
      <p>
        Порог 50%. При конфликте стрелок действует более сильный сигнал, при
        равенстве обе отпускаются. Вклад показывает, как изменится оценка без
        отдельного нейрона.
      </p>
    </>
  );
}

export function Inspector({ series, data, cat, epoch, choose, submit, busy }) {
  const [level, setLevel] = useState(1);
  const [media, setMedia] = useState(null);
  const [error, setError] = useState("");
  const row = data.rows[epoch - 1],
    run = row.runs?.[level - 1] || row;
  const query = { series, epoch, level };
  const file = (name) => fileURL(series, epoch, level, name);
  const job = cat.job;
  useEffect(() => {
    if (offline) return;
    let alive = true;
    setMedia(null);
    api("media", query)
      .then((m) => {
        if (alive) setMedia(m);
      })
      .catch((e) => {
        if (alive) setError(e.message);
      });
    return () => {
      alive = false;
    };
  }, [series, epoch, level, job?.running]);
  const rendered = media?.analysis;
  return (
    <section className="panel inspector">
      <div className="between">
        <h2>Разбор забега</h2>
        <div className="tools">
          <button
            disabled={epoch === 1}
            aria-label="Предыдущая эпоха"
            onClick={() => choose(epoch - 1)}
          >
            <ChevronLeft size={16} />
          </button>
          <select
            aria-label="Эпоха"
            value={epoch}
            onChange={(e) => choose(+e.target.value)}
          >
            {data.rows.map((r) => (
              <option key={r.epoch} value={r.epoch}>
                Эпоха {r.epoch}
              </option>
            ))}
          </select>
          <button
            disabled={epoch === data.rows.length}
            aria-label="Следующая эпоха"
            onClick={() => choose(epoch + 1)}
          >
            <ChevronRight size={16} />
          </button>
          {row.runs && (
            <select
              aria-label="Уровень"
              value={level}
              onChange={(e) => setLevel(+e.target.value)}
            >
              {row.runs.map((r, i) => (
                <option key={i} value={i + 1}>
                  {r.name}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>
      <div className="facts">
        {[
          ["Итог", outcomes[run.reason] || run.reason],
          ["Оценка", fmt(run.fitness, 2)],
          ["Дистанция", fmt(run.distance_px) + " px"],
          ["Время", fmt(run.elapsed_s, 2) + " с"],
          ["Монеты", fmt(run.coins_gained)],
          ["Ягоды", fmt(run.berries_eaten)],
          ["Бонус", fmt(run.pickup_reward)],
          ["Путь", fmt(run.path_px) + " px"],
        ].map(([label, v]) => (
          <div key={label}>
            <small>{label}</small>
            <b>{v}</b>
          </div>
        ))}
      </div>
      {!offline ? (
        <Playback key={epoch + "-" + level} query={query} run={run} cat={cat} />
      ) : (
        <p>
          Для покадрового разбора откройте панель командой{" "}
          <code>python report.py</code>. Готовая схема доступна в папке эпохи
          после рендеринга.
        </p>
      )}
      <div className="tools downloads">
        {!offline && (
          <button
            disabled={busy}
            onClick={() => {
              setError("");
              submit("analyze", query).catch((e) => setError(e.message));
            }}
          >
            <Film size={15} />
            {rendered ? "Обновить MP4" : "Создать MP4 со схемой"}
          </button>
        )}
        {(offline || rendered) && (
          <>
            <a href={file("analysis.mp4")} target="_blank">
              Открыть MP4 ↗
            </a>
            <a href={file("predictions.csv")}>Вклады CSV</a>
          </>
        )}
        <a href={file("run.mkv")} download>
          <Download size={15} /> Исходник MKV
        </a>
        <a href={file("samples.csv")} download>
          Журнал CSV
        </a>
        <a href={file("weights.npz")} download>
          Веса NPZ
        </a>
      </div>
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
