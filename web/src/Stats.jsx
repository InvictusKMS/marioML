import { useState, useMemo } from "react";
import {
  Trophy,
  Route,
  Flag,
  Layers,
  ArrowUpRight,
  Download,
  ChevronLeft,
  ChevronRight,
  Play,
  Video,
} from "lucide-react";
import { fmt, goals, outcomes, download, url, offline, pad } from "./api";

const maxOf = (items) => items.reduce((a, b) => Math.max(a, b), -Infinity);
const sum = (items) => items.reduce((a, b) => a + b, 0);
function Spark({ values, color }) {
  const step = Math.max(1, Math.ceil(values.length / 40));
  const pts = [];
  for (let i = 0; i < values.length; i += step)
    pts.push(maxOf(values.slice(i, i + step)));
  const low = Math.min(...pts),
    high = Math.max(...pts);
  const coords = pts.map((v, i) => [
    pts.length === 1 ? 49 : (i / (pts.length - 1)) * 92,
    high === low ? 19 : 32 - ((v - low) / (high - low)) * 26,
  ]);
  return (
    <svg viewBox="-4 0 100 40" className="spark" style={{ color }}>
      <path
        d={`M${coords.join("L")}V38H0Z`}
        fill="currentColor"
        opacity=".07"
      />
      <polyline
        points={coords.join(" ")}
        stroke="currentColor"
        strokeWidth="2"
        fill="none"
        strokeLinejoin="round"
      />
      <circle
        cx={coords.at(-1)[0]}
        cy={coords.at(-1)[1]}
        r="3"
        fill="currentColor"
      />
    </svg>
  );
}
export function Metrics({ rows, best }) {
  const lead = rows[best - 1];
  const finished = rows.map(goals),
    attempts = sum(rows.map((r) => r.runs?.length || 1));
  const distance = rows.map((r) => r.distance_px);
  const first = rows[0];
  const gain = lead.fitness - first.fitness;
  const stats = [
    [
      Layers,
      "Эпохи",
      fmt(rows.length),
      "Забегов · " + fmt(attempts),
      rows.map((r) => r.epoch),
      "#7c879a",
    ],
    [
      Route,
      "Рекорд дистанции",
      fmt(maxOf(distance)),
      rows[0].runs ? "Сумма по картам, px" : "От старта, px",
      distance,
      "#2978d6",
    ],
    [
      Trophy,
      "Оценка лидера",
      fmt(lead.fitness),
      `${gain > 0 ? "+" : ""}${fmt(gain)} к первой эпохе`,
      rows.map((r) => r.fitness),
      "#e95030",
    ],
    [
      Flag,
      "Финиши",
      fmt(sum(finished)),
      fmt((100 * sum(finished)) / attempts) + "% забегов",
      finished,
      "#229679",
    ],
  ];
  return (
    <div className="panel metrics">
      {stats.map(([Icon, title, val, caption, values, color]) => (
        <div key={title}>
          <div className="inline muted">
            <Icon size={16} />
            {title}
          </div>
          <strong>{val}</strong>
          <small>{caption}</small>
          <Spark values={values} color={color} />
        </div>
      ))}
    </div>
  );
}
const metrics = {
  fitness: "Оценка",
  distance_px: "Дистанция, px",
  elapsed_s: "Время, с",
  coins_gained: "Монеты",
  berries_eaten: "Ягоды",
  pickup_reward: "Бонус за сбор",
  path_px: "Путь, px",
  progress_px: "Смещение, px",
  goals: "Финиши",
  died: "Смерти",
};
export function Curve({ points, epochs, open, compare = true }) {
  const [focus, setFocus] = useState(null);
  const n = points.length,
    w = 720,
    h = 225,
    i = Math.min(focus ?? n - 1, n - 1);
  const rec = useMemo(() => {
    let max = -Infinity;
    return points.map((v) => (max = Math.max(max, v)));
  }, [points]);
  const lo = Math.min(0, -maxOf(points.map((v) => -v))),
    hi = Math.max(0, maxOf(points));
  const top = hi === lo ? lo + 1 : hi,
    gap = (top - lo) / 4;
  const x = (k) => (n === 1 ? w / 2 : (k * w) / (n - 1)),
    y = (v) => h - ((v - lo) * h) / (top - lo);
  const line = points.map((v, j) => [x(j), y(v)]).join(" ");
  const record = compare
    ? rec
        .map((v, j) =>
          !j ? `M${x(j)},${y(v)}` : v === rec[j - 1] ? "" : `H${x(j)}V${y(v)}`,
        )
        .join("") +
      "H" +
      x(n - 1)
    : "";
  const ticks = Math.min(6, n);
  return (
    <div className="chart">
      <div
        className="plot"
        tabIndex={0}
        role="slider"
        aria-label="Эпоха на графике"
        aria-valuenow={epochs[i]}
        aria-valuemin={epochs[0]}
        aria-valuemax={epochs.at(-1)}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setFocus(Math.max(i - 1, 0));
          if (e.key === "ArrowRight") setFocus(Math.min(i + 1, n - 1));
          if (e.key === "Enter") open(epochs[i]);
        }}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          setFocus(
            Math.max(
              0,
              Math.min(
                n - 1,
                Math.round(((e.clientX - r.left) / r.width) * (n - 1)),
              ),
            ),
          );
        }}
        onPointerLeave={() => setFocus(null)}
        onClick={() => open(epochs[i])}
      >
        {Array.from({ length: 5 }, (_, k) => (
          <div key={k} className="gridline" style={{ top: k * 25 + "%" }}>
            <span>{fmt(top - gap * k, gap < 1 ? 4 : 1)}</span>
          </div>
        ))}
        <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
          <path
            d={`M${line}L${x(n - 1)},${h}H${x(0)}Z`}
            fill="#e1e9f1"
            opacity=".65"
          />
          <polyline
            points={line}
            vectorEffect="non-scaling-stroke"
            stroke={compare ? "#8ea2bb" : "#e74826"}
            strokeWidth="1.5"
            strokeLinejoin="round"
            fill="none"
          />
          {compare && (
            <path
              d={record}
              stroke="#e74826"
              vectorEffect="non-scaling-stroke"
              strokeWidth="2.3"
              fill="none"
            />
          )}
        </svg>
        {Array.from({ length: ticks }, (_, k) => {
          const ix = ticks === 1 ? 0 : Math.round((k / (ticks - 1)) * (n - 1));
          return (
            <small key={k} style={{ left: (x(ix) / w) * 100 + "%" }}>
              {fmt(epochs[ix])}
            </small>
          );
        })}
        <div
          className="marker"
          style={{
            left: (x(i) / w) * 100 + "%",
            top: (y(compare ? rec[i] : points[i]) / h) * 100 + "%",
          }}
        />
        {focus !== null && (
          <div className="cross" style={{ left: (x(i) / w) * 100 + "%" }}>
            <div className={i < (n - 1) / 2 ? "tip" : "tip flip"}>
              <b>Эпоха {epochs[i]}</b>
              <br />
              Значение &nbsp;{fmt(points[i], 4)}
              {compare && (
                <>
                  <br />
                  Максимум &nbsp;{fmt(rec[i], 4)}
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
export function Trend({ rows, open }) {
  const [metric, setMetric] = useState("fitness"),
    [range, setRange] = useState(0),
    [level, setLevel] = useState(0);
  const tail = rows.slice(-range);
  const values = tail.map((r) => (level ? r.runs[level - 1] : r));
  const points = values.map((r) =>
    metric === "goals"
      ? goals(r)
      : metric === "died" && r.runs
        ? sum(r.runs.map((a) => +a.died))
        : +(r[metric] ?? 0),
  );
  const compare = !["elapsed_s", "died"].includes(metric);
  return (
    <section className="panel trend">
      <div className="between">
        <h2>Динамика обучения</h2>
        <div className="tools">
          {rows[0].runs && (
            <select
              aria-label="Уровень графика"
              value={level}
              onChange={(e) => setLevel(+e.target.value)}
            >
              <option value="0">Все карты</option>
              {rows[0].runs.map((r, i) => (
                <option key={i} value={i + 1}>
                  {r.name}
                </option>
              ))}
            </select>
          )}
          <select
            aria-label="Метрика"
            value={metric}
            onChange={(e) => setMetric(e.target.value)}
          >
            {Object.entries(metrics)
              .filter(([k]) => k in values[0] || k === "goals")
              .map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
          </select>
        </div>
      </div>
      <div className="between legend">
        <div className="inline">
          {compare && <span className="seriesLine">Максимум</span>}
          <span className={"seriesLine " + (compare ? "blue" : "")}>
            За эпоху
          </span>
        </div>
        <select
          aria-label="Период"
          value={range}
          onChange={(e) => setRange(+e.target.value)}
        >
          <option value="0">Все эпохи</option>
          <option value="100">Последние 100</option>
          <option value="25">Последние 25</option>
        </select>
      </div>
      <Curve
        epochs={tail.map((r) => r.epoch)}
        points={points}
        open={open}
        compare={compare}
      />
      <div className="between trendFoot">
        <small>
          Эпохи {tail[0].epoch} – {tail.at(-1).epoch}
        </small>
        <small>
          Среднее &nbsp; <b>{fmt(sum(points) / points.length, 2)}</b>
        </small>
      </div>
    </section>
  );
}
export function Movie({ series, data, submit, busy, open }) {
  const [error, setError] = useState("");
  const row = data.rows[data.best - 1];
  const src = offline
    ? data.gameplay
    : url("movie", { series, epoch: data.best, video: data.gameplay });
  return (
    <section className="panel movie">
      <div className="between">
        <h2>Лучший забег</h2>
        <button className="tag" onClick={() => open(data.best)}>
          <Trophy size={14} />
          Эпоха {data.best}
        </button>
      </div>
      {data.gameplay && !error ? (
        <video
          key={src}
          preload="auto"
          muted
          controls
          playsInline
          src={src}
          onError={() => setError("Видео недоступно в этом браузере.")}
        />
      ) : (
        <div className="missing">
          <Video size={28} />
          <span>{error || "Цветной повтор ещё не создан"}</span>
          {!offline && (
            <button
              disabled={busy}
              onClick={() => {
                setError("");
                submit("movie", { series }).catch((e) => setError(e.message));
              }}
            >
              Создать видео
            </button>
          )}
        </div>
      )}
      <div className="between videoFoot">
        <div>
          <b>{fmt(row.distance_px)} px</b> &nbsp; · &nbsp;{" "}
          {fmt(row.elapsed_s, 2)} с
        </div>
        <div className="inline">
          {data.gameplay && (
            <a
              href={src}
              className="muted"
              download="best.mp4"
              aria-label="Скачать цветную запись"
              title="Скачать MP4"
            >
              <Download size={16} />
            </a>
          )}
          <button className="link" onClick={() => open(data.best)}>
            Разобрать <ArrowUpRight size={15} />
          </button>
        </div>
      </div>
    </section>
  );
}
export function History({ rows, best, open, compact, showAll }) {
  const [page, setPage] = useState(0),
    [reason, setReason] = useState(""),
    [order, setOrder] = useState("epoch");
  const filtered = rows
    .filter(
      (r) =>
        !reason ||
        (reason === "goal"
          ? goals(r) > 0
          : reason === "death"
            ? r.died
            : (r.runs || [r]).some((a) => a.reason === reason)),
    )
    .reverse()
    .sort((a, b) => b[order] - a[order]);
  const limit = compact ? 6 : 15;
  const exportCSV = () => {
    const records = filtered.flatMap((r) =>
      (r.runs || [r]).map((a) => [
        r.epoch,
        a.name || 1,
        ...[
          "reason",
          "fitness",
          "distance_px",
          "elapsed_s",
          "coins_gained",
          "berries_eaten",
          "pickup_reward",
          "frames",
          "progress_px",
          "path_px",
          "skipped_jumps",
        ].map((k) => a[k]),
        r.fitness,
        r.parent_a,
        r.parent_b,
        r.sigma,
      ]),
    );
    download(
      [
        [
          "Эпоха",
          "Уровень",
          "Итог",
          "Оценка карты",
          "Дистанция",
          "Время",
          "Монеты",
          "Ягоды",
          "Бонус",
          "Кадры",
          "Смещение",
          "Путь",
          "Пропуски",
          "Оценка эпохи",
          "Родитель A",
          "Родитель B",
          "Мутация",
        ],
        ...records,
      ],
      "training",
    );
  };
  return (
    <section className="panel history">
      <div className="between">
        <h2>{compact ? "Последние забеги" : "Все забеги"}</h2>
        {compact ? (
          <button className="link" onClick={showAll}>
            Все эпохи <ArrowUpRight size={16} />
          </button>
        ) : (
          <div className="tools">
            <select
              aria-label="Исход"
              value={reason}
              onChange={(e) => {
                setReason(e.target.value);
                setPage(0);
              }}
            >
              <option value="">Все исходы</option>
              {Object.entries(outcomes)
                .filter(([k]) => k !== "series")
                .map(([k, v]) => (
                  <option key={k} value={k}>
                    {v}
                  </option>
                ))}
            </select>
            <select
              aria-label="Сортировка"
              value={order}
              onChange={(e) => {
                setOrder(e.target.value);
                setPage(0);
              }}
            >
              <option value="epoch">Сначала новые</option>
              <option value="fitness">По оценке</option>
              <option value="distance_px">По дистанции</option>
            </select>
            <button onClick={exportCSV}>
              <Download size={15} /> CSV
            </button>
          </div>
        )}
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Эпоха",
                "Дистанция",
                "Время",
                "Монеты",
                "Ягоды",
                "Оценка",
                "Итог",
                "",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.slice(page * limit, (page + 1) * limit).map((r) => (
              <tr key={r.epoch} onClick={() => open(r.epoch)}>
                <td>
                  <b>#{pad(r.epoch)}</b>{" "}
                  {r.epoch === best && <Trophy size={14} className="accent" />}
                </td>
                <td>{fmt(r.distance_px)} px</td>
                <td>{fmt(r.elapsed_s, 2)} с</td>
                <td>{fmt(r.coins_gained)}</td>
                <td>{fmt(r.berries_eaten)}</td>
                <td>
                  <b>{fmt(r.fitness, 2)}</b>
                </td>
                <td>
                  <span className={"result " + r.reason}>
                    {r.runs
                      ? `${r.goals}/${r.runs.length} финишей`
                      : outcomes[r.reason] || r.reason}
                  </span>
                </td>
                <td>
                  <button
                    className="bare"
                    aria-label={"Разобрать эпоху " + r.epoch}
                  >
                    <Play size={15} />
                    Разбор
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!compact && (
        <div className="pager">
          <small>
            {filtered.length
              ? `${page * limit + 1} – ${Math.min((page + 1) * limit, filtered.length)} из ${filtered.length}`
              : "Нет подходящих эпох"}
          </small>
          <button
            disabled={!page}
            onClick={() => setPage(page - 1)}
            aria-label="Назад"
          >
            <ChevronLeft size={16} />
          </button>
          <button
            disabled={(page + 1) * limit >= filtered.length}
            onClick={() => setPage(page + 1)}
            aria-label="Далее"
          >
            <ChevronRight size={16} />
          </button>
        </div>
      )}
    </section>
  );
}

export function Progress({ rows, config }) {
  const n = Math.min(100, Math.floor(rows.length / 2));
  const [level, setLevel] = useState(0);
  const all = rows.flatMap((r) => r.runs || [r]);
  const values = level ? rows.map((r) => r.runs[level - 1]) : rows;
  function averages(items) {
    const runs = items.flatMap((r) => r.runs || [r]);
    const mean = (key) => sum(items.map((r) => r[key] ?? 0)) / items.length;
    const rate = (check) => (100 * runs.filter(check).length) / runs.length;
    return [
      ["Оценка", mean("fitness"), ""],
      ["Дистанция", mean("distance_px"), " px"],
      ["Время", mean("elapsed_s"), " с"],
      ["Монеты", mean("coins_gained"), ""],
      ["Ягоды", mean("berries_eaten"), ""],
      ["Финиши", rate((r) => r.reason === "goal"), "%"],
      ["Смерти", rate((r) => r.died), "%"],
      ["Остановки", rate((r) => r.reason === "stalled"), "%"],
      ["Лимит времени", rate((r) => r.reason === "timeout"), "%"],
    ].filter(
      ([k]) =>
        items[0].coins_gained != null || !["Монеты", "Ягоды"].includes(k),
    );
  }
  const early = n ? averages(values.slice(0, n)) : [],
    recent = n ? averages(values.slice(-n)) : [];
  return (
    <section className="panel progress">
      <div className="between">
        <h2>Изменение результатов</h2>
        {rows[0].runs && (
          <select
            aria-label="Уровень сравнения"
            value={level}
            onChange={(e) => setLevel(+e.target.value)}
          >
            <option value="0">Все карты</option>
            {rows[0].runs.map((r, i) => (
              <option key={i} value={i + 1}>
                {r.name}
              </option>
            ))}
          </select>
        )}
      </div>
      {n ? (
        <>
          <p>
            Средние значения в начале и конце серии. Доли исходов рассчитаны по
            отдельным забегам.
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Показатель</th>
                  <th>Эпохи 1 – {n}</th>
                  <th>
                    Эпохи {rows.length - n + 1} – {rows.length}
                  </th>
                  <th>Разница</th>
                </tr>
              </thead>
              <tbody>
                {early.map(([metric, first, unit], i) => {
                  const last = recent[i][1],
                    delta = last - first;
                  return (
                    <tr key={metric}>
                      <td>{metric}</td>
                      <td>
                        {fmt(first, 2)}
                        {unit}
                      </td>
                      <td>
                        {fmt(last, 2)}
                        {unit}
                      </td>
                      <td>
                        <b>
                          {delta > 0 ? "+" : ""}
                          {fmt(delta, 2)}
                          {unit === "%" ? " п. п." : unit}
                        </b>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p>Сравнение появится после второй эпохи.</p>
      )}
      <details>
        <summary>
          Параметры и итоги серии <ChevronRight size={15} />
        </summary>
        <p>
          За всю серию · {fmt(sum(all.map((r) => r.elapsed_s)))} игровых секунд
          · {fmt(sum(all.map((r) => r.frames)))} решений ·{" "}
          {fmt(all.filter((r) => r.died).length)} смертей
        </p>
        <p>
          Лимит {config.limit} с · простой {config.stall} с · начальное число{" "}
          {config.seed} · монета +{config.coin_reward ?? 0} · ягода +
          {config.berry_reward ?? 0}
        </p>
      </details>
    </section>
  );
}
