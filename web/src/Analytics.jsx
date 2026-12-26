import { useState, useEffect, useRef } from "react";
import { api, fmt, download, outcomes } from "./api";
import { Field, layerName, buttons } from "./Builder";
import { options, rewards, Checks } from "./Training";
export const splits = {
  train: "Обучение",
  repeat: "Повторение",
  validation: "Валидация",
  test: "Проверка",
};
const sum = (r, f) => r.reduce((s, x) => s + f(x), 0);
const mean = (r, f) => (r.length ? sum(r, f) / r.length : null);
const distance = (r) => r.counts.pixel,
  fit = (r) => r.fitness;
const max = (r, f) =>
  r.length ? r.reduce((v, x) => Math.max(v, f(x)), -Infinity) : null;
const colors = ["#126c76", "#e74925", "#5356b1", "#947125", "#2d8847"];
export function Figures({ values }) {
  return (
    <div className="figures">
      {Object.entries(values).map(([label, v]) => (
        <div key={label}>
          <small>{label}</small>
          <strong>{typeof v === "string" ? v : fmt(v, 2)}</strong>
        </div>
      ))}
    </div>
  );
}
export function Chart({ lines, open, unit = "Забег" }) {
  const [at, hover] = useState(null);
  const sets = lines.filter((l) => l.values.length);
  if (!sets.length) return <p>Пока нет измерений.</p>;
  const n = Math.max(...sets.map((l) => l.values.length));
  let lo = Infinity,
    hi = -Infinity;
  for (const line of sets)
    for (const v of line.values) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  const x = (i) => (n === 1 ? 400 : (i * 790) / (n - 1) + 5),
    y = (v) => (hi === lo ? 100 : 185 - (170 * (v - lo)) / (hi - lo));
  const i = Math.min(n - 1, at ?? n - 1);
  return (
    <div className="plot">
      <div className="tools">
        <small>
          {unit} {i + 1}
        </small>
        {sets.map((l, j) => (
          <b key={j} style={{ color: colors[j % 5] }}>
            {l.name} · {fmt(l.values[i], 5)}
          </b>
        ))}
      </div>
      <svg
        viewBox="0 0 800 200"
        preserveAspectRatio="none"
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          hover(Math.round(((e.clientX - box.left) / box.width) * (n - 1)));
        }}
        onMouseLeave={() => hover(null)}
        onClick={() => open?.(i)}
      >
        {[15, 57, 100, 143, 185].map((h) => (
          <line key={h} x1={0} y1={h} x2={800} y2={h} stroke="#e5e9ee" />
        ))}
        <line
          x1={x(i)}
          x2={x(i)}
          y1={0}
          y2={200}
          stroke="#81919b"
          strokeDasharray="3 4"
        />
        {sets.map((l, j) => (
          <g key={j}>
            <polyline
              fill="none"
              stroke={colors[j % 5]}
              strokeWidth={2}
              points={l.values
                .map((v, k) =>
                  k % Math.ceil(n / 2000) === 0 || k === l.values.length - 1
                    ? x(k) + "," + y(v)
                    : "",
                )
                .join(" ")}
            />
            {l.values[i] != null && (
              <circle
                cx={x(i)}
                cy={y(l.values[i])}
                r={4}
                fill={colors[j % 5]}
              />
            )}
          </g>
        ))}
      </svg>
      <div className="between">
        <small>1</small>
        <small>
          Диапазон {fmt(lo, 5)} … {fmt(hi, 5)}
        </small>
        <small>{n}</small>
      </div>
    </div>
  );
}
export function skills(rows) {
  if (!rows.length) return {};
  const avg = mean(rows, distance),
    wall = sum(rows, (r) => r.wall);
  const count = (k) => sum(rows, (r) => r.counts[k]);
  return {
    Забеги: rows.length,
    "Ср. дистанция, пкс": avg,
    "Рекорд, пкс": max(rows, distance),
    "Ср. оценка": mean(rows, fit),
    "Лучшая оценка": max(rows, fit),
    "Финиши, %": (100 * count("goal")) / rows.length,
    "Смерти, %": (100 * count("death")) / rows.length,
    "До финиша, с": mean(
      rows.filter((r) => r.counts.goal),
      (r) => r.counts.second,
    ),
    Монеты: count("coin"),
    Ягоды: count("berry"),
    Посадки: count("mounts"),
    "Верхом, %": count("pixel")
      ? (100 * count("mounted_px")) / count("pixel")
      : null,
    Улучшения: count("upgrades"),
    Жизни: count("life"),
    "Разброс пути, σ": Math.sqrt(mean(rows, (r) => (distance(r) - avg) ** 2)),
    "Решение, мс":
      sum(rows, (r) => r.ms * r.frames) / sum(rows, (r) => r.frames),
    "Работа, мин": wall / 60,
    "Забегов в час": (3600 * rows.length) / wall,
  };
}
export function Trend({ rows, open }) {
  const [metric, choose] = useState("pixel"),
    [window, setWindow] = useState(10);
  let values = rows.map((r) => r[metric] ?? r.counts[metric]),
    acc = 0;
  const w = Math.max(1, Math.floor(window));
  const rolling = values.map((v, i) => {
    acc += v - (values[i - w] || 0);
    return acc / Math.min(i + 1, w);
  });
  return (
    <section>
      <div className="between">
        <h2>Динамика результатов</h2>
        <div className="formline">
          <Field
            label="Метрика"
            value={metric}
            options={{
              pixel: "Дистанция",
              fitness: "Оценка",
              coin: "Монеты",
              berry: "Ягоды",
              mounted_px: "Верхом",
              sigma: "Сила мутации",
              rate: "Вероятность мутации",
              ms: "Время решения",
            }}
            onChange={choose}
          />
          <Field label="Окно" min={1} value={window} onChange={setWindow} />
        </div>
      </div>
      <Chart
        lines={[
          { name: "Значение", values },
          { name: "Скользящее среднее", values: rolling },
        ]}
        open={(i) => open(rows[i])}
      />
      {rows.length > 1 && (
        <p>
          Первые и последние {Math.min(w, Math.floor(rows.length / 2))} забегов
          · среднее{" "}
          {fmt(
            mean(
              values.slice(0, Math.min(w, Math.floor(rows.length / 2))),
              (v) => v,
            ),
          )}{" "}
          →{" "}
          {fmt(
            mean(
              values.slice(-Math.min(w, Math.floor(rows.length / 2))),
              (v) => v,
            ),
          )}
        </p>
      )}
    </section>
  );
}
export function Exports({ rows }) {
  function json() {
    let a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(rows)], { type: "application/json" }),
    );
    a.download = "забеги.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  return (
    <div className="tools">
      <button
        onClick={() =>
          download(
            [
              [
                "Эпоха",
                "Поколение",
                "Модель",
                "Выборка",
                "Старт",
                "Исход",
                "Оценка",
                ...Object.values(rewards),
                ...Object.values(rewards).map((s) => "Вклад · " + s),
                ...Object.values(buttons),
              ],
              ...rows.map((r) => [
                r.epoch,
                r.generation,
                r.slot,
                splits[r.split],
                r.start,
                outcomes[r.reason],
                r.fitness,
                ...Object.keys(rewards).map((k) => r.counts[k]),
                ...Object.keys(rewards).map((k) => r.rewards[k]),
                ...Object.keys(buttons).map((k) => r.buttons[k]),
              ]),
            ],
            "забеги",
          )
        }
      >
        CSV
      </button>
      <button onClick={json}>JSON</button>
    </div>
  );
}
function Deaths({ rows, open }) {
  const [room, set] = useState("");
  const deaths = rows.filter((r) => r.reason === "death");
  if (!deaths.length) return null;
  const name = (r) =>
    r.start + " · уровень " + r.level + " · комната " + r.room.toString(16);
  const keys = [...new Set(deaths.map(name))],
    shown = deaths.filter(
      (r) => name(r) === (keys.includes(room) ? room : keys[0]),
    );
  const points = new Map();
  shown.forEach((r) => {
    const key = r.x + "," + r.y;
    points.set(key, { r, n: 1 + (points.get(key)?.n || 0) });
  });
  const scale = (k, size) => {
    const lo = -max(shown, (r) => -r[k]),
      hi = max(shown, (r) => r[k]);
    return (v) =>
      hi === lo ? size / 2 : 12 + ((size - 24) * (v - lo)) / (hi - lo);
  };
  const x = scale("x", 800),
    y = scale("y", 170);
  return (
    <section>
      <div className="between">
        <h2>Места гибели</h2>
        <Field value={room} options={options(keys)} onChange={set} />
      </div>
      <svg className="deaths" viewBox="0 0 800 170">
        {[...points].map(([k, { r, n }]) => (
          <circle
            key={k}
            cx={x(r.x)}
            cy={y(r.y)}
            r={Math.min(11, 3 + Math.sqrt(n))}
            onClick={() => open(r)}
          >
            <title>
              {k} пкс · {n} смертей
            </title>
          </circle>
        ))}
      </svg>
      <small>
        Координаты X и Y в пикселях комнаты. Нажмите точку для просмотра.
      </small>
    </section>
  );
}
export function Analytics({ rows, gens, open, exp }) {
  const [split, setSplit] = useState(exp.test ? "test" : "train"),
    [level, setLevel] = useState(""),
    [gen, setGen] = useState(""),
    [stage, setStage] = useState("");
  let selected = rows.filter(
    (r) =>
      r.split === split &&
      (!gen || r.generation === +gen) &&
      (!level || r.start === level) &&
      (!stage || r.stage === +stage),
  );
  const counts = skills(selected),
    allFrames = sum(selected, (r) => r.frames);
  const group = (f) =>
    Object.fromEntries([...new Set(rows.map(f))].map((v) => [v, v]));
  const train = rows.filter(
      (r) => r.split === "train" && (!stage || r.stage === +stage),
    ),
    validation = rows.filter(
      (r) => r.split === "validation" && (!stage || r.stage === +stage),
    );
  const tested = new Set(validation.map((r) => r.epoch)),
    leaders = train.filter((r) => tested.has(r.epoch));
  const range = max(selected, fit),
    lo = -max(selected, (r) => -r.fitness),
    bins = Array(10).fill(0);
  selected.forEach(
    (r) =>
      bins[
        Math.min(9, Math.floor(((r.fitness - lo) / (range - lo || 1)) * 10))
      ]++,
  );
  const seriesByEpoch = (rr) => {
    const grouped = new Map();
    for (const row of rr) {
      const list = grouped.get(row.epoch) || [];
      list.push(row);
      grouped.set(row.epoch, list);
    }
    return [...tested].map((e) => mean(grouped.get(e) || [], distance));
  };
  let best = -Infinity,
    stale = 0;
  const scores = new Map();
  for (const r of train) {
    let a = scores.get(r.epoch) || [];
    a.push(r);
    scores.set(r.epoch, a);
  }
  for (const group of scores.values()) {
    const v = mean(group, distance);
    if (v > best) {
      best = v;
      stale = 0;
    } else stale++;
  }
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>Навыки модели</h2>
          <Exports rows={selected} />
        </div>
        <div className="formline">
          <Field
            label="Выборка"
            options={splits}
            value={split}
            onChange={setSplit}
          />
          <Field
            label="Этап"
            value={stage}
            onChange={setStage}
            options={{
              "": "Все",
              ...Object.fromEntries(exp.cfg.stages.map((s, i) => [i, s.name])),
            }}
          />
          <Field
            label="Старт"
            value={level}
            onChange={setLevel}
            options={{ "": "Все", ...group((r) => r.start) }}
          />
          <Field
            label="Поколение"
            value={gen}
            onChange={setGen}
            options={{ "": "Все", ...group((r) => r.generation) }}
          />
        </div>
        {!selected.length ? (
          <p>Нет забегов по этим условиям.</p>
        ) : (
          <>
            <Figures values={counts} />
            <h3>Частота нажатий, %</h3>
            <Figures
              values={Object.fromEntries(
                Object.entries(buttons).map(([k, l]) => [
                  l,
                  (100 * sum(selected, (r) => r.buttons[k] || 0)) / allFrames,
                ]),
              )}
            />
            <h3>Средние активации по слоям</h3>
            <Figures
              values={Object.fromEntries(
                Object.keys(selected[0].activation).map((k) => [
                  layerName(k),
                  sum(selected, (r) => (r.activation[k] || 0) * r.frames) /
                    allFrames,
                ]),
              )}
            />
          </>
        )}
      </section>
      <Trend rows={selected} open={open} />
      {selected.length > 0 && (
        <section>
          <h2>Распределение оценок</h2>
          <div className="hist">
            {bins.map((n, i) => (
              <div
                key={i}
                style={{ height: 5 + (90 * n) / Math.max(...bins) + "%" }}
                title={
                  fmt(lo + ((range - lo) * i) / 10) +
                  " … " +
                  fmt(lo + ((range - lo) * (i + 1)) / 10) +
                  " · " +
                  n
                }
              >
                {n}
              </div>
            ))}
          </div>
          <div className="between">
            <small>{fmt(lo)}</small>
            <small>{fmt(range)}</small>
          </div>
        </section>
      )}
      {!!validation.length && (
        <section>
          <h2>Проверка переобучения</h2>
          <p>
            Дистанция лидеров на тренировке и валидации. Различия в сложности
            уровней тоже влияют на результат.
          </p>
          <Chart
            unit="Проверка"
            lines={[
              [leaders, "Обучение"],
              [validation, "Валидация"],
            ].map(([rr, name]) => ({
              name,
              values: seriesByEpoch(rr),
            }))}
          />
          {tested.size > 1 &&
            mean(
              leaders.filter((r) => r.epoch === [...tested].at(-1)),
              distance,
            ) >
              mean(
                leaders.filter((r) => r.epoch === [...tested][0]),
                distance,
              ) &&
            mean(
              validation.filter((r) => r.epoch === [...tested].at(-1)),
              distance,
            ) <
              mean(
                validation.filter((r) => r.epoch === [...tested][0]),
                distance,
              ) && (
              <p className="accent">
                Возможное переобучение. Дистанция на обучении выросла, на
                проверке снизилась.
              </p>
            )}
        </section>
      )}
      {!!gens.length && (
        <section>
          <h2>Разнообразие популяции</h2>
          <p>
            Эпох без улучшения средней дистанции на выбранных этапах · {stale}
          </p>
          <Chart
            unit="Поколение"
            lines={[
              {
                name: "Среднее σ весов в выборке",
                values: gens.map((g) => g.diversity),
              },
            ]}
          />
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Поколение</th>
                  <th>Лидер</th>
                  <th>Успех, %</th>
                  <th>Оценка</th>
                  <th>Поколений застоя</th>
                </tr>
              </thead>
              <tbody>
                {gens
                  .slice(-100)
                  .reverse()
                  .map((g) => (
                    <tr
                      key={g.generation}
                      onClick={() =>
                        open(rows.find((r) => r.epoch === g.winner))
                      }
                    >
                      <td>{g.generation}</td>
                      <td>№ {g.winner}</td>
                      <td>{fmt(g.success)}</td>
                      <td>{fmt(g.score[1])}</td>
                      <td>{g.stale}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <Deaths rows={selected} open={open} />
    </div>
  );
}
export function WeightHistory({ exp, env }) {
  const cache = useRef({});
  const [shapes, set] = useState({}),
    [name, choose] = useState("buttons.weight"),
    [index, change] = useState(0),
    [values, show] = useState([]),
    [error, fail] = useState("");
  useEffect(() => {
    api("lab/plan", {}, env.models.find((m) => m.id === exp.models[0]).a)
      .then((d) => set(d.shapes))
      .catch((e) => fail(e.message));
  }, [exp.id]);
  useEffect(() => {
    if (exp.test) return;
    let valid = true;
    fail("");
    const key = JSON.stringify([exp.id, name, index]);
    if (key !== cache.current.key) {
      cache.current = { key, values: [] };
      show([]);
    }
    async function load() {
      let acc = cache.current.values;
      for (
        let start = acc.length + 1;
        valid && start <= exp.epochs;
        start += 100
      ) {
        let v = await api("lab/weight", { id: exp.id, index, name, start });
        if (!valid) return;
        acc.push(...v);
        if (valid) show([...acc]);
      }
    }
    load().catch((e) => valid && fail(e.message));
    return () => {
      valid = false;
    };
  }, [index, name, exp.id, exp.epochs]);
  if (exp.test)
    return <p>Выберите обучающий эксперимент для сравнения весов.</p>;
  return (
    <section>
      <h2>Значение параметра по эпохам</h2>
      <div className="formline">
        <Field
          label="Тензор"
          value={name}
          options={Object.fromEntries(
            Object.entries(shapes).map(([k, v]) => [
              k,
              layerName(k) + " · " + v.join(" × "),
            ]),
          )}
          onChange={(v) => {
            choose(v);
            change(0);
          }}
        />
        <Field
          label="Линейный индекс с нуля"
          value={index}
          onChange={change}
          max={shapes[name]?.reduce((a, b) => a * b, 1) - 1}
        />
      </div>
      {error && <p role="alert">{error}</p>}
      <Chart unit="Эпоха" lines={[{ name: "Значение", values }]} />
      <button
        onClick={() =>
          download(
            [["Эпоха", "Вес"], ...values.map((v, i) => [i + 1, v])],
            "веса",
          )
        }
      >
        CSV
      </button>
    </section>
  );
}
