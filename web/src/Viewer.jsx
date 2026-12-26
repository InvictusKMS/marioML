import { useState, useEffect } from "react";
import { api, fmt, outcomes, url } from "./api";
import { Field, buttons, layerName } from "./Builder";
import { options, rewards } from "./Training";
import { Figures, splits, Exports } from "./Analytics";
export function Cells({ data }) {
  return (
    <div className="neurons">
      {data.map((v, i) => (
        <span
          key={i}
          title={i + 1 + " · " + fmt(v, 6)}
          style={{
            background: v >= 0 ? "#137666" : "#d65b34",
            opacity: Math.min(1, 0.12 + Math.abs(v)),
          }}
        />
      ))}
    </div>
  );
}
const img = (s) => "data:image/png;base64," + s;
function Player({ row, busy, act, env }) {
  const [pos, seek] = useState(0),
    [chunk, show] = useState(),
    [speed, rate] = useState(1),
    [playing, play] = useState(false),
    [gray, toggle] = useState(true),
    [err, fail] = useState(""),
    [index, pick] = useState(0),
    [limit, filter] = useState(8),
    [zoom, scale] = useState(1),
    [movie, ready] = useState(false);
  const start = Math.floor(pos / 12) * 12,
    step = chunk?.start === start ? chunk.steps[pos - start] : null;
  const mp4 = url("lab/movie", { id: row.id });
  useEffect(() => {
    if (!busy)
      api("lab/media", { id: row.id })
        .then((d) => ready(d.ready))
        .catch((e) => fail(e.message));
  }, [row.id, busy]);
  useEffect(() => {
    let active = true;
    fail("");
    api("lab/frames", { id: row.id, start, count: 12 })
      .then((v) => active && show({ ...v, start }))
      .catch((e) => {
        if (active) {
          fail(e.message);
          play(false);
        }
      });
    return () => {
      active = false;
    };
  }, [row.id, start]);
  useEffect(() => {
    if (playing && step) {
      if (pos + 1 >= row.frames) {
        play(false);
        return;
      }
      let t = setTimeout(() => seek(pos + 1), 1000 / (30 * speed));
      return () => clearTimeout(t);
    }
  }, [pos, playing, speed, step]);
  const move = (v) => {
    play(false);
    seek(Math.max(0, Math.min(row.frames - 1, v)));
  };
  const edges = step?.edges[index].slice(0, limit);
  return (
    <section>
      <div className="between">
        <h2>
          Кадр {pos + 1} / {row.frames} · {fmt(pos / 30, 2)} с
        </h2>
        <div className="tools">
          <button onClick={() => toggle(!gray)}>
            {gray ? "Показать цвет" : "Чёрно-белый режим"}
          </button>
          <a href={url("lab/recording", { id: row.id })}>Запись MKV</a>
          {movie ? (
            <a download href={mp4}>
              Скачать MP4
            </a>
          ) : (
            <button
              disabled={busy}
              onClick={() => act("render", { id: row.id })}
            >
              Создать MP4 со схемой
            </button>
          )}
        </div>
      </div>
      {err && <p role="alert">{err}</p>}
      <div className="watch">
        <div>
          <div className="screen">
            {step ? (
              <img
                alt="Запись игры"
                style={{ filter: gray ? "grayscale(1)" : "none" }}
                src={img(step.image)}
              />
            ) : (
              <small>Чтение кадров…</small>
            )}
          </div>
          <input
            aria-label="Кадр записи"
            type="range"
            min="0"
            max={row.frames - 1}
            value={pos}
            onChange={(e) => move(+e.target.value)}
          />
          <div className="tools">
            <button onClick={() => move(pos - 1)}>−1</button>
            <button
              className="primary"
              onClick={() => {
                if (pos === row.frames - 1) seek(0);
                play(!playing);
              }}
            >
              {playing ? "Пауза" : "Смотреть"}
            </button>
            <button onClick={() => move(pos + 1)}>+1</button>
            <select
              aria-label="Скорость"
              value={speed}
              onChange={(e) => rate(+e.target.value)}
            >
              {[0.25, 0.5, 1, 1.5, 2].map((k) => (
                <option key={k} value={k}>
                  {k}×
                </option>
              ))}
            </select>
            <small>{fmt(step?.distance)} пкс</small>
          </div>
          {step && (
            <>
              <h3>Вход сети</h3>
              <div className="inputs">
                {step.inputs.map((v, i) => (
                  <img key={i} alt={"Вход " + (i + 1)} src={img(v)} />
                ))}
              </div>
              <div className="formline">
                <Field
                  label="Масштаб карт"
                  value={zoom}
                  onChange={(v) => scale(+v)}
                  options={{ 1: "100 %", 2: "200 %", 3: "300 %" }}
                />
              </div>
              {Object.entries(step.maps).map(([k, m]) => (
                <div key={k} className="scroll">
                  <small>
                    {layerName(k)} · {m.count} карт · {fmt(m.low, 3)} …{" "}
                    {fmt(m.high, 3)}
                  </small>
                  <img
                    style={{ width: zoom * 100 + "%" }}
                    src={img(m.image)}
                    alt={layerName(k)}
                  />
                </div>
              ))}
            </>
          )}
        </div>
        <div>
          {step && (
            <>
              <h3>Действия · нажаты тёмные кнопки</h3>
              <div className="tools">
                {chunk.buttons.map((key, j) => (
                  <button
                    key={key}
                    className={
                      (step.pressed.includes(key) ? "down " : "") +
                      (j === index ? "activeKey" : "")
                    }
                    onClick={() => pick(j)}
                  >
                    {buttons[key]} · {fmt(step.scores[j] * 100)}%
                  </button>
                ))}
              </div>
              {Object.entries(step.hidden).map(([k, data]) => (
                <div key={k}>
                  <h3>
                    {layerName(k)} · {data.length}
                  </h3>
                  <Cells data={data} />
                </div>
              ))}
              <div className="between">
                <h3>Вклад в решение · {buttons[chunk.buttons[index]]}</h3>
                <Field
                  label="Сильнейшие связи"
                  options={{ 4: 4, 8: 8, 16: 16, 32: 32, 64: 64 }}
                  value={limit}
                  onChange={(v) => filter(+v)}
                />
              </div>
              <svg viewBox="0 0 400 140" className="edges">
                {edges.map(([id, v, w, c], j) => {
                  let x = 12 + (376 * (j + 0.5)) / edges.length;
                  return (
                    <g key={id}>
                      <title>
                        № {id + 1} · {fmt(c, 6)}
                      </title>
                      <line
                        x1={x}
                        x2={200}
                        y1={24}
                        y2={112}
                        stroke={c > 0 ? "#10856c" : "#d65b34"}
                        strokeWidth={
                          0.5 + (3 * Math.abs(c)) / (Math.abs(edges[0][3]) || 1)
                        }
                      />
                      <circle
                        cx={x}
                        cy={24}
                        r={Math.min(6, 140 / edges.length)}
                        fill="#3c485a"
                      />
                    </g>
                  );
                })}
                <circle cx={200} cy={112} r={9} fill="#202b37" />
              </svg>
              <p>
                Смещение {fmt(chunk.bias[index], 5)}. Вклад равен активации,
                умноженной на вес до сигмоиды.
              </p>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Элемент</th>
                      <th>Активация</th>
                      <th>Вес</th>
                      <th>Вклад</th>
                    </tr>
                  </thead>
                  <tbody>
                    {edges.map(([id, ...values]) => (
                      <tr key={id}>
                        <td>{id + 1}</td>
                        {values.map((v, j) => (
                          <td key={j}>{fmt(v, 5)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
      {movie && (
        <details>
          <summary>Цветной повтор Full HD</summary>
          <video controls preload="none" src={mp4} />
        </details>
      )}
    </section>
  );
}
const kinds = {
  source: "Исходная",
  elite: "Элита",
  random: "Случайная",
  light: "Слабая мутация",
  strong: "Сильная мутация",
  neuron: "По нейронам",
  weight: "По весам",
  frozen: "Замороженная",
};
function Tree({ rows, row, open }) {
  const map = new Map(
    rows.filter((r) => r.split === "train").map((r) => [r.epoch, r]),
  );
  const node = (n, depth = 0) => {
    const r = map.get(n);
    if (!r) return null;
    return (
      <div key={n} className="branch">
        <button onClick={() => open(r)}>
          № {n} · {kinds[r.kind]}
        </button>
        {depth < 4 && r.parents.map((k) => node(k, depth + 1))}
      </div>
    );
  };
  const children = [...map.values()].filter((r) =>
    r.parents.includes(row.epoch),
  );
  return (
    <details>
      <summary>Родословная · родители и потомки</summary>
      <div className="scroll">{node(row.epoch)}</div>
      <div className="tools">
        <b>Потомки</b>
        {children.length
          ? children.map((r) => (
              <button key={r.epoch} onClick={() => open(r)}>
                № {r.epoch}
              </button>
            ))
          : "—"}
      </div>
    </details>
  );
}
export function Runs(props) {
  const { rows, run, open, act, exp, env } = props;
  const [filter, set] = useState({ epoch: "", start: "", split: "", slot: "" }),
    [page, to] = useState(0);
  const selected = rows
    .filter((r) =>
      Object.entries(filter).every(
        ([k, v]) => !v || String(r[k]) === String(v),
      ),
    )
    .reverse();
  const row = selected.find((x) => x.id === run) || selected[0];
  const pick = (k, label, opts) => (
    <Field
      label={label}
      options={opts && { "": "Все", ...opts }}
      value={filter[k]}
      onChange={(v) => {
        set({ ...filter, [k]: v });
        to(0);
      }}
    />
  );
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>Журнал · {selected.length}</h2>
          <Exports rows={selected} />
        </div>
        <div className="formline">
          {pick("epoch", "Эпоха")}
          {pick("slot", "№ модели")}
          {pick(
            "start",
            "Старт",
            options([...new Set(rows.map((r) => r.start))]),
          )}
          {pick("split", "Выборка", splits)}
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Эпоха",
                  "Поколение",
                  "Модель",
                  "Старт",
                  "Выборка",
                  "Итог",
                  "Путь",
                  "Оценка",
                ].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {selected.slice(page * 10, page * 10 + 10).map((r) => (
                <tr
                  key={r.id}
                  className={r === row ? "highlight" : ""}
                  onClick={() => open(r)}
                >
                  <td>{r.epoch}</td>
                  <td>{exp.test ? "—" : r.generation}</td>
                  <td>
                    {exp.test
                      ? env.models.find((x) => x.id === r.model)?.name
                      : r.slot}
                  </td>
                  <td>{r.start}</td>
                  <td>{splits[r.split]}</td>
                  <td>{outcomes[r.reason]}</td>
                  <td>{r.counts.pixel}</td>
                  <td>{fmt(r.fitness)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="tools">
          <button disabled={!page} onClick={() => to(page - 1)}>
            Назад
          </button>
          {page + 1}
          <button
            disabled={(page + 1) * 10 >= selected.length}
            onClick={() => to(page + 1)}
          >
            Далее
          </button>
        </div>
      </section>
      {row && (
        <>
          <section>
            <div className="between">
              <h2>
                Эпоха {row.epoch} · {row.start} · оценка {fmt(row.fitness, 3)}
              </h2>
              {row.split === "train" && (
                <button
                  onClick={() =>
                    act("model", {
                      name: exp.name.slice(0, 70) + " · эпоха " + row.epoch,
                      run: row.id,
                    })
                  }
                >
                  Сохранить в «Мои модели»
                </button>
              )}
            </div>
            <Figures
              values={Object.fromEntries(
                Object.entries(row.rewards).map(([k, v]) => [
                  rewards[k] + " × " + fmt(row.counts[k], 2),
                  v,
                ]),
              )}
            />
            {!exp.test && <Tree row={row} rows={rows} open={open} />}
          </section>
          {row.recorded ? (
            <Player key={row.id} row={row} {...props} />
          ) : (
            <p>Эта попытка проходила без записи.</p>
          )}
        </>
      )}
    </div>
  );
}
