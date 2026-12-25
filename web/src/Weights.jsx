import { useMemo, useState, useEffect, useRef } from "react";
import { Download, ChevronLeft, ChevronRight } from "lucide-react";
import { api, decode, offline, download, fmt, labels } from "./api";
import { Curve } from "./Stats";
const layers = {
  conv1: "Свёртка 1",
  conv2: "Свёртка 2",
  hidden: "Нейроны",
  buttons: "Кнопки",
};
function layerName(key) {
  const [layer, kind] = key.split(".");
  return layers[layer] + (kind === "bias" ? " · смещения" : " · веса");
}
function enumerate(shapes) {
  const list = [];
  for (const [key, shape] of Object.entries(shapes)) {
    const n = shape.reduce((a, b) => a * b);
    for (let j = 0; j < n; j++) {
      let k = j,
        coords = [];
      for (const d of shape.slice().reverse()) {
        coords.unshift(k % d);
        k = Math.floor(k / d);
      }
      list.push({
        key,
        coords,
        id: list.length,
        name: key + "[" + coords + "]",
      });
    }
  }
  return list;
}
export function Weights({ series, data, cat, epoch, choose }) {
  const row = data.rows[epoch - 1];
  const [base, setBase] = useState(row.parent_a || 1);
  const [layer, setLayer] = useState("buttons.weight");
  const [page, setPage] = useState(0),
    [sort, setSort] = useState("delta");
  const [pair, setPair] = useState(),
    [error, setError] = useState("");
  const [selected, setSelected] = useState();
  const [progress, setProgress] = useState(0);
  const cache = useRef(new Map()).current;
  const params = useMemo(() => enumerate(cat.shapes), [cat.shapes]);
  async function load(start, count = 1) {
    const items = offline
      ? offline.blocks
          .slice(start - 1, start - 1 + count)
          .map((s, i) => [s, offline.legacyEpochs.has(start + i)])
      : await api("weights", { series, epoch: start, count });
    items.forEach(([bytes, legacy], i) =>
      cache.set(start + i, {
        values: new Float32Array(decode(bytes).buffer),
        legacy,
      }),
    );
    return cache.get(start);
  }
  useEffect(() => {
    let alive = true;
    setError("");
    setPair(null);
    Promise.all([base, epoch].map((i) => cache.get(i) || load(i)))
      .then((value) => {
        if (alive) setPair(value);
      })
      .catch((e) => {
        if (alive) setError(e.message);
      });
    return () => {
      alive = false;
    };
  }, [base, epoch]);
  useEffect(() => {
    let alive = true;
    async function history() {
      for (let i = 1; i <= data.rows.length && alive;) {
        const take = Math.min(32, data.rows.length - i + 1);
        if (cache.has(i)) {
          i++;
          continue;
        }
        await load(i, take);
        i += take;
        if (alive) setProgress(i - 1);
      }
      if (alive) setProgress(data.rows.length);
    }
    history().catch((e) => {
      if (alive) setError(e.message);
    });
    return () => {
      alive = false;
    };
  }, [data.rows.length]);
  const entries = useMemo(
    () =>
      pair
        ? params.map((p) => ({
            ...p,
            a: pair[0].values[p.id],
            b: pair[1].values[p.id],
            delta: pair[1].values[p.id] - pair[0].values[p.id],
          }))
        : [],
    [pair, params],
  );
  const filtered = entries.filter((p) => !layer || p.key === layer);
  if (sort === "delta")
    filtered.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
  const slice = filtered.slice(10 * page, 10 * (page + 1));
  const chosen = slice.find((p) => p.id === selected) || slice[0];
  const options = data.rows.map((r) => (
    <option key={r.epoch} value={r.epoch}>
      Эпоха {r.epoch}
    </option>
  ));
  const exportCsv = () =>
    download(
      [
        ["Параметр", "Эпоха " + base, "Эпоха " + epoch, "Разница"],
        ...entries.map((p) => [p.name, p.a, p.b, p.delta]),
      ],
      "weights",
    );
  const version = pair?.some((a) => a.legacy);
  return (
    <div className="panel weights">
      <div className="between">
        <h2>Сравнение весов</h2>
        <button disabled={!pair} onClick={exportCsv}>
          <Download size={15} />
          Все веса в CSV
        </button>
      </div>
      <div className="tools filters">
        <select
          aria-label="До"
          value={base}
          onChange={(e) => setBase(+e.target.value)}
        >
          {options}
        </select>
        →
        <select
          aria-label="После"
          value={epoch}
          onChange={(e) => choose(+e.target.value)}
        >
          {options}
        </select>
        {row.parent_a && (
          <button onClick={() => setBase(row.parent_a)}>
            С родителем №{row.parent_a}
          </button>
        )}
        <select
          aria-label="Слой"
          value={layer}
          onChange={(e) => {
            setLayer(e.target.value);
            setPage(0);
          }}
        >
          <option value="">Все слои</option>
          {Object.keys(cat.shapes).map((k) => (
            <option value={k} key={k}>
              {layerName(k)}
            </option>
          ))}
        </select>
        <select
          aria-label="Порядок"
          value={sort}
          onChange={(e) => {
            setSort(e.target.value);
            setPage(0);
          }}
        >
          <option value="delta">По изменению</option>
          <option value="index">По индексу</option>
        </select>
      </div>
      <p>
        {row.parent_a
          ? `Родители №${row.parent_a} и №${row.parent_b} · масштаб мутации ${fmt(row.sigma, 3)}`
          : epoch === 1 && data.config.init_sha256
            ? "Перенесённые веса лидера"
            : "Начальная сеть"}{" "}
        · Изменено {fmt(filtered.filter((p) => p.delta !== 0).length)} из{" "}
        {fmt(filtered.length)} параметров
      </p>
      {version && (
        <p>
          Для старых сетей показаны стартовые параметры «Влево» при переносе. В
          этих забегах было три кнопки.
        </p>
      )}
      {error && <p role="alert">{error}</p>}
      {chosen && (
        <div className="comparison">
          <div>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Параметр</th>
                    <th>№{base}</th>
                    <th>№{epoch}</th>
                    <th>Разница</th>
                  </tr>
                </thead>
                <tbody>
                  {slice.map((p) => (
                    <tr
                      className={p === chosen ? "selected" : ""}
                      key={p.name}
                      onClick={() => setSelected(p.id)}
                    >
                      <td>
                        <button className="bare">{p.name}</button>
                      </td>
                      <td>{fmt(p.a, 6)}</td>
                      <td>{fmt(p.b, 6)}</td>
                      <td
                        className={
                          p.delta > 0 ? "green" : p.delta ? "accent" : ""
                        }
                      >
                        {fmt(p.delta, 6)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <small>
                {page + 1} / {Math.ceil(filtered.length / 10)}
              </small>
              <button
                disabled={!page}
                onClick={() => setPage(page - 1)}
                aria-label="Назад"
              >
                <ChevronLeft size={16} />
              </button>
              <button
                aria-label="Далее"
                disabled={(page + 1) * 10 >= filtered.length}
                onClick={() => setPage(page + 1)}
              >
                <ChevronRight size={16} />
              </button>
            </div>
          </div>
          <aside>
            <h3>{chosen.name}</h3>
            <p>
              {layerName(chosen.key)}{" "}
              {chosen.key.startsWith("buttons") &&
                " · " + labels[["right", "y", "b", "left"][chosen.coords[0]]]}
              {chosen.key === "buttons.weight" &&
                " · N" + String(chosen.coords[1] + 1).padStart(2, "0")}
            </p>
            {progress >= data.rows.length ? (
              <Curve
                compare={false}
                epochs={data.rows.map((r) => r.epoch)}
                points={data.rows.map(
                  (r) => cache.get(r.epoch).values[chosen.id],
                )}
                open={choose}
              />
            ) : (
              <p>
                Читаем веса… {progress} / {data.rows.length}
              </p>
            )}
            <p>
              Значение по эпохам. Выберите параметр в таблице, чтобы проследить
              его историю.
            </p>
          </aside>
        </div>
      )}
    </div>
  );
}
