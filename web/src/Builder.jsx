import { useState, useEffect } from "react";
import { api, fmt } from "./api";
export const buttons = {
  left: "Влево",
  right: "Вправо",
  up: "Вверх",
  down: "Вниз",
  b: "B · Прыжок",
  a: "A · Вращение",
  y: "Y · Бег и язык",
  x: "X · Действие",
  l: "L",
  r: "R",
};
export const layerName = (k) =>
  k
    .replace("input", "Вход")
    .replace("conv", "Свёртка ")
    .replace("hidden", "Скрытый ")
    .replace("gru", "Память GRU")
    .replace("buttons", "Выход")
    .replace(".bias", " · смещения")
    .replace(".weight", " · веса");
export function Field({
  label,
  value,
  onChange,
  options,
  min = 0,
  max,
  step = "any",
  type = "number",
  ...rest
}) {
  const props = {
    "aria-label": label,
    value: value ?? "",
    onChange: (e) => onChange(e.target.value),
    ...rest,
  };
  return (
    <label>
      {label}
      {options ? (
        <select {...props}>
          {Object.entries(options).map(([id, s]) => (
            <option key={id} value={id}>
              {s}
            </option>
          ))}
        </select>
      ) : type === "checkbox" ? (
        <input
          type="checkbox"
          checked={value}
          onChange={(e) => onChange(e.target.checked)}
        />
      ) : (
        <input
          {...props}
          type={type}
          min={min}
          max={max}
          step={step}
          onChange={(e) =>
            onChange(
              type === "number" && e.target.value !== ""
                ? Number(e.target.value)
                : e.target.value,
            )
          }
        />
      )}
    </label>
  );
}
export const fields =
  (a, set) =>
  (k, label, options, extra = {}) => (
    <Field
      key={k}
      label={label}
      value={a[k]}
      onChange={(v) => set({ ...a, [k]: v })}
      options={options}
      {...extra}
    />
  );
const activations = {
  relu: "ReLU",
  tanh: "Гиперболический тангенс",
  sigmoid: "Сигмоида",
  linear: "Линейная",
};
export function Diagram({ info }) {
  return (
    <>
      <div className="pipeline">
        {info.layers.map((l) => (
          <div key={l.name}>
            <b>{layerName(l.name)}</b>
            <small>{l.shape.join(" × ")}</small>
          </div>
        ))}
      </div>
      <div className="tools">
        {[
          ["Параметров", info.parameters],
          ["Весов без смещений", info.weights],
          ["Память ≈ МБ", info.bytes / 1e6],
          ["Умножений со сложением", info.macs],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <h3>{fmt(v, 2)}</h3>
          </div>
        ))}
      </div>
    </>
  );
}
export function Builder({ env, a, setA, act, go }) {
  const [name, setName] = useState("Моя сеть"),
    [info, show] = useState(),
    [id, setId] = useState(
      () =>
        env.architectures.find((i) => JSON.stringify(i.a) === JSON.stringify(a))
          ?.id ||
        Object.keys(env.presets).find(
          (k) => JSON.stringify(env.presets[k]) === JSON.stringify(a),
        ) ||
        "Custom",
    );
  const choices = {
    ...env.presets,
    ...Object.fromEntries(env.architectures.map((x) => [x.id, x.a])),
  };
  const f = fields(a, setA);
  useEffect(() => {
    let valid = true;
    show(null);
    const t = setTimeout(
      () =>
        api("lab/plan", {}, a)
          .then((v) => valid && show(v))
          .catch((e) => valid && show({ error: e.message })),
      100,
    );
    return () => {
      valid = false;
      clearTimeout(t);
    };
  }, [a]);
  function group(k, title) {
    const conv = k === "conv",
      rows = a[k];
    const change = (next) => setA({ ...a, [k]: next });
    return (
      <section>
        <div className="between">
          <h3>{title}</h3>
          <button
            disabled={rows.length >= 8}
            onClick={() => change([...rows, env.presets.Small[k][0]])}
          >
            ＋ Слой
          </button>
        </div>
        {rows.map((l, i) => {
          let g = fields(l, (v) =>
            change(rows.map((x, j) => (j === i ? v : x))),
          );
          return (
            <div className="formline" key={i}>
              <b>{i + 1}</b>
              {conv ? (
                <>
                  {g("filters", "Фильтры")}
                  {g("kernel", "Ядро")}
                  {g("stride", "Шаг")}
                  {g("padding", "Поля")}
                  {g("pool", "Объединение", {
                    none: "Нет",
                    max: "Максимум 2×2",
                    avg: "Среднее 2×2",
                  })}
                </>
              ) : (
                <>
                  {g("units", "Нейроны")}
                  {g("init", "Инициализация", {
                    he: "Хе",
                    xavier: "Ксавье",
                    uniform: "Равномерная",
                  })}
                </>
              )}
              {g("activation", "Активация", activations)}
              <button
                aria-label="Убрать слой"
                onClick={() => change(rows.filter((_, j) => i !== j))}
              >
                ×
              </button>
            </div>
          );
        })}
      </section>
    );
  }
  const saved = env.architectures.find((x) => x.id === id);
  function save(edit) {
    act("architecture", { name, a, id: edit ? id : null }, (r) => setId(r.id));
  }
  return (
    <div className="builder">
      <div className="stack">
        <section>
          <div className="formline">
            <Field
              label="Шаблон или сохранённая сеть"
              value={id}
              options={{
                ...Object.fromEntries(
                  Object.keys(env.presets).map((k) => [
                    k,
                    k === "Custom" ? "Своя сеть" : k,
                  ]),
                ),
                ...Object.fromEntries(
                  env.architectures.map((x) => [x.id, x.name]),
                ),
              }}
              onChange={(v) => {
                setId(v);
                setName(
                  env.architectures.find((x) => x.id === v)?.name || "Моя сеть",
                );
                setA(choices[v]);
              }}
            />
            <Field
              label="Название схемы"
              value={name}
              type="text"
              onChange={setName}
            />
          </div>
          <h3>Входные кадры</h3>
          <div className="formline">
            {f("frames", "Кадры")}
            {f("width", "Ширина")}
            {f("height", "Высота")}
            {f("color", "Цвет RGB", null, { type: "checkbox" })}
            {f("norm", "Нормализация", {
              unit: "От 0 до 1",
              center: "От −1 до 1",
              raw: "Без изменений",
            })}
          </div>
        </section>
        {group("conv", "Свёрточные слои")}
        {group("dense", "Полносвязные слои")}
        <section>
          <h3>Рекуррентная память</h3>
          <div className="formline">
            <Field
              type="checkbox"
              label="GRU"
              value={!!a.memory}
              onChange={(v) => setA({ ...a, memory: v ? 16 : 0 })}
            />
            {!!a.memory && (
              <>
                {f("memory", "Размер")}
                {f("position", "Положение", {
                  before: "Перед скрытыми слоями",
                  after: "Перед выходом",
                })}
              </>
            )}
          </div>
        </section>
        <section>
          <h3>Выходы · {a.outputs.length}</h3>
          <p>Порядок строк задаёт порядок нейронов. Порог от 0 до 1.</p>
          {a.outputs.map((o, i) => {
            const g = fields(o, (v) =>
              setA({
                ...a,
                outputs: a.outputs.map((x, j) => (i === j ? v : x)),
              }),
            );
            return (
              <div key={i} className="formline">
                <b>{i + 1}</b>
                {g("key", "Кнопка", buttons)}
                {g("threshold", "Порог", null, { max: 1, step: 0.05 })}
                <button
                  onClick={() =>
                    setA({ ...a, outputs: a.outputs.filter((_, j) => j !== i) })
                  }
                >
                  Убрать
                </button>
              </div>
            );
          })}
          <button
            disabled={a.outputs.length >= 10}
            onClick={() =>
              setA({
                ...a,
                outputs: [
                  ...a.outputs,
                  {
                    key: Object.keys(buttons).find(
                      (k) => !a.outputs.some((o) => o.key === k),
                    ),
                    threshold: 0.5,
                  },
                ],
              })
            }
          >
            ＋ Выход
          </button>
          <div className="formline">
            {f("combine", "Комбинации", null, { type: "checkbox" })}
            {f("pulse", "Пропуск Y после N тактов управления (0 — выкл.)")}
          </div>
        </section>
      </div>
      <aside>
        <section>
          <h3>Схема сети</h3>
          {info?.error ? (
            <p role="alert">{info.error}</p>
          ) : info ? (
            <Diagram info={info} />
          ) : (
            <p>Расчёт…</p>
          )}
          <div className="tools">
            <button disabled={!info?.layers} onClick={() => save(false)}>
              {saved ? "Дублировать" : "Сохранить"}
            </button>
            {saved && (
              <button disabled={!info?.layers} onClick={() => save(true)}>
                Обновить
              </button>
            )}
            <button
              disabled={!info?.layers}
              className="primary"
              onClick={() => go("Новая модель")}
            >
              Создать модель
            </button>
          </div>
        </section>
      </aside>
    </div>
  );
}
