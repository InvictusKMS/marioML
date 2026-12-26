import { useState, useEffect } from "react";
import { fmt, api, url } from "./api";
import { Field, Diagram } from "./Builder";
import { options, Checks } from "./Training";
import { Chart, Figures, splits } from "./Analytics";
function description(a) {
  return (
    a.frames +
    " × " +
    a.width +
    " × " +
    a.height +
    (a.color ? " RGB" : " Ч/Б") +
    " → " +
    [
      ...a.conv.map((l) => l.filters + " св."),
      ...(a.memory && a.position === "before" ? ["GRU " + a.memory] : []),
      ...a.dense.map((l) => l.units),
      ...(a.memory && a.position === "after" ? ["GRU " + a.memory] : []),
      a.outputs.length,
    ].join(" → ")
  );
}
export function Library({
  page,
  draft,
  setDraft,
  env,
  act,
  a,
  setA,
  model,
  setModel,
  go,
  select,
  setChosen,
}) {
  const [name, title] = useState(draft.name ?? "Моя модель"),
    [desc, describe] = useState(draft.desc ?? ""),
    [seed, change] = useState(draft.seed ?? 42),
    [legacy, pick] = useState(""),
    [archive, toggle] = useState(false);
  const [source, choose] = useState(
      () =>
        Object.keys(env.presets).find(
          (k) => JSON.stringify(env.presets[k]) === JSON.stringify(a),
        ) ||
        env.architectures.find((x) => JSON.stringify(x.a) === JSON.stringify(a))
          ?.id ||
        "",
    ),
    [info, show] = useState();
  const presets = {
    ...env.presets,
    ...Object.fromEntries(env.architectures.map((i) => [i.id, i.a])),
  };
  const active =
    env.models.find((m) => m.id === model && m.archived === archive) ??
    env.models.find((m) => m.archived === archive);
  const creating = page === "Новая модель" || !env.models.length;
  useEffect(() => {
    if (!creating) return;
    let valid = true;
    show(null);
    api("lab/plan", {}, a)
      .then((v) => valid && show(v))
      .catch(() => valid && show(null));
    return () => {
      valid = false;
    };
  }, [a, creating]);
  function create(obj) {
    act("model", { name, description: desc, ...obj }, (r) => {
      setModel(r.id);
      toggle(false);
      setDraft({});
      go("Модели");
    });
  }
  function upload(f) {
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => create({ file: reader.result.split(",")[1] });
    reader.readAsDataURL(f);
  }
  const list = env.models.filter((x) => x.archived === archive);
  return (
    <div className="stack">
      {creating ? (
        <section>
          <div className="between">
            <h2>Создание модели</h2>
            <button
              onClick={() => {
                setDraft({ name, desc, seed });
                go("Конструктор");
              }}
            >
              Настроить слои
            </button>
          </div>
          <div className="formline">
            <Field label="Название" type="text" value={name} onChange={title} />
            <Field
              label="Описание"
              type="text"
              value={desc}
              onChange={describe}
            />
            <Field label="Начальное число" value={seed} onChange={change} />
          </div>
          <div className="formline">
            <Field
              label="Архитектура"
              options={{
                "": "Из конструктора",
                ...options(Object.keys(env.presets)),
                ...options(env.architectures),
              }}
              value={source}
              onChange={(k) => {
                choose(k);
                if (k) setA(presets[k]);
              }}
            />
            <button
              disabled={!info}
              className="primary"
              onClick={() => create({ a, seed })}
            >
              Создать модель
            </button>
          </div>
          {info && <Diagram info={info} />}
          <details>
            <summary>Импорт весов и старых сетей</summary>
            <div className="formline">
              <label>
                Файл NPZ
                <input
                  type="file"
                  accept=".npz"
                  onChange={(e) => upload(e.target.files[0])}
                />
              </label>
              {env.legacy.length > 0 && (
                <>
                  <Field
                    label="Серия Legacy Evolution"
                    options={{ "": "Выберите серию", ...options(env.legacy) }}
                    value={legacy}
                    onChange={pick}
                  />
                  <button disabled={!legacy} onClick={() => create({ legacy })}>
                    Перенести лидера
                  </button>
                </>
              )}
            </div>
          </details>
        </section>
      ) : (
        <section>
          <div className="between">
            <h2>
              {archive ? "Архив" : "Библиотека"} · {list.length}
            </h2>
            <button
              onClick={() => {
                toggle(!archive);
                setModel(
                  env.models.find((m) => m.archived !== archive)?.id || "",
                );
              }}
            >
              {archive ? "Вернуться" : "Архив"}
            </button>
          </div>
          {list.length ? (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Название</th>
                    <th>Архитектура</th>
                    <th>Параметры</th>
                    <th>Создана</th>
                  </tr>
                </thead>
                <tbody>
                  {list.map((m) => (
                    <tr
                      key={m.id}
                      onClick={() => setModel(m.id)}
                      className={active === m ? "highlight" : ""}
                    >
                      <td>{m.name}</td>
                      <td>{description(m.a)}</td>
                      <td>{fmt(m.parameters)}</td>
                      <td>{new Date(m.created).toLocaleDateString("ru")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p>В этом разделе пока нет моделей.</p>
          )}
          {active && active.archived === archive && (
            <Model
              key={active.id}
              m={active}
              {...{ env, act, setModel, setChosen, go, select, setA }}
            />
          )}
        </section>
      )}
    </div>
  );
}
function Model({ m, env, act, setModel, setChosen, go, select, setA }) {
  const [expanded, expand] = useState(false);
  const [name, title] = useState(m.name),
    [description, describe] = useState(m.description);
  const edit = (archived) =>
    act("edit", { name, description, archived, id: m.id }, () => {
      if (archived !== m.archived)
        setModel(
          env.models.find((x) => x.id !== m.id && x.archived === m.archived)
            ?.id || "",
        );
    });
  const [card, setCard] = useState(),
    [imported, setImported] = useState(),
    [error, fail] = useState("");
  const revision = env.experiments.reduce((s, e) => s + e.runs, 0);
  useEffect(() => {
    if (!expanded) return;
    let valid = true;
    api("lab/card", { id: m.id })
      .then((v) => valid && setCard(v))
      .catch((e) => fail(e.message));
    if (m.imported)
      api("lab/provenance", { id: m.id })
        .then((v) => valid && setImported(v))
        .catch((e) => fail(e.message));
    return () => {
      valid = false;
    };
  }, [m.id, revision, expanded]);
  const history = env.experiments.filter(
    (e) => e.models.includes(m.id) || e.id === m.origin?.exp,
  );
  return (
    <>
      <div className="between">
        <h2>{m.name}</h2>
        <div className="tools">
          {!m.archived && (
            <>
              <button
                className="primary"
                onClick={() => {
                  setModel(m.id);
                  go("Новый эксперимент");
                }}
              >
                Обучить
              </button>
              <button
                onClick={() => {
                  setChosen([m.id]);
                  go("Тестирование");
                }}
              >
                Проверить
              </button>
            </>
          )}

          {history.length > 0 && (
            <button onClick={() => select(history[0].id, "Результаты")}>
              Результаты и видео
            </button>
          )}
          <a href={url("lab/download", { id: m.id })}>Экспорт NPZ</a>
          {m.archived && (
            <button onClick={() => edit(false)}>Восстановить</button>
          )}
        </div>
      </div>
      {m.description && <p>{m.description}</p>}
      <details onToggle={(e) => expand(e.currentTarget.open)}>
        <summary>Свойства, история и управление моделью</summary>
        <small>Идентификатор · {m.id}</small>
        <div className="formline">
          <Field label="Имя модели" type="text" value={name} onChange={title} />
          <Field
            label="Описание модели"
            type="text"
            value={description}
            onChange={describe}
          />
          <button onClick={() => edit(m.archived)}>Сохранить</button>
        </div>
        <div className="tools">
          <button
            onClick={() => {
              setA(m.a);
              go("Конструктор");
            }}
          >
            Открыть схему
          </button>
          <button
            onClick={() =>
              act(
                "model",
                {
                  name: name.slice(0, 85) + " · копия",
                  description,
                  copy: m.id,
                },
                (x) => setModel(x.id),
              )
            }
          >
            Дублировать
          </button>
          {!m.archived && (
            <button onClick={() => edit(true)}>Архивировать</button>
          )}
        </div>
        {error && <p role="alert">{error}</p>}
        {card && (
          <>
            <h3>Результаты этих весов</h3>
            {Object.entries(card.results).map(([k, r]) =>
              r.n ? (
                <div key={k}>
                  <h3>{splits[k]}</h3>
                  <Figures
                    values={{
                      Забеги: r.n,
                      "Средняя дистанция": r.mean,
                      "Лучшая дистанция": r.best,
                      "Финиши, %": r.goal,
                      "Решение, мс": r.ms,
                    }}
                  />
                </div>
              ) : null,
            )}
            {!card.history.length && <p>Для замеров запустите тест.</p>}
            {card.videos.length > 0 && (
              <details>
                <summary>Записи · {card.videos.length}</summary>
                <div className="scroll">
                  {card.videos
                    .slice(-100)
                    .reverse()
                    .map((v) => (
                      <button
                        key={v.id}
                        className="link"
                        onClick={() => select(v.exp, "Забеги", v.id)}
                      >
                        {splits[v.split]} · № {v.epoch} · {v.level}
                      </button>
                    ))}
                </div>
              </details>
            )}
          </>
        )}
        {imported && (
          <p>
            Импорт из файла · {String(imported.name)} · исходный идентификатор{" "}
            {String(imported.id)}. Импортированная история не участвует в
            локальных измерениях.
          </p>
        )}
        <h3>Обучение и проверки</h3>
        {history.length ? (
          history.map((e) => (
            <div className="between" key={e.id}>
              <span>
                {e.name} · {e.runs} забегов{" "}
                {e.best && " · лучшая оценка этапа " + fmt(e.best.score[1])}
              </span>
              <div className="tools">
                <button onClick={() => select(e.id, "Обучение")}>
                  {e.state.done ? "Настройки" : "Продолжить"}
                </button>
                <button
                  onClick={() =>
                    select(
                      e.id,
                      "Забеги",
                      m.origin?.exp === e.id ? m.origin.epoch : null,
                    )
                  }
                >
                  Результаты и видео
                </button>
              </div>
            </div>
          ))
        ) : (
          <p>Запусков пока нет.</p>
        )}
      </details>
    </>
  );
}
export function Compare({ env, chosen, setChosen, go, exp, select }) {
  const [test, pick] = useState(
      exp?.test &&
        exp.state.done &&
        chosen.every((id) => exp.models.includes(id))
        ? exp.id
        : "",
    ),
    [results, show] = useState([]),
    [error, fail] = useState("");
  const common = env.experiments.filter(
    (e) =>
      e.test && e.state.done && chosen.every((id) => e.models.includes(id)),
  );
  useEffect(() => {
    let valid = true;
    show([]);
    fail("");
    if (chosen.length)
      api("lab/compare", {}, { ids: chosen, test })
        .then((r) => valid && show(r))
        .catch((e) => valid && fail(e.message));
    return () => {
      valid = false;
    };
  }, [test, chosen, env.experiments.length]);
  const name = (id) => env.models.find((m) => m.id === id);
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>Сети для сравнения</h2>
          <button
            className="primary"
            disabled={!chosen.length}
            onClick={() => go("Тестирование")}
          >
            Общий тест
          </button>
        </div>
        <Checks
          items={env.models.filter((m) => !m.archived)}
          values={chosen}
          change={(v) => {
            setChosen(v);
            pick("");
          }}
          empty="Добавьте модели в библиотеку."
        />
        <div className="formline">
          {test && (
            <button onClick={() => select(test, "Результаты")}>
              Смотреть вместе
            </button>
          )}
          <Field
            label="Условия измерений"
            value={test}
            options={{
              "": "Обучение · только объективные метрики",
              ...options(common),
            }}
            onChange={pick}
          />
        </div>
        <p>
          Оценки сопоставляются только в рамках одного общего теста. Без него
          показаны результаты точных весов в исходном эксперименте. Время и
          число тренировочных забегов приведены до эпохи снимка.
        </p>
        {error && <p role="alert">{error}</p>}
      </section>
      {results.length > 0 && (
        <section>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Показатель</th>
                  {results.map((r) => (
                    <th key={r.id}>{name(r.id).name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries({
                  Архитектура: (r) => description(name(r.id).a),
                  Параметры: (r) => name(r.id).parameters,
                  "Решение, мс": (r) => r.stats.ms,
                  "Обучение, с": (r) => r.seconds,
                  "Забегов обучения": (r) => r.runs,
                  "Прирост пкс / забег": (r) => r.efficiency,
                  "Забеги снимка": (r) => r.stats.n,
                  "Дистанция, пкс": (r) => r.stats.mean,
                  "Лучшая, пкс": (r) => r.stats.best,
                  "Отклонение, пкс": (r) => r.stats.std,
                  "Финиши, %": (r) => r.stats.goal,
                  "Монет за забег": (r) => r.stats.coins,
                  "Ягод за забег": (r) => r.stats.berries,
                  "Знакомые, пкс": (r) => r.familiar.mean,
                  "Незнакомые, пкс": (r) => r.unseen.mean,
                  "Оценка общего теста": (r) => r.fitness,
                }).map(([k, f]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    {results.map((r) => (
                      <td key={r.id}>
                        {typeof f(r) === "string" ? f(r) : fmt(f(r), 3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3>Дистанция по забегам</h3>
          <Chart
            lines={results.map((r) => ({
              name: name(r.id).name,
              values: r.values,
            }))}
          />
        </section>
      )}
    </div>
  );
}
