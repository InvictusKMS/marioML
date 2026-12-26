import { useState } from "react";
import { Field, fields } from "./Builder";
import { fmt } from "./api";

export const rewards = {
  pixel: "Новый пиксель",
  coin: "Монета",
  mount: "Первая посадка",
  ride: "100 пкс верхом",
  berry: "Ягода",
  loss: "Потеря Йоши",
  mushroom: "Гриб",
  life: "Жизнь",
  death: "Смерть",
  goal: "Финиш",
  second: "Секунда",
};
const genetic = {
  elite: "Элита",
  cross: "Скрещивание",
  light: "Слабая мутация",
  strong: "Сильная мутация",
  random: "Случайные",
  parents: "Пул родителей",
  rate: "Вероятность (0–1)",
  sigma: "Сила мутации",
  strongFactor: "Множитель сильной",
  patience: "Поколений застоя",
  growth: "Рост при застое",
  maxFactor: "Предел роста",
  diversity: "Порог разнообразия",
};
export const options = (items) =>
  Object.fromEntries(
    items.map((i) => (typeof i === "string" ? [i, i] : [i.id, i.name])),
  );
export const population = (g) =>
  ["elite", "cross", "light", "strong", "random"].reduce(
    (s, k) => s + Number(g[k]),
    0,
  );
export const defaults = (env) => ({
  ga: env.ga,
  rom: env.roms[0] || "",
  seed: 42,
  record: "all",
  checkpoint: 5,
  stall: 5,
  repeat: 5,
  validate: 5,
  validation: env.validation,
  stages: [
    {
      name: "Прохождение уровня",
      levels: env.train,
      limit: 60,
      generations: 100,
      criterion: "goal",
      target: 1,
      percent: 80,
      rewards: env.rewards,
    },
  ],
});
export function Checks({ items, values, change, empty }) {
  return (
    <div className="checks">
      {!items.length && <p>{empty}</p>}
      {items.map((x) => {
        const key = x.id || x;
        return (
          <label key={key}>
            <input
              type="checkbox"
              checked={values.includes(key)}
              onChange={(e) =>
                change(
                  e.target.checked
                    ? [...values, key]
                    : values.filter((i) => i !== key),
                )
              }
            />
            {x.name || x}
          </label>
        );
      })}
    </div>
  );
}
export function Storage({ cfg, setCfg }) {
  const f = fields(cfg, setCfg);
  return (
    <section>
      <h2>Хранение новых экспериментов</h2>
      <div className="formline">
        {f("record", "Записи обучения", {
          all: "Все забеги",
          first: "Первая модель поколения",
          off: "Без видео",
        })}
        {f("checkpoint", "Добавлять лидера в библиотеку каждые N поколений")}
      </div>
      <p>
        Для перемотки любого забега оставьте все записи. Проверки записываются
        всегда. Веса каждого кандидата, журнал и лидеры поколений сохраняются
        независимо от частоты пополнения библиотеки. Старые файлы остаются на
        диске.
      </p>
    </section>
  );
}
function Stage({ stage, change, index, env, remove, duplicate }) {
  const f = fields(stage, change),
    r = fields(stage.rewards, (rewards) => change({ ...stage, rewards }));
  return (
    <section>
      <div className="between">
        <h2>Этап {index + 1}</h2>
        <div className="tools">
          <button onClick={duplicate}>Дублировать</button>
          {remove && <button onClick={remove}>Убрать этап</button>}
        </div>
      </div>
      <div className="formline">
        {f("name", "Навык", null, { type: "text" })}
        {f("generations", "Максимум поколений")}
        {f("limit", "Лимит забега, с")}
      </div>
      <h3>Стартовые сохранения</h3>
      <Checks
        items={env.train}
        values={stage.levels}
        change={(levels) => change({ ...stage, levels })}
        empty="Добавьте состояния .000–.009 в game/train или game/levels."
      />
      <div className="formline">
        {f("criterion", "Условие успеха", {
          pixel: "Дистанция",
          coin: "Монеты",
          mount: "Посадка",
          ride: "Сотни пкс верхом",
          berry: "Ягоды",
          mushroom: "Грибы",
          life: "Жизни",
          goal: "Финиш",
          fitness: "Оценка",
        })}
        {f("target", "Не менее", null, { min: -1e10 })}
        {f("percent", "Успешных попыток, %", null, { max: 100 })}
      </div>
      <details>
        <summary>Награды и штрафы · 11 коэффициентов</summary>
        <div className="gridfields">
          {Object.entries(rewards).map(([k, label]) =>
            r(k, label, null, { min: -1e6 }),
          )}
        </div>
      </details>
    </section>
  );
}
export function Training({
  env,
  cfg,
  setCfg,
  model,
  setModel,
  batch,
  setBatch,
  act,
  go,
  busy,
  page,
  launch,
}) {
  const [name, setName] = useState(
      "Эксперимент " + (env.experiments.length + 1),
    ),
    [program, select] = useState(""),
    [title, setTitle] = useState("Моя программа");
  const n = population(cfg.ga),
    f = fields(cfg, setCfg),
    g = fields(cfg.ga, (ga) => setCfg({ ...cfg, ga }));
  function stages(next) {
    setCfg({ ...cfg, stages: next });
  }
  const save = (id) =>
    act("program", { cfg, name: title, id }, (x) => select(x.id));
  return (
    <div className="stack">
      {page === "Программы обучения" && (
        <section>
          <h2>Последовательность этапов</h2>
          <p>
            Для каждого этапа выберите сохранения, критерий и награды. При
            переходе лучшие сети сохранят свои веса.
          </p>
          <div className="pipeline">
            {cfg.stages.map((s, i) => (
              <div key={i}>
                <b>
                  {i + 1} · {s.name}
                </b>
                <small>
                  Карт {s.levels.length} · до {s.generations} поколений ·{" "}
                  {s.percent}% успеха
                </small>
              </div>
            ))}
          </div>
          <button
            onClick={() => {
              stages(
                [
                  ["Движение", "pixel", 300],
                  ["Прыжки через пропасти", "pixel", 800],
                  ["Сбор монет", "coin", 3],
                  ["Посадка на Йоши", "mount", 1],
                  ["Ягоды", "berry", 1],
                  ["Прохождение уровня", "goal", 1],
                  ["Несколько карт", "goal", 1],
                ].map(([name, criterion, target]) => ({
                  ...defaults(env).stages[0],
                  name,
                  criterion,
                  target,
                  levels: [],
                })),
              );
            }}
          >
            Загрузить пример из семи этапов
          </button>
        </section>
      )}
      <section>
        <div className="between">
          <h2>Популяционная эволюция</h2>
          <a href="?legacy">Legacy Evolution</a>
        </div>
        <div className="formline">
          <Field
            label="Стартовая модель"
            value={model}
            options={{
              "": "Выберите модель",
              ...options(env.models.filter((x) => !x.archived)),
            }}
            onChange={setModel}
          />
          <button onClick={() => go("Мои модели")}>Мои модели</button>
          {f("rom", "Файл игры", { "": "Выберите игру", ...options(env.roms) })}
          {f("seed", "Начальное число")}
          {f("stall", "Простой, с")}
        </div>
        <div className="formline">
          <Field
            label="Загрузить программу"
            value={program}
            options={{ "": "Текущие настройки", ...options(env.programs) }}
            onChange={(id) => {
              select(id);
              const p = env.programs.find((v) => v.id === id);
              if (p) {
                setCfg(p.cfg);
                setTitle(p.name);
              }
            }}
          />
          <Field
            label="Название программы"
            type="text"
            value={title}
            onChange={setTitle}
          />
          <button onClick={() => save(null)}>Сохранить копию</button>
          {program && <button onClick={() => save(program)}>Обновить</button>}
        </div>
      </section>
      <section>
        <h2>Популяция · {fmt(n)} моделей</h2>
        <div className="gridfields">
          {Object.entries(genetic)
            .slice(0, 6)
            .map(([k, l]) => g(k, l))}
        </div>
        <details>
          <summary>Отбор и адаптация мутаций</summary>
          <div className="gridfields">
            {g("mode", "Скрещивание", {
              mixed: "Чередовать",
              weight: "По весам",
              neuron: "По нейронам",
            })}
            {Object.entries(genetic)
              .slice(6)
              .map(([k, l]) => g(k, l))}
          </div>
        </details>
        <p>
          Размер поколения равен сумме первых пяти групп. В первой популяции
          одна выбранная модель, остальные создаются по начальному числу.
          Родители выбираются со второго поколения.
        </p>
      </section>
      {cfg.stages.map((s, i) => (
        <Stage
          key={i}
          index={i}
          env={env}
          stage={s}
          change={(v) => stages(cfg.stages.map((x, j) => (i === j ? v : x)))}
          remove={
            cfg.stages.length > 1
              ? () => stages(cfg.stages.filter((x, j) => i !== j))
              : null
          }
          duplicate={() => stages([...cfg.stages, s])}
        />
      ))}
      <div className="tools">
        <button
          onClick={() => stages([...cfg.stages, defaults(env).stages[0]])}
        >
          ＋ Добавить этап
        </button>
        <p>
          Переход при достижении доли успешных попыток или лимита поколений.
        </p>
      </div>
      <section>
        <h2>Повторение и проверка</h2>
        <div className="formline">
          {f("repeat", "Повтор предыдущих этапов каждые N поколений")}
          {f("validate", "Проверка каждые N поколений")}
        </div>
        <p>
          Ноль отключает соответствующую операцию. Валидация лидера не влияет на
          выбор родителей.
        </p>
        <Checks
          items={env.validation}
          values={cfg.validation}
          change={(validation) => setCfg({ ...cfg, validation })}
          empty="Нет состояний в game/validation."
        />
      </section>
      <Storage cfg={cfg} setCfg={setCfg} />
      <section>
        <h2>Новый эксперимент</h2>
        <p>
          Размер партии — {fmt(batch)} эпох. Это {Math.floor(batch / n) || 0}{" "}
          полных поколений и {batch % n || 0} дополнительных моделей, если
          программа не завершится раньше.
        </p>
        <div className="formline">
          <Field
            label="Название эксперимента"
            type="text"
            value={name}
            onChange={setName}
          />
          <Field
            label="Эпох за запуск"
            value={batch}
            onChange={setBatch}
            min={1}
          />
          <button onClick={() => setBatch(n)}>Одно поколение</button>
          <button
            className="primary"
            disabled={busy || !model || !cfg.rom}
            onClick={() =>
              launch("train", { cfg, batch, name, models: [model] })
            }
          >
            Запустить обучение
          </button>
        </div>
        <p>
          Одна эпоха — одна модель на всех стартах этапа. Партия может
          закончиться посреди поколения. Для добавления эпох к существующей
          серии откройте «Эксперименты».
        </p>
        {(!model || !cfg.rom) && (
          <p className="accent">Выберите модель и игру в начале страницы.</p>
        )}
      </section>
    </div>
  );
}
export function Test({ env, act, launch, busy, chosen, setChosen }) {
  const [levels, setLevels] = useState(env.test),
    [cfg, setCfg] = useState({ ...defaults(env), limit: 120 }),
    f = fields(cfg, setCfg);
  return (
    <section>
      <h2>Замороженные модели</h2>
      <p>
        Каждая выбранная сеть играет на одних и тех же стартах с одинаковыми
        лимитами и стандартными наградами. Веса сохраняются без изменений.
      </p>
      <Checks
        items={env.models.filter((x) => !x.archived)}
        values={chosen}
        change={setChosen}
        empty="Создайте или импортируйте модель."
      />
      <h3>Независимые уровни</h3>
      <Checks
        items={env.test}
        values={levels}
        change={setLevels}
        empty="Добавьте сохранения в game/test."
      />
      <details>
        <summary>Добавить знакомые и проверочные карты</summary>
        <Checks
          items={[...env.train, ...env.validation]}
          values={levels}
          change={setLevels}
        />
      </details>
      <div className="formline">
        {f("rom", "Файл игры", { "": "Выберите игру", ...options(env.roms) })}
        {f("limit", "Лимит, с")}
        {f("stall", "Простой, с")}
        <button
          className="primary"
          disabled={busy || !levels.length || !chosen.length || !cfg.rom}
          onClick={() =>
            launch("test", {
              name: "Проверка " + (env.experiments.length + 1),
              models: chosen,
              cfg: {
                ...cfg,
                validation: [],
                stages: [{ ...cfg.stages[0], levels, limit: cfg.limit }],
              },
            })
          }
        >
          Протестировать модель
        </button>
      </div>
    </section>
  );
}
