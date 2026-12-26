import { useEffect, useState, useRef } from "react";
import {
  LayoutDashboard,
  Boxes,
  Workflow,
  Play,
  Layers,
  FlaskConical,
  Film,
  ChartColumn,
  Columns2,
  ScanLine,
  SlidersHorizontal,
  Settings,
  ArrowRight,
  CheckCircle2,
  Circle,
} from "lucide-react";
import { api, fmt } from "./api";
import { Builder, Field, buttons } from "./Builder";
import {
  Training,
  Storage,
  Test,
  defaults,
  options,
  population,
  rewards,
} from "./Training";
import { Analytics, Trend, WeightHistory, Figures } from "./Analytics";
import { Library, Compare } from "./Library";
import { Runs, Cells } from "./Viewer";
import "./lab.css";
const pages = {
  Обзор: LayoutDashboard,
  "Мои модели": Boxes,
  Конструктор: Workflow,
  Обучение: Play,
  "Программы обучения": Layers,
  Эксперименты: FlaskConical,
  Забеги: Film,
  Аналитика: ChartColumn,
  "Сравнение моделей": Columns2,
  Тестирование: ScanLine,
  Веса: SlidersHorizontal,
  Настройки: Settings,
};
function Job({ env, act }) {
  const j = env.job;
  if (!j.id && !j.movie) return null;
  const exp = env.experiments.find((e) => e.id === j.id);
  return (
    <section className="job">
      <div className="between">
        <h2>
          {exp?.name || "Создание MP4"} ·{" "}
          {j.error
            ? "Ошибка"
            : j.stopping
              ? "Остановка"
              : j.stopped
                ? "Остановлено"
                : j.running
                  ? j.paused
                    ? "На паузе"
                    : "В работе"
                  : "Завершено"}
        </h2>
        {j.running && !j.stopping && (
          <div className="tools">
            <button onClick={() => act(j.paused ? "continue" : "pause", {})}>
              {j.paused ? "Продолжить" : "Пауза"}
            </button>
            <button onClick={() => act("stop", {})}>Остановить</button>
          </div>
        )}
      </div>
      {exp && (
        <p>
          Эпохи {exp.epochs} / {j.target} · завершено забегов {exp.runs}{" "}
          {j.running &&
            j.level &&
            " · " +
              j.level +
              " · кадр " +
              j.frame +
              " · " +
              j.distance +
              " пкс · " +
              j.buttons.map((k) => buttons[k]).join(" + ")}
        </p>
      )}
      {j.running && j.memory?.length > 0 && (
        <>
          <small>Память GRU</small>
          <Cells data={j.memory} />
        </>
      )}
      {j.error && <p role="alert">{j.error}</p>}
      <details>
        <summary>Журнал запуска</summary>
        <pre>{env.lines.join("\n")}</pre>
      </details>
    </section>
  );
}
function Overview({ env, go, exp, rows, gens, open }) {
  let checks = [
    [!!env.roms.length, "Игра", "Файл .sfc или .smc в game/"],
    [!!env.train.length, "Стартовые состояния", "Слоты Snes9x в game/train/"],
    [!!env.models.length, "Нейросеть", "Сохранённая модель в библиотеке"],
  ];
  const train = rows.filter((r) => r.split === (exp?.test ? "test" : "train"));
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>{exp?.name || "Лаборатория нейросетей"}</h2>
          <button
            className="primary"
            onClick={() => go(env.models.length ? "Обучение" : "Конструктор")}
          >
            {env.models.length ? "Настроить обучение" : "Создать нейросеть"}
            <ArrowRight size={16} />
          </button>
        </div>
        <Figures
          values={
            exp
              ? {
                  "Завершено эпох": exp.epochs,
                  Забеги: exp.runs,
                  "Полных поколений": exp.test ? "—" : gens.length,
                  "Лучшая дистанция, пкс": train.length
                    ? train.reduce((v, r) => Math.max(v, r.counts.pixel), 0)
                    : null,
                }
              : {
                  Модели: env.models.length,
                  "Старты обучения": env.train.length,
                  Валидация: env.validation.length,
                  "Тестовые карты": env.test.length,
                }
          }
        />
      </section>
      {train.length ? (
        <>
          <Trend rows={train} open={open} />
          <section>
            <div className="between">
              <h2>Последние забеги</h2>
              <button onClick={() => go("Забеги")}>Все забеги</button>
            </div>
            {rows
              .slice(-5)
              .reverse()
              .map((r) => (
                <div key={r.id} className="between">
                  <button className="link" onClick={() => open(r)}>
                    Эпоха {r.epoch} · {r.start}
                  </button>
                  <span>
                    {r.counts.pixel} пкс · оценка {fmt(r.fitness)}
                  </span>
                </div>
              ))}
          </section>
        </>
      ) : (
        <div className="pair">
          <section>
            <h2>Подготовка к обучению</h2>
            {checks.map(([ok, name, hint]) => (
              <div className="inline setupRow" key={name}>
                {ok ? (
                  <CheckCircle2 size={19} color="#10856c" />
                ) : (
                  <Circle size={19} color="#9ba5b2" />
                )}
                <div>
                  <b>{name}</b>
                  <p>{hint}</p>
                </div>
              </div>
            ))}
            <button onClick={() => go("Настройки")}>
              Как подготовить файлы
            </button>
          </section>
          <section>
            <h2>Первая серия</h2>
            <p>
              Начните с PixelCNN v2 или соберите свою архитектуру. Сохраните
              модель, выберите карты и укажите число эпох за запуск.
            </p>
            <p>
              При популяции из 32 сетей можно запустить сначала 10 эпох, а затем
              добавить 22. Отбор произойдёт после завершения поколения.
            </p>
            <div className="tools">
              <button onClick={() => go("Мои модели")}>Мои модели</button>
              <a href="?legacy">Открыть старые серии</a>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
function Experiments({
  env,
  exp,
  select,
  batch,
  setBatch,
  busy,
  launch,
  go,
  setCfg,
  setModel,
  rows,
  open,
}) {
  const leader = rows.find((r) => r.epoch === exp.best?.winner);
  return (
    <div className="stack">
      <section>
        <h2>{exp.name}</h2>
        <Figures
          values={{
            Эпохи: exp.epochs,
            Забеги: exp.runs,
            Поколение: exp.test
              ? "—"
              : Math.min(
                  exp.state.generation,
                  Math.floor(exp.epochs / population(exp.cfg.ga)) +
                    Number(!exp.state.done),
                ),
            Этап: exp.cfg.stages[exp.state.stage].name,
          }}
        />
        <div className="tools">
          {!exp.state.done && !exp.test && (
            <Field
              label="Эпох за запуск"
              min={1}
              value={batch}
              onChange={setBatch}
            />
          )}
          {!exp.state.done ? (
            <button
              className="primary"
              disabled={busy}
              onClick={() => launch("resume", { id: exp.id, batch })}
            >
              Продолжить {exp.test ? "тестирование" : "обучение"}
            </button>
          ) : (
            <b className="green">Программа завершена</b>
          )}
          {leader && (
            <button onClick={() => open(leader)}>
              Лидер · эпоха {leader.epoch}
            </button>
          )}
          <button onClick={() => go("Забеги")}>Открыть забеги</button>
          {!exp.test && (
            <button
              onClick={() => {
                setCfg(exp.cfg);
                setModel(exp.models[0]);
                go("Обучение");
              }}
            >
              Повторить настройки
            </button>
          )}
        </div>
        <details>
          <summary>Условия эксперимента</summary>
          <p>
            Начальное число {exp.cfg.seed} · простой {exp.cfg.stall} с · игра{" "}
            {exp.cfg.rom}
          </p>
          {exp.cfg.stages.map((s, i) => (
            <div key={i}>
              <h3>
                {s.name} · {s.limit} с
              </h3>
              <p>{s.levels.join(", ")}</p>
              <Figures
                values={Object.fromEntries(
                  Object.entries(s.rewards).map(([k, v]) => [rewards[k], v]),
                )}
              />
            </div>
          ))}
        </details>
      </section>
      <section>
        <h2>Все эксперименты</h2>
        {env.experiments.map((x) => (
          <div className="between" key={x.id}>
            <button className="link" onClick={() => select(x.id)}>
              {x.name}
            </button>
            <small>
              {x.test ? "Тест" : "Обучение"} · {x.runs} забегов ·{" "}
              {new Date(x.created).toLocaleString("ru")}
            </small>
          </div>
        ))}
      </section>
    </div>
  );
}
function SettingsView(props) {
  return (
    <div className="stack">
      <Storage {...props} />
      <button
        onClick={() => {
          localStorage.setItem(
            "lab-storage",
            JSON.stringify({
              record: props.cfg.record,
              checkpoint: props.cfg.checkpoint,
            }),
          );
          props.go("Обучение");
        }}
      >
        Сохранить настройки в браузере
      </button>
      <section>
        <h2>Файлы игры и сохранения</h2>
        <p>
          Поместите свою игру .sfc или .smc в game/. В Snes9x 1.63 откройте
          горизонтальный уровень, отпустите кнопки и сохранитесь без паузы в
          свободный слот. Скопируйте файлы .000–.009 из Saves. Не используйте
          .srm.
        </p>
        <p>
          Для обучения подходят game/train и game/levels. В game/train/yoshi
          полезны три старта — перед Йоши, верхом у ягод и перед длинной прямой.
          Оставьте другие карты для game/validation и отдельный набор для
          game/test.
        </p>
        <p>
          Локальные данные находятся в logs/lab. Для резервного копирования
          остановите сервер и скопируйте папку целиком. Старые серии доступны в
          Legacy Evolution.
        </p>
      </section>
    </div>
  );
}
export function Lab({ Logo }) {
  const [env, update] = useState(),
    [page, go] = useState("Обзор"),
    [error, fail] = useState(""),
    [status, notify] = useState(""),
    [sending, wait] = useState(false);
  const [cfg, setCfg] = useState(),
    [a, setA] = useState(),
    [batch, setBatch] = useState(32),
    [model, setModel] = useState(""),
    [chosen, setChosen] = useState([]);
  const [id, focus] = useState(""),
    [run, setRun] = useState(""),
    [history, setHistory] = useState({}),
    [requested, request] = useState(null);
  const current = useRef(null),
    notifier = useRef(null);
  async function refresh() {
    const catalog = await api("lab/catalog");
    if (!current.current) {
      let cfg = defaults(catalog);
      try {
        Object.assign(
          cfg,
          JSON.parse(localStorage.getItem("lab-storage") || "{}"),
        );
      } catch {}
      setCfg(cfg);
      setA(catalog.presets["PixelCNN v2"]);
      setModel(catalog.models.find((m) => !m.archived)?.id || "");
      focus(catalog.experiments[0]?.id || "");
    }
    current.current = catalog;
    update(catalog);
  }
  useEffect(() => {
    let t,
      alive = true;
    async function poll() {
      try {
        await refresh();
      } catch (e) {
        fail("Ошибка связи с сервером. " + e.message);
      }
      if (alive)
        t = setTimeout(poll, current.current?.job.running ? 600 : 3000);
    }
    poll();
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, []);
  const exp = env?.experiments.find((e) => e.id === id);
  const rows = history.id === id ? history.rows : [],
    gens = history.id === id ? history.generations : [];
  useEffect(() => {
    if (!exp) return;
    let valid = true;
    async function read() {
      let list = rows,
        summaries = gens,
        d;
      do {
        d = await api("lab/history", {
          id,
          after: list.at(-1)?.cursor || 0,
          generation: summaries.length,
        });
        list = list.concat(d.rows);
        summaries = summaries.concat(d.generations);
        if (valid) setHistory({ id, rows: list, generations: summaries });
      } while (valid && d.rows.length === 1000);
    }
    read().catch((e) => fail(e.message));
    return () => {
      valid = false;
    };
  }, [id, exp?.runs, exp?.epochs, exp?.state.generation]);
  useEffect(() => {
    if (requested && rows.length) {
      setRun(
        rows.find((r) => r.epoch === requested || r.id === requested)?.id || "",
      );
      request(null);
    }
  }, [rows, requested]);
  function select(key, target = "Эксперименты", epoch = null) {
    focus(key);
    go(target);
    setRun("");
    request(epoch);
  }
  function open(r) {
    if (r) {
      setRun(r.id);
      go("Забеги");
      window.scrollTo(0, 0);
    }
  }
  async function act(route, body, then) {
    wait(true);
    fail("");
    notify("");
    try {
      const r = await api("lab/" + route, {}, body);
      await refresh();
      then?.(r);
      if (["model", "edit", "architecture", "program"].includes(route)) {
        notify("Сохранено · " + r.name);
        clearTimeout(notifier.current);
        notifier.current = setTimeout(() => notify(""), 4000);
      }
    } catch (e) {
      fail(e.message);
      window.scrollTo(0, 0);
    } finally {
      wait(false);
    }
  }
  function launch(route, body) {
    act(route, body, (r) =>
      select(r.id, route === "test" ? "Забеги" : "Эксперименты"),
    );
  }
  const busy = !!env?.job.running || env?.busy || sending;
  const props = {
    env,
    page,
    go,
    exp,
    rows,
    gens,
    model,
    setModel,
    chosen,
    setChosen,
    select,
    a,
    setA,
    cfg,
    setCfg,
    batch,
    setBatch,
    busy,
    launch,
    act,
    open,
    run,
    pinRun: setRun,
  };
  const requires = ["Эксперименты", "Забеги", "Аналитика", "Веса"].includes(
    page,
  );
  const Component = {
    Обзор: Overview,
    "Мои модели": Library,
    Конструктор: Builder,
    Обучение: Training,
    "Программы обучения": Training,
    Эксперименты: Experiments,
    Забеги: Runs,
    Аналитика: Analytics,
    "Сравнение моделей": Compare,
    Тестирование: Test,
    Веса: WeightHistory,
    Настройки: SettingsView,
  }[page];
  return (
    <div className="lab">
      <div className="rail">
        <Logo />
        <div className="links">
          {Object.entries(pages).map(([k, Icon]) => (
            <button
              key={k}
              className={page === k ? "selected" : ""}
              onClick={() => {
                go(k);
                window.scrollTo(0, 0);
                fail("");
              }}
            >
              <Icon size={17} />
              {k}
            </button>
          ))}
        </div>
        <a href="?legacy">Legacy Evolution</a>
      </div>
      <main>
        <div className="between topLab">
          <h1>{page === "Конструктор" ? "Конструктор нейросетей" : page}</h1>
          {env?.experiments.length > 0 && (requires || page === "Обзор") ? (
            <Field
              label="Эксперимент"
              value={id}
              options={options(env.experiments)}
              onChange={(key) => select(key, page)}
            />
          ) : (
            <small>Локальный сервер · 127.0.0.1</small>
          )}
        </div>
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        {status && (
          <div className="saved" role="status">
            {status}
          </div>
        )}
        {env ? (
          <>
            <Job {...props} />
            {requires && !exp ? (
              <section>
                <h2>Выберите эксперимент</h2>
                <p>
                  Запустите обучение или тестирование, чтобы увидеть результаты.
                </p>
                <button onClick={() => go("Обучение")}>
                  Настроить обучение
                </button>
              </section>
            ) : (
              <Component key={requires ? id : undefined} {...props} />
            )}
          </>
        ) : (
          <p>Подключение…</p>
        )}
      </main>
    </div>
  );
}
