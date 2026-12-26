import { useEffect, useState, useRef } from "react";
import {
  Boxes,
  Play,
  ChartColumn,
  ChevronLeft,
  Film,
  Columns2,
  Plus,
  ChartSpline,
} from "lucide-react";
import { api, fmt } from "./api";
import { Builder, Field, buttons } from "./Builder";
import {
  Training,
  Test,
  defaults,
  options,
  population,
  rewards,
} from "./Training";
import { Analytics, Trend, WeightHistory, Figures } from "./Analytics";
import { Library, Compare } from "./Library";
import { Runs, Cells } from "./Viewer";
import { Gallery } from "./Gallery";
import "./lab.css";

const pages = { Модели: Boxes, Обучение: Play, Результаты: ChartColumn };
const parent = {
  Конструктор: "Модели",
  "Новая модель": "Модели",
  "Новый эксперимент": "Обучение",
  Тестирование: "Результаты",
  Забеги: "Результаты",
  Аналитика: "Результаты",
  "Сравнение моделей": "Результаты",
  Веса: "Аналитика",
};
const views = {
  Модели: Library,
  "Новая модель": Library,
  Конструктор: Builder,
  Обучение: Experiments,
  "Новый эксперимент": Training,
  Результаты: Results,
  Забеги: Runs,
  Аналитика: Analytics,
  "Сравнение моделей": Compare,
  Тестирование: Test,
  Веса: WeightHistory,
};

function Job({ env, act, page }) {
  const j = env.job;
  if ((!j.id && !j.movie) || (!j.running && !j.error && page !== "Обучение"))
    return null;
  const exp = env.experiments.find((e) => e.id === j.id);
  if (exp && page !== "Обучение" && !j.error) return null;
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
      {j.error && <p role="alert">{j.error}</p>}
      <details>
        <summary>Журнал запуска</summary>
        {j.running && j.memory?.length > 0 && (
          <>
            <small>Память GRU</small>
            <Cells data={j.memory} />
          </>
        )}

        <pre>{env.lines.join("\n")}</pre>
      </details>
    </section>
  );
}
function Results(props) {
  const { env, exp, go, rows, open, setChosen } = props;
  const attempts = rows.filter(
    (r) => r.split === (exp?.test ? "test" : "train"),
  );
  const best = attempts.reduce(
    (v, r) => (!v || r.counts.pixel > v.counts.pixel ? r : v),
    null,
  );
  const name = env.models.find((m) => m.id === exp?.models[0])?.name;
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>
            {exp
              ? exp.test
                ? "Общий тест · " + exp.models.length + " моделей"
                : name
              : "Сравнение моделей"}
          </h2>
          <div className="tools">
            {exp && (
              <button onClick={() => go("Забеги")}>
                <Film size={16} />
                Забеги
              </button>
            )}
            {exp && (
              <button onClick={() => go("Аналитика")}>
                <ChartSpline size={16} />
                Подробная статистика
              </button>
            )}
            <button
              className="primary"
              onClick={() => {
                if (exp?.test) setChosen(exp.models);
                go("Сравнение моделей");
              }}
            >
              <Columns2 size={16} />
              Сравнить модели
            </button>
          </div>
        </div>
        {exp ? (
          <Figures
            values={{
              [exp.test ? "Проверено моделей" : "Завершено эпох"]: exp.epochs,
              Забеги: exp.runs,
              "Лучшая дистанция, пкс": best?.counts.pixel,
              Финиши: attempts.filter((r) => r.reason === "goal").length,
              "Средняя оценка": attempts.length
                ? attempts.reduce((a, r) => a + r.fitness, 0) / attempts.length
                : null,
            }}
          />
        ) : (
          <p>
            Здесь появятся записи и статистика. Запустите обучение или выберите
            несколько моделей для общего теста.
          </p>
        )}
      </section>
      {exp && (
        <div className="resultsBody">
          <Gallery {...props} />
          {best && <Trend rows={attempts} open={open} />}
        </div>
      )}
    </div>
  );
}

function Experiments(props) {
  const {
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
  } = props;
  if (!exp) return <Training {...props} />;
  const leader = rows.find((r) => r.epoch === exp.best?.winner);
  return (
    <div className="stack">
      <section>
        <div className="between">
          <h2>{exp.name}</h2>
          <button onClick={() => go("Новый эксперимент")}>
            <Plus size={16} />
            Новый эксперимент
          </button>
        </div>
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
          <button onClick={() => go("Результаты")}>Результаты и видео</button>
          {!exp.test && (
            <button
              onClick={() => {
                setCfg(exp.cfg);
                setModel(exp.models[0]);
                go("Новый эксперимент");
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
        <details>
          <summary>Все эксперименты · {env.experiments.length}</summary>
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
        </details>
      </section>
    </div>
  );
}

export function Lab({ Logo }) {
  const [env, update] = useState(),
    [page, changePage] = useState("Модели"),
    [error, fail] = useState(""),
    [status, notify] = useState(""),
    [sending, wait] = useState(false);
  const [cfg, setCfg] = useState(),
    [a, setA] = useState(),
    [draft, setDraft] = useState({}),
    [batch, setBatch] = useState(32),
    [model, setModel] = useState(""),
    [chosen, setChosen] = useState([]);
  const [id, focus] = useState(""),
    [run, setRun] = useState(""),
    [history, setHistory] = useState({}),
    [requested, request] = useState(null);
  const current = useRef(null),
    notifier = useRef(null);
  function go(target) {
    changePage(target);
    fail("");
    window.scrollTo(0, 0);
  }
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
      focus(catalog.job.id || catalog.experiments[0]?.id || "");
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
  const needsHistory = [
    "Обучение",
    "Забеги",
    "Аналитика",
    "Результаты",
  ].includes(page);
  const rows = history.id === id ? history.rows : [],
    gens = history.id === id ? history.generations : [];
  useEffect(() => {
    if (!exp || !needsHistory) return;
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
  }, [id, needsHistory, exp?.runs, exp?.epochs, exp?.state.generation]);
  useEffect(() => {
    if (requested) {
      const row = rows.find((r) => r.epoch === requested || r.id === requested);
      if (row || rows.length >= exp?.runs) {
        setRun(row?.id || "");
        request(null);
      }
    }
  }, [rows, requested, exp?.runs]);
  function select(key, target = "Обучение", epoch = null) {
    focus(key);
    go(target);
    setRun("");
    request(epoch);
  }
  function open(r) {
    if (r) {
      setRun(r.id);
      go("Забеги");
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
      select(r.id, route === "test" ? "Результаты" : "Обучение"),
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
    draft,
    setDraft,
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
  const Component = views[page];
  const back = parent[page];
  const active = parent[back] || back || page;
  const requires = ["Забеги", "Аналитика", "Веса"].includes(page);
  return (
    <div className="lab">
      <header>
        <div className="labbar">
          <Logo />
          <nav className="links" aria-label="Разделы">
            {Object.entries(pages).map(([k, Icon]) => (
              <button
                key={k}
                className={active === k ? "here" : ""}
                aria-current={active === k ? "page" : undefined}
                onClick={() => go(k)}
              >
                <Icon size={17} />
                {k}
              </button>
            ))}
          </nav>
          {env?.job.running && env.job.id ? (
            <button className="bare server" onClick={() => select(env.job.id)}>
              <i />
              {env.job.paused ? "На паузе" : "В работе"} ·{" "}
              {env.experiments.find((e) => e.id === env.job.id)?.epochs ?? 0} /{" "}
              {env.job.target}
            </button>
          ) : (
            <span className="server">
              <i />
              {env?.job.running ? "В работе" : "Локально"}
            </span>
          )}
        </div>
      </header>
      <main>
        <div className="between topLab">
          <div>
            {back && (
              <button className="bare back" onClick={() => go(back)}>
                <ChevronLeft size={15} />
                {back}
              </button>
            )}
            <h1>{page === "Модели" ? "Мои модели" : page}</h1>
          </div>
          {env?.experiments.length > 0 &&
            (requires || page === "Обучение" || page === "Результаты") && (
              <div className="tools">
                {page === "Аналитика" && !exp?.test && (
                  <button onClick={() => go("Веса")}>История весов</button>
                )}
                <Field
                  label="Эксперимент"
                  value={id}
                  options={options(env.experiments)}
                  onChange={(key) => select(key, page)}
                />
              </div>
            )}
          {page === "Модели" && env?.models.length > 0 && (
            <button
              className="primary"
              onClick={() => {
                setDraft({});
                go("Новая модель");
              }}
            >
              <Plus size={17} />
              Новая модель
            </button>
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
              <p>Выберите эксперимент.</p>
            ) : (
              <Component
                key={requires || page === "Результаты" ? id : page}
                {...props}
              />
            )}
          </>
        ) : (
          <p>Подключение…</p>
        )}
        <footer className="between">
          <span>marioML</span>
          <a href="?legacy">Прежние серии · Legacy Evolution</a>
        </footer>
      </main>
    </div>
  );
}
