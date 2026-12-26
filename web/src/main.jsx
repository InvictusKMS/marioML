import { Lab } from "./Lab";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ChartNoAxesCombined,
  Plus,
  Play,
  Square,
  FolderOpen,
  X,
  Terminal,
  ChevronDown,
  Network,
  ListVideo,
  CircleAlert,
} from "lucide-react";
import { api, offline, fmt } from "./api";
import { Welcome, Setup, Checklist } from "./Start";
import { Metrics, Trend, Movie, History, Progress } from "./Stats";
import { Inspector } from "./Player";
import { Weights } from "./Weights";
import "./style.css";

function Logo() {
  return (
    <div className="brand">
      <svg viewBox="0 0 32 32" width="32" height="32" aria-hidden="true">
        <path fill="#ea4727" d="M1 29v-8h7v-6h7V9h7V3h9v26z" />
        <path fill="white" d="M21 17h4v4h-4zM17 21h4v4h-4zM25 21h4v4h-4z" />
      </svg>
      marioML
    </div>
  );
}
const tabs = [
  ["Обзор", ChartNoAxesCombined],
  ["Забеги", ListVideo],
  ["Веса", Network],
];
const snapCat = offline && {
  series: [offline.name],
  shapes: offline.shapes,
  lines: [],
};
function App() {
  const [cat, setCat] = useState(snapCat),
    [series, select] = useState(offline?.name || ""),
    [data, setData] = useState(offline);
  const [error, setError] = useState(""),
    [connected, setConnected] = useState(true);
  const [tab, setTab] = useState(0),
    [epoch, setEpoch] = useState(null);
  const [dialog, setDialog] = useState(""),
    [jobView, setJobView] = useState(false);
  const [dismissed, setDismissedJob] = useState("");
  const [sending, setSending] = useState(false);
  const refresh = useRef(0);
  const [poll, wake] = useState(0);
  const modal = useRef(null);
  const job = cat?.job,
    busy = job?.running || sending;
  function change(name) {
    if (name === series) return;
    select(name);
    setData(null);
    setTab(0);
    setEpoch(null);
    setError("");
    refresh.current++;
  }
  function open(n) {
    setEpoch(n);
    setTab(1);
    window.scrollTo(0, 0);
  }
  function close() {
    setDialog("");
  }
  useEffect(() => {
    if (dialog) modal.current?.showModal();
  }, [dialog]);
  useEffect(() => {
    if (offline) return;
    let rev = "",
      timer,
      stale = false;
    const generation = refresh.current;
    const alive = () => !stale && generation === refresh.current;
    async function update() {
      try {
        const env = await api("catalog");
        if (!alive()) return;
        setCat(env);
        setConnected(true);
        if (!series && env.series.length) {
          change(env.series[0]);
          return;
        }
        if (series && env.series.includes(series)) {
          const stats = await api("series", { series, revision: rev });
          if (!alive()) return;
          if (!stats.unchanged) {
            rev = stats.revision;
            setData(stats);
          }
        } else if (series && !env.job?.running) {
          change(env.series[0] || "");
          return;
        }
        setError("");
      } catch (e) {
        if (alive()) {
          setConnected(!(e instanceof TypeError));
          setError(
            e instanceof TypeError
              ? "Сервер недоступен. Запустите python report.py."
              : e.message,
          );
        }
      }
      if (alive()) timer = setTimeout(update, document.hidden ? 4500 : 1400);
    }
    update();
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [series, poll]);
  async function submit(task, args) {
    setSending(true);
    try {
      const next = await api(task, {}, args);
      refresh.current++;
      if (task !== "stop") {
        setCat((old) => ({ ...old, job: next, lines: [] }));
        if (args.series !== series) change(args.series);
        setDismissedJob("");
        setJobView(true);
      }
      close();
      wake((n) => n + 1);
    } finally {
      setSending(false);
    }
  }
  const rows = data?.rows,
    ready = !!rows?.length;
  const current = epoch && epoch <= rows?.length ? epoch : data?.best;
  const noData = cat && !cat.series.length && !busy;
  const formProps = { cat, series, data, submit, busy };
  const jobLabel = {
    train: "Обучение",
    movie: "Цветной повтор",
    analyze: "Рендер схемы",
  }[job?.task];
  return (
    <>
      <header>
        <div className="wrap top">
          <Logo />
          {!offline && <a href="/">Лаборатория</a>}
          {ready && (
            <nav>
              {tabs.map(([label, Icon], i) => (
                <button
                  className={tab === i ? "here" : ""}
                  key={i}
                  onClick={() => {
                    setTab(i);
                    window.scrollTo(0, 0);
                  }}
                >
                  <Icon size={17} />
                  {label}
                </button>
              ))}
            </nav>
          )}
          <div className="server">
            {!offline && <i className={!connected ? "lost" : ""} />}
            {offline
              ? "Снимок серии"
              : connected
                ? "Локальный сервер"
                : "Нет связи"}
          </div>
        </div>
      </header>
      <main className="wrap">
        {error && (
          <div className="error">
            <CircleAlert size={17} />
            {error}
          </div>
        )}
        {!cat && !error && <p>Подключение к локальному серверу…</p>}
        {cat && !noData && (
          <div className="between title">
            <div className="tools">
              <h1>{["Обучение", "Забеги", "Веса модели"][tab]}</h1>
              <label className="seriesSelect">
                <FolderOpen size={16} />
                <select
                  aria-label="Серия"
                  value={series}
                  onChange={(e) => change(e.target.value)}
                >
                  {[...new Set([series, ...cat.series])].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            </div>
            {!offline && (
              <div className="tools">
                <button disabled={busy} onClick={() => setDialog("new")}>
                  <Plus size={16} />
                  Новая серия
                </button>
                {job?.running && job.task === "train" ? (
                  <button
                    className="primary"
                    disabled={job.stopping || sending}
                    onClick={() =>
                      submit("stop", {}).catch((e) => setError(e.message))
                    }
                  >
                    <Square size={13} fill="currentColor" />
                    {job.stopping ? "Останавливаем…" : "Остановить"}
                  </button>
                ) : (
                  <button
                    className="primary"
                    disabled={busy || !data}
                    onClick={() => setDialog("resume")}
                  >
                    <Play size={14} fill="currentColor" />
                    Продолжить обучение
                  </button>
                )}
              </div>
            )}
          </div>
        )}
        {job &&
          (jobView ||
            job.running ||
            (job.error && job.error !== dismissed)) && (
            <div className={"panel task " + (job.error ? "failed" : "")}>
              <div className="between">
                <div className="inline">
                  <Activity size={16} />
                  <b>
                    {jobLabel} · {job.series}
                  </b>
                  {job.error
                    ? "Ошибка"
                    : job.running
                      ? job.stopping
                        ? "Остановка после эпохи"
                        : job.target && job.series === series
                          ? `${fmt(rows?.length || 0)} / ${fmt(job.target)}`
                          : "Выполняется"
                      : job.stopping
                        ? "Остановлено"
                        : "Готово"}
                </div>
                {!job.running && (
                  <button
                    className="bare"
                    aria-label="Скрыть"
                    onClick={() => {
                      setJobView(false);
                      setCat((old) => ({ ...old, job: null }));
                      setDismissedJob(job.error);
                    }}
                  >
                    <X size={16} />
                  </button>
                )}
              </div>
              {job.error && <p role="alert">{job.error}</p>}
              {job.running && job.target && series === job.series && (
                <progress max={job.target} value={rows?.length || 0} />
              )}
              <details>
                <summary>
                  <Terminal size={15} />
                  Журнал <ChevronDown size={14} />
                </summary>
                <pre>{cat.lines.join("\n")}</pre>
              </details>
            </div>
          )}
        {noData && (
          <div className="first">
            <Welcome />
            <div className="columns">
              <Setup {...formProps} />
              <Checklist cat={cat} />
            </div>
          </div>
        )}
        {ready && (
          <div className="space" key={series}>
            {tab === 0 && (
              <>
                <Metrics rows={rows} best={data.best} />
                <div className="columns">
                  <Trend rows={rows} open={open} />
                  <Movie {...formProps} key={data.best} open={open} />
                </div>
                <History
                  rows={rows}
                  best={data.best}
                  compact
                  open={open}
                  showAll={() => open(current)}
                />
                <Progress rows={rows} config={data.config} />
              </>
            )}
            {tab === 1 && (
              <>
                <Inspector {...formProps} epoch={current} choose={setEpoch} />
                <History rows={rows} best={data.best} open={open} />
              </>
            )}
            {tab === 2 && (
              <Weights {...formProps} epoch={current} choose={setEpoch} />
            )}
          </div>
        )}
        {cat && !ready && !noData && !error && (
          <div className="panel pending">
            <Activity />
            <h2>
              {busy
                ? "Ожидаем первую завершённую эпоху"
                : "У этой серии пока нет завершённых эпох"}
            </h2>
            <p>Здесь появятся график, записи и разбор решений.</p>
          </div>
        )}
        {cat && (
          <footer>
            <span>marioML &nbsp; / &nbsp; Super Mario World</span>
            <span>
              PixelCNN &nbsp; · &nbsp; 4 × 84 × 84 &nbsp; · &nbsp; 30 Гц
            </span>
          </footer>
        )}
      </main>
      {dialog && (
        <dialog
          ref={modal}
          onCancel={close}
          onClick={(e) => {
            if (e.target === modal.current) close();
          }}
        >
          <Setup {...formProps} resume={dialog === "resume"} cancel={close} />
        </dialog>
      )}
    </>
  );
}
createRoot(document.getElementById("root")).render(
  offline || new URLSearchParams(location.search).has("legacy") ? (
    <App />
  ) : (
    <Lab Logo={Logo} />
  ),
);
