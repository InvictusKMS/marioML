export const offline = window.snapshot;
export const url = (route, query = {}) =>
  "/api/" + route + "?" + new URLSearchParams(query);
export async function api(route, query = {}, body, signal) {
  const response = await fetch(
    url(route, query),
    body
      ? {
          method: "POST",
          body: JSON.stringify(body),
          headers: {
            "Content-Type": "application/json",
            "X-MarioML": "studio",
          },
        }
      : { signal },
  );
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}
export const fmt = (n, d = 1) =>
  n == null
    ? "—"
    : Number(n).toLocaleString("ru-RU", { maximumFractionDigits: d });
export const labels = { left: "Влево", right: "Вправо", y: "Бег", b: "Прыжок" };
export const outcomes = {
  goal: "Финиш",
  death: "Смерть",
  stalled: "Остановка",
  timeout: "Лимит",
  level_exit: "Выход",
  series: "Серия",
};
export const pad = (n) => String(n).padStart(4, "0");
export function fileURL(series, epoch, level, file) {
  if (!offline) return url("file", { series, epoch, level, file });
  return (
    `epoch_${pad(epoch)}/` +
    (level > 1 && file !== "weights.npz"
      ? `level_${String(level).padStart(2, "0")}/`
      : "") +
    file
  );
}
export const goals = (r) => r.goals ?? Number(r.reason === "goal");
export function decode(value) {
  return Uint8Array.from(atob(value), (c) => c.charCodeAt(0));
}
export function download(rows, filename) {
  const link = document.createElement("a");
  const text = rows
    .map((r) =>
      r
        .map(
          (v) =>
            '"' +
            String(v ?? "")
              .replace(/^[=+@-]/, (m) => (typeof v === "string" ? "'" + m : m))
              .replaceAll('"', '""') +
            '"',
        )
        .join(";"),
    )
    .join("\r\n");
  link.href = URL.createObjectURL(
    new Blob(["\ufeff", text], { type: "text/csv;charset=utf-8" }),
  );
  link.download = filename + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
