import { memo, useLayoutEffect, useRef, useState } from "react";
import { buttons, layerName } from "./Builder";
import { fmt } from "./api";

const PAGE = 48;
const tint = (v) => (v < 0 ? "#c7502a" : "#087c69");
const power = (v) => Math.min(1, Math.abs(v));
const part = (x, n) => (x + 0.5) / n;
const center = (x, y, w) => ({ left: (100 * x) / w + "%", top: y });
const describe = (name) => (name === "gru" ? "GRU" : layerName(name).trim());

function layers({ graph, step }) {
  return [
    { name: "input", values: step.activity.input },
    ...graph.map((l) => ({
      ...l,
      values: step.activity[l.name] || step.hidden[l.name],
    })),
    { name: "buttons", values: step.scores },
  ];
}

function drawEdge(ctx, a, b, color, alpha, width) {
  if (!a || !b) return;
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.strokeStyle = color;
  ctx.globalAlpha = alpha;
  ctx.lineWidth = width;
  ctx.stroke();
}

function wires(ctx, columns, step, selected, mini) {
  ctx.lineCap = "round";
  for (let i = 1; i < columns.length - 1; i++) {
    const col = columns[i],
      prev = columns[i - 1];
    for (const node of col.nodes) {
      const connections = col.incoming[node.id];
      for (const source of mini ? connections.slice(0, 2) : connections) {
        const start = prev.byId.get(source);
        if (!start) continue;
        const v = start.value;
        drawEdge(
          ctx,
          start,
          node,
          tint(v),
          0.09 + power(v) * (mini ? 0.35 : 0.2),
          mini ? 1.8 : 1,
        );
      }
    }
  }
  const prev = columns.at(-2);
  for (const out of columns.at(-1).nodes) {
    const j = out.id;
    const terms = mini
      ? step.strongest[j]
      : step.terms[j]
          .map((v, k) => [k, v])
          .filter(([k]) => prev.byId.has(k))
          .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
          .slice(0, j === selected ? 8 : 3);
    const max = Math.max(...terms.map(([, v]) => Math.abs(v)), 1e-9);
    for (const [source, v] of terms) {
      const r = Math.abs(v) / max;
      if (r > 0)
        drawEdge(
          ctx,
          prev.byId.get(source),
          out,
          tint(v),
          (0.23 + 0.63 * r) * (mini || selected === j ? 1 : 0.53),
          0.65 + r * (mini ? 3 : 1.8),
        );
    }
  }
  ctx.globalAlpha = 1;
}

// Miniatures have a fixed drawing budget. Several units may share a pixel
// cluster. The detail view always provides an addressable node for every unit.
export const MiniNetwork = memo(function MiniNetwork({ packet }) {
  const ref = useRef(null);
  useLayoutEffect(() => {
    const ctx = ref.current.getContext("2d", { alpha: false });
    const { step, buttons } = packet;
    ctx.fillStyle = "#f7f9fb";
    ctx.fillRect(0, 0, 320, 208);
    const list = layers(packet);
    const columns = list.map((l, i) => {
      const size = l.values.length;
      const count = Math.min(48, size);
      const cols = Math.ceil(count / 16);
      const rows = Math.ceil(count / cols);
      const nodes = [];
      const byId = new Map();
      for (let id = 0; id < size; id++) {
        const slot = Math.floor((id * count) / size);
        const x =
          15 +
          (290 * i) / (list.length - 1) +
          (Math.floor(slot / rows) - (cols - 1) / 2) * 10;
        const y = 8 + 192 * part(slot % rows, rows);
        const v = l.values[id];
        if (!nodes[slot]) nodes[slot] = { x, y, id, value: v };
        if (Math.abs(v) > Math.abs(nodes[slot].value))
          Object.assign(nodes[slot], { id, value: v });
        byId.set(id, nodes[slot]);
      }
      return { ...l, nodes, byId };
    });
    wires(ctx, columns, step, null, true);
    for (const col of columns) {
      const output = col.name === "buttons";
      const size = output ? 9 : Math.min(7.5, 70 / col.nodes.length + 1.4);
      for (const { x, y, id, value } of col.nodes) {
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fillStyle = output
          ? step.pressed.includes(buttons[id])
            ? "#172535"
            : "#c5cfda"
          : tint(value);
        ctx.globalAlpha = output ? 1 : 0.28 + power(value) * 0.72;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    }
  }, [packet]);
  return (
    <canvas
      ref={ref}
      width="320"
      height="208"
      role="img"
      aria-label={"Активность сети · кадр " + (packet.frame + 1)}
    />
  );
});

function layout(packet, pages) {
  const list = layers(packet);
  const height = Math.max(
    392,
    packet.buttons.length * 50,
    packet.step.inputs.length * 40,
  );
  let width = 0;
  const columns = list.map((l) => {
    const input = l.name === "input",
      output = l.name === "buttons";
    const first = (pages[l.name] || 0) * PAGE;
    const visible = l.values.slice(first, first + PAGE);
    const cols = Math.ceil(visible.length / 16);
    const rows = Math.ceil(visible.length / cols);
    const space = input ? 84 : output ? 146 : Math.max(74, cols * 30 + 14);
    const mid = width + space / 2;
    width += space + 14;
    const nodes = visible.map((value, j) => {
      const x = mid + (Math.floor(j / rows) - (cols - 1) / 2) * 31;
      const y = 38 + height * part(j % rows, rows);
      return { x, y, value, id: first + j };
    });
    return { ...l, mid, nodes, byId: new Map(nodes.map((n) => [n.id, n])) };
  });
  return { width: width - 14, height: height + 38, columns };
}

export function DecisionNetwork({ packet, selected, pick }) {
  const ref = useRef(null);
  const [pages, set] = useState({});
  const { columns, width, height } = layout(packet, pages);
  const { step } = packet;
  const slotHeight = (height - 38) / step.inputs.length;
  useLayoutEffect(() => {
    const ctx = ref.current.getContext("2d");
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, width, height);
    wires(ctx, columns, step, selected, false);
  }, [packet, selected, pages]);
  return (
    <div className="diagram">
      <div className="networkScroll">
        <div
          className="network"
          style={{ minWidth: width, height }}
          data-frame={packet.frame}
        >
          <canvas
            className="wires"
            ref={ref}
            width={width * 2}
            height={height * 2}
            aria-hidden="true"
          />
          {columns.map((col) => (
            <div
              key={col.name}
              className="networkLayer"
              role="group"
              aria-label={describe(col.name)}
            >
              <b className="layerLabel" style={center(col.mid, 14, width)}>
                {describe(col.name)}
              </b>
              {col.nodes.map(({ x, y, id, value }) => {
                const style = center(x, y, width);
                if (col.name === "input") {
                  const frame = Math.max(
                    1,
                    packet.frame + 2 - step.inputs.length + id,
                  );
                  const caption = "Вход " + (id + 1) + " · кадр " + frame;
                  return (
                    <div
                      className={
                        "observation" + (slotHeight < 64 ? " narrow" : "")
                      }
                      key={id}
                      style={style}
                      title={caption}
                    >
                      <img
                        src={"data:image/png;base64," + step.inputs[id]}
                        alt={caption}
                        style={{ height: Math.min(62, slotHeight - 22) }}
                      />
                      <small>
                        <b>{id + 1}</b> · №{frame}
                      </small>
                    </div>
                  );
                }
                if (col.name === "buttons") {
                  const key = packet.buttons[id],
                    pressed = step.pressed.includes(key);
                  return (
                    <button
                      key={id}
                      style={style}
                      aria-pressed={pressed}
                      onClick={() => pick(id)}
                      className={
                        "output" +
                        (pressed ? " down" : "") +
                        (selected === id ? " activeKey" : "")
                      }
                    >
                      <b>
                        {id + 1} · {buttons[key]}
                      </b>
                      <span>
                        {fmt(100 * value)}%{pressed ? " · нажата" : ""}
                      </span>
                    </button>
                  );
                }
                const strength = power(value);
                const label =
                  describe(col.name) +
                  " · №" +
                  (id + 1) +
                  " · " +
                  fmt(value, 6);
                return (
                  <span
                    key={id}
                    className="unit"
                    title={label}
                    aria-label={label}
                    style={{
                      ...style,
                      backgroundColor:
                        "color-mix(in srgb, " +
                        tint(value) +
                        " " +
                        (8 + strength * 92) +
                        "%, white)",
                      color: strength > 0.67 ? "white" : "#192638",
                      fontSize: id >= 999 ? 8 : id >= 99 ? 10 : 11,
                    }}
                  >
                    {id + 1}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <div className="tools legend">
        <small>
          <i />
          Положительный сигнал
        </small>
        <small>
          <i />
          Отрицательный
        </small>
        <small>
          <i />
          Нажатая кнопка
        </small>
        {columns
          .filter((c) => c.values.length > PAGE)
          .map((c) => (
            <label key={c.name}>
              {describe(c.name)}
              <select
                value={pages[c.name] || 0}
                onChange={(e) => set({ ...pages, [c.name]: +e.target.value })}
              >
                {Array.from(
                  { length: Math.ceil(c.values.length / PAGE) },
                  (_, i) => (
                    <option key={i} value={i}>
                      {1 + i * PAGE}–{Math.min((i + 1) * PAGE, c.values.length)}
                    </option>
                  ),
                )}
              </select>
            </label>
          ))}
      </div>
    </div>
  );
}
