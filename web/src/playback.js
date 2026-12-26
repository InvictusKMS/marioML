import { useEffect, useRef, useState } from "react";
import { url } from "./api";

const FPS = 30;
const BATCH = 60;
const KEEP_PREVIOUS = 12;

// The server sends a complete input stack at the start of each range, then
// just the newest observation. A seek always starts an independent range.
async function readRange(id, start, count, signal, accept) {
  const response = await fetch(url("lab/playback", { id, start, count }), {
    signal,
  });
  if (!response.ok) throw new Error((await response.json()).error);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "",
    expected = start,
    inputs;
  try {
    while (!signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + decoder.decode(value, { stream: true })).split(
        "\n",
      );
      pending = lines.pop();
      for (const line of lines) {
        const packet = JSON.parse(line);
        if (packet.error) throw new Error(packet.error);
        if (packet.frame !== expected || expected >= start + count)
          throw new Error("Нарушен порядок кадров записи.");
        const step = packet.step;
        inputs = inputs ? [...inputs.slice(1), ...step.inputs] : step.inputs;
        step.inputs = inputs;
        accept(packet);
        expected++;
      }
    }
    if (expected !== start + count)
      throw new Error("Запись загрузилась не полностью.");
  } finally {
    reader.releaseLock();
  }
}

// One buffer per mounted player. Polling the job and the history cannot
// invalidate the decoder, reset the clock or replace the displayed frame.
function createPlayback(id, length, present, setPlaying, fail) {
  const buffer = new Map();
  let cursor = 0,
    end = 0,
    speed = 1,
    playing = false;
  let request, animation, debounce, clock;

  function pause() {
    playing = false;
    cancelAnimationFrame(animation);
    setPlaying(false);
  }

  function cancelRead() {
    clearTimeout(debounce);
    request?.abort();
    request = null;
  }

  async function fill() {
    const ahead = playing ? Math.ceil(FPS * Math.max(2, 1.5 * speed)) : BATCH;
    if (request || end >= length || end - cursor >= ahead) return;
    const ctrl = new AbortController();
    request = ctrl;
    const count = Math.min(length - end, BATCH);
    try {
      await readRange(id, end, count, ctrl.signal, (packet) => {
        if (ctrl.signal.aborted) return;
        buffer.set(packet.frame, packet);
        end = packet.frame + 1;
        if (packet.frame === cursor) present(packet);
      });
    } catch (error) {
      if (ctrl.signal.aborted) return;
      ctrl.abort();
      request = null;
      pause();
      fail(
        error instanceof TypeError
          ? "Потеряна связь с сервером записи."
          : error.message,
      );
      return;
    }
    if (ctrl.signal.aborted) return;
    request = null;
    if (playing) fill();
  }

  function display(index) {
    cursor = index;
    present(buffer.get(index));
    // A little history for stepping backwards, not the entire run.
    for (const k of buffer.keys()) {
      if (k >= index - KEEP_PREVIOUS) break;
      buffer.delete(k);
    }
  }

  function tick(now) {
    if (!playing) return;
    // Faster playback needs more headroom for the next disk seek.
    const runway = Math.ceil(FPS * speed * (speed > 1 ? 1.25 : 0.8));
    if (!clock && (end - cursor >= runway || end === length))
      clock = { time: now, frame: cursor };
    if (clock) {
      const next = Math.min(
        length - 1,
        clock.frame +
          Math.floor((Math.max(0, now - clock.time) * FPS * speed) / 1000),
      );
      if (next > cursor && end > cursor + 1) display(Math.min(end - 1, next));
      // On a slow disk keep the last verified frame and its activations on
      // screen. Resume from it without jumping ahead by the wait duration.
      if (next >= end) clock = null;
    }
    if (cursor === length - 1 && buffer.has(cursor)) return pause();
    fill();
    animation = requestAnimationFrame(tick);
  }

  function seek(index) {
    pause();
    fail("");
    cursor = index;
    if (buffer.has(cursor)) {
      display(cursor);
      return;
    }
    cancelRead();
    buffer.clear();
    end = cursor;
    debounce = setTimeout(fill, 55);
  }

  return {
    start: fill,
    seek,
    toggle() {
      if (playing) return pause();
      if (cursor === length - 1) seek(0);
      clearTimeout(debounce);
      fail("");
      playing = true;
      setPlaying(true);
      clock = null;
      fill();
      animation = requestAnimationFrame(tick);
    },
    rate(value) {
      speed = value;
      if (clock) clock = { time: performance.now(), frame: cursor };
    },
    dispose() {
      playing = false;
      cancelRead();
      cancelAnimationFrame(animation);
      buffer.clear();
    },
  };
}

export function usePlayback({ id, frames }) {
  const player = useRef(null);
  const [packet, show] = useState(null),
    [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false),
    [error, fail] = useState("");
  useEffect(() => {
    const instance = createPlayback(
      id,
      frames,
      (v) => {
        show(v);
        setPos(v.frame);
      },
      setPlaying,
      fail,
    );
    player.current = instance;
    instance.start();
    return instance.dispose;
  }, [id, frames]);
  return {
    packet,
    pos,
    playing,
    error,
    seek(index) {
      const target = Math.max(0, Math.min(index, frames - 1));
      setPos(target);
      player.current.seek(target);
    },
    toggle: () => player.current.toggle(),
    rate: (value) => player.current.rate(value),
  };
}
