import { useEffect, useRef, useState } from "react";
import { url } from "./api";

const FPS = 30;
const BATCH = 60;
const KEEP_PREVIOUS = 12;

// The server sends a complete input stack at the start of each range, then
// just the newest observation. A seek always starts an independent range.
async function readRange(id, comparison, start, count, stride, signal, accept) {
  const route = comparison ? "lab/comparison" : "lab/playback";
  const response = await fetch(url(route, { id, start, count, stride }), {
    signal,
  });
  if (!response.ok) throw new Error((await response.json()).error);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "",
    expected = start,
    inputs,
    graph,
    tracks;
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
        if (comparison) {
          // Finished runs hold their final image and decision. Each range
          // starts independently, including a seek past a short run's end.
          tracks = packet.tracks.map((v, i) => {
            if (!v) return tracks[i];
            v.graph ??= tracks[i].graph;
            return v;
          });
          packet.tracks = tracks;
        } else {
          graph ??= packet.graph;
          packet.graph = graph;
          const step = packet.step;
          inputs = inputs ? [...inputs.slice(1), ...step.inputs] : step.inputs;
          step.inputs = inputs;
        }
        accept(packet);
        expected =
          packet.frame === start + count - 1
            ? packet.frame + 1
            : Math.min(packet.frame + stride, start + count - 1);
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
function createPlayback(id, length, comparison, present, setPlaying, fail) {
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
    const count = Math.min(length - end, comparison && !playing ? 1 : BATCH);
    try {
      // At normal speed a row of 6–10 thumbnails gets 15 updates/s.
      // Pausing and stepping still access every original frame.
      const stride =
        comparison && playing && speed >= 1 && id.split(",").length > 5 ? 2 : 1;
      await readRange(
        id,
        comparison,
        end,
        count,
        stride,
        ctrl.signal,
        (packet) => {
          if (ctrl.signal.aborted) return;
          buffer.set(packet.frame, packet);
          end = packet.frame + 1;
          if (packet.frame === cursor) present(packet);
        },
      );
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
    const runway = comparison
      ? 8
      : Math.ceil(FPS * speed * (speed > 1 ? 1.25 : 0.8));
    if (!clock && (end - cursor >= runway || end === length))
      clock = { time: now, frame: cursor };
    if (clock) {
      // Let a CPU-bound comparison follow the available frames smoothly.
      // Restarting the full buffer countdown at every underrun causes pauses.
      const progress = (Math.max(0, now - clock.time) * FPS * speed) / 1000;
      const pace =
        comparison && end < length
          ? Math.min(1, 0.7 + (end - cursor - 1) / 12)
          : 1;
      clock.frame = Math.min(length - 1, clock.frame + progress * pace);
      clock.time = now;
      const next = Math.floor(clock.frame);
      let target = Math.min(end - 1, next);
      while (target > cursor && !buffer.has(target)) target--;
      if (target > cursor) display(target);
      // On a slow disk keep the last verified frame and its activations on
      // screen. Resume from it without jumping ahead by the wait duration.
      if (next >= end) {
        if (comparison) clock.frame = cursor;
        else clock = null;
      }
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

export function usePlayback({ id, frames, comparison = false }) {
  const player = useRef(null);
  const [packet, show] = useState(null),
    [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false),
    [error, fail] = useState("");
  useEffect(() => {
    const instance = createPlayback(
      id,
      frames,
      comparison,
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
  }, [id, frames, comparison]);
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
