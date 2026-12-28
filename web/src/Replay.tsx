import { useEffect, useMemo, useState } from "react";
import type { Replay as Data } from "./data";

const SPEEDS = [
  [1, "Real speed"],
  [4, "4 times slower"],
  [12, "12 times slower"],
] as const;

/** What each request has written before a step, so that any step can be shown at once. */
function prefixes(d: Data) {
  const text = d.requests.map(() => "");
  const count = d.requests.map(() => 0);
  return d.steps.map((s) => {
    const before = { text: [...text], count: [...count] };
    for (const did of s.did) {
      text[did.r] += did.said.join("");
      count[did.r] = (count[did.r] ?? 0) + did.said.length;
    }
    return before;
  });
}

export function Replay({ data }: { data: Data }) {
  const [at, setAt] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [slow, setSlow] = useState(4);
  const before = useMemo(() => prefixes(data), [data]);
  const last = data.steps.length - 1;
  const step = data.steps[at]!;
  const then = before[at]!;

  useEffect(() => {
    if (!playing) return;
    if (at >= last) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setAt(at + 1), step.ms * slow);
    return () => clearTimeout(t);
  }, [playing, at, last, slow, step.ms]);

  const holders = useMemo(() => {
    const m = new Map<number, number[]>();
    for (const [r, pages] of step.held) for (const p of pages) m.set(p, [...(m.get(p) ?? []), r]);
    return m;
  }, [step]);
  const running = new Set(step.held.map(([r]) => r));
  const now = new Map(step.did.map((d) => [d.r, d]));
  const written = then.count.reduce((a, b) => a + b, 0) + step.did.reduce((a, d) => a + d.said.length, 0);
  const seconds = data.steps.slice(0, at + 1).reduce((a, s) => a + s.ms, 0) / 1000;

  return (
    <div className="replay">
      <div className="controls">
        <button
          className="play"
          onClick={() => {
            if (at >= last) setAt(0);
            setPlaying(!playing);
          }}
        >
          {playing ? "Pause" : at >= last ? "Play again" : "Play"}
        </button>
        <label className="track">
          <span>
            Step {at + 1} of {last + 1}
          </span>
          <input
            type="range"
            min={0}
            max={last}
            value={at}
            aria-label="Step"
            onChange={(e) => {
              setPlaying(false);
              setAt(Number(e.target.value));
            }}
          />
        </label>
        <select value={slow} onChange={(e) => setSlow(Number(e.target.value))} aria-label="Speed">
          {SPEEDS.map(([n, name]) => (
            <option key={n} value={n}>
              {name}
            </option>
          ))}
        </select>
      </div>

      <div className="stage">
        <ol className="requests">
          {data.requests.map((r, i) => {
            const did = now.get(i);
            const count = (then.count[i] ?? 0) + (did?.said.length ?? 0);
            const done = count >= r.tokens;
            const state = done
              ? r.same_bits
                ? `Done: ${count} tokens, same bits as alone`
                : "Done, but some bits differ"
              : did
                ? did.said.length
                  ? "Writing"
                  : "Reading its question"
                : running.has(i)
                  ? "Waits for its turn"
                  : count > 0
                    ? "Pushed out: no memory left"
                    : "Not here yet";
            return (
              <li key={i} className={`${r.language}${done ? " done" : ""}${did || done ? "" : " away"}`}>
                <div className="who">
                  <b>{i + 1}</b>
                  <span lang={r.language}>{r.question}</span>
                </div>
                <p className="answer" lang={r.language}>
                  <span className="given">{r.start}</span>
                  {then.text[i]}
                  {did && did.said.length > 0 && (
                    <>
                      <mark>{did.said.slice(0, did.right).join("")}</mark>
                      {did.said.slice(did.right).join("")}
                      {did.wrong.length > 0 && <s>{did.wrong.join("")}</s>}
                    </>
                  )}
                </p>
                <span className="state">{state}</span>
              </li>
            );
          })}
        </ol>

        <aside>
          <h3>Memory</h3>
          <div className="pages" role="img" aria-label={`${holders.size} of ${data.pages} pages in use, ${step.kept.length} kept for later`}>
            {Array.from({ length: data.pages }, (_, p) => {
              const by = holders.get(p);
              const kind = by ? (by.length > 1 ? "shared" : data.requests[by[0]!]!.language) : step.kept.includes(p) ? "kept" : "free";
              return (
                <span key={p} className={kind} title={by ? `Page ${p + 1}: request ${by.map((r) => r + 1).join(" and ")}` : `Page ${p + 1}: ${kind}`}>
                  {by && by.map((r) => r + 1).join("·")}
                </span>
              );
            })}
          </div>
          <ul className="legend">
            <li className="en">held by an English request</li>
            <li className="hi">held by a Hindi request</li>
            <li className="shared">shared by several</li>
            <li className="kept">kept, in case the same words come again</li>
          </ul>
          <dl>
            <div>
              <dt>Time</dt>
              <dd>{seconds.toFixed(1)} s</dd>
            </div>
            <div>
              <dt>Written</dt>
              <dd>{written} tokens</dd>
            </div>
            <div>
              <dt>Waiting outside</dt>
              <dd>{step.waiting}</dd>
            </div>
          </dl>
        </aside>
      </div>
      <p className="small">
        <mark>Marked</mark> words were guessed by the small model and accepted. <s>Crossed-out</s> ones were refused. Requests 7 and 8 pick
        their words at random, with a fixed seed. Text in grey was given. Every answer stops after 48 tokens.
      </p>
    </div>
  );
}
