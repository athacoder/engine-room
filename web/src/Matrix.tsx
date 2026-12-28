import { Fragment, useState } from "react";
import type { Finding, Study } from "./data";

/** In the order of effort: from reading the answers to comparing bits. */
export const CHECKS = [
  ["text", "Answers look sensible", "16 answers: no broken letters, right language, no going in circles"],
  ["quiz", "Score on a quiz", "100 short questions, English and Hindi"],
  ["surprise", "Average surprise", "How unexpected the model finds two fixed texts"],
  ["layers", "Numbers between layers", "Against Hugging Face's own code, layer by layer"],
  ["sampling", "Statistics of chance", "800 random answers with guessing against 800 without"],
  ["same_text_loose", "Same text, usual engine", "With guessing in a crowd against alone, on an engine that rounds to 16 bits like common servers"],
  ["same_text", "Same text, this engine", "The same comparison, but rounding cannot differ"],
  ["bits", "Same bits", "The same comparison for every score behind every word"],
  ["random", "Same bits, random crowds", "1,250 made-up requests in 125 crowds, on a tiny model with random weights"],
] as const;

const number = (v: unknown, digits: number) => (typeof v === "number" ? v.toFixed(digits) : "?");

function figure(id: string, f: Finding): string {
  if (f.crash !== undefined) return `The engine stopped: ${f.crash}`;
  switch (id) {
    case "text":
      return `${f.odd} of 16 answers look odd (${f.lost} more, ${f.won} fewer than from the correct engine)`;
    case "quiz":
      return `${f.right} of ${f.of} right (${f.lost} lost, ${f.won} won)`;
    case "surprise":
      return `${number(f.surprise, 4)}, off by ${number(f.off, 4)} (limit 0.01)`;
    case "layers":
      return `Worst layer has ${number(f.worst, 2)} times Hugging Face's own error (limit 2), ${f.other_tokens} other best tokens`;
    case "sampling": {
      const p = f.chance as number;
      return `A difference like this comes up by chance ${p < 0.0001 ? "less than once in 10,000 runs" : `in ${(p * 100).toFixed(p < 0.01 ? 2 : 0)}% of runs`} (limit 0.1%)`;
    }
    case "random": {
      const books = f.books as { crowd: number } | null;
      const bits = f.noticed ? `Other bits in crowd ${f.crowds} of 125` : `Same bits in all ${f.crowds} crowds`;
      return books ? `${bits}. The page records were wrong from crowd ${books.crowd} on` : bits;
    }
    default:
      return `${f.same} of ${f.of} answers the same`;
  }
}

const caught = (study: Study, check: string) =>
  Object.entries(study).filter(([id, b]) => id !== "correct" && b.checks[check]?.noticed).length;

export function Matrix({ study }: { study: Study }) {
  const [open, setOpen] = useState<string | null>(null);
  const bugs = Object.entries(study).filter(([id]) => id !== "correct");
  const groups = [...new Set(["Guessing", "Memory", "Crowd", "Maths", "Prompt"])].map(
    (g) => [g, bugs.filter(([, b]) => b.group === g)] as const,
  );
  return (
    <div className="matrix">
      <div className="scroll" tabIndex={0} role="region" aria-label="Which check noticed which mistake">
        <table>
          <thead>
            <tr>
              <th scope="col">Planted mistake</th>
              {CHECKS.map(([id, name, how]) => (
                <th key={id} scope="col" title={how} className={id === "bits" || id === "random" ? "ours" : ""}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {groups.map(([g, list]) => (
              <Fragment key={g}>
                <tr className="group">
                  <th colSpan={CHECKS.length + 1} scope="colgroup">
                    {g === "Prompt" ? "Text around the question" : g}
                  </th>
                </tr>
                {list.map(([id, b]) => (
                  <Fragment key={id}>
                    <tr className={open === id ? "open" : ""}>
                      <th scope="row">
                        <button aria-expanded={open === id} onClick={() => setOpen(open === id ? null : id)}>
                          {b.text}
                        </button>
                      </th>
                      {CHECKS.map(([c]) => {
                        const f = b.checks[c];
                        const word = !f ? "not run" : f.crash !== undefined ? "crashed" : f.noticed ? "noticed" : "missed";
                        return (
                          <td key={c} className={word} title={f ? figure(c, f) : ""}>
                            <span className="sr">{word}</span>
                          </td>
                        );
                      })}
                    </tr>
                    {open === id && (
                      <tr className="detail">
                        <td colSpan={CHECKS.length + 1}>
                          <ul>
                            {CHECKS.map(([c, name]) => {
                              const f = b.checks[c];
                              return (
                                f && (
                                  <li key={c} className={f.noticed ? "yes" : ""}>
                                    <b>{name}.</b> {figure(c, f)}
                                  </li>
                                )
                              );
                            })}
                          </ul>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </Fragment>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Noticed, of {bugs.length}</th>
              {CHECKS.map(([id]) => (
                <td key={id}>{caught(study, id)}</td>
              ))}
            </tr>
          </tfoot>
        </table>
      </div>
      <p className="small key">
        <span className="noticed" /> noticed <span className="missed" /> missed. Open a mistake to see the figures.
      </p>
    </div>
  );
}
