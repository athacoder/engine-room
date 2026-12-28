import { useState } from "react";
import type { Language, Ollama, Speed } from "./data";

const GUESSERS = [
  ["none", "No guessing"],
  ["lookup", "Repeats earlier words"],
  ["small", "Small model guesses"],
] as const;
const LANGUAGES: [Language, string][] = [
  ["en", "English"],
  ["hi", "Hindi"],
];

export function SpeedChart({ speed, ollama }: { speed: Speed; ollama: Ollama }) {
  const [unit, setUnit] = useState<"words" | "tokens">("words");
  const crowds = [...new Set(speed.rows.map((r) => r.users))].sort((a, b) => a - b);
  const value = (r: Speed["rows"][number]) => (unit === "words" ? r.words_per_second : r.tokens_per_second);
  const most = Math.max(...speed.rows.map(value));
  return (
    <figure className="speed">
      <div className="choice" role="group" aria-label="Unit">
        {(["words", "tokens"] as const).map((u) => (
          <button key={u} aria-pressed={unit === u} onClick={() => setUnit(u)}>
            {u === "words" ? "Words per second" : "Tokens per second"}
          </button>
        ))}
      </div>
      <ul className="legend">
        {LANGUAGES.map(([l, name]) => (
          <li key={l} className={l}>
            {name}
          </li>
        ))}
      </ul>
      <div className="crowds">
        {crowds.map((users) => (
          <section key={users}>
            <h3>{users === 1 ? "1 user" : `${users} users at once`}</h3>
            {GUESSERS.map(([g, name]) => (
              <div key={g} className="bars">
                <span>{name}</span>
                {LANGUAGES.map(([l, language]) => {
                  const r = speed.rows.find((r) => r.users === users && r.guesser === g && r.language === l);
                  if (!r) return null;
                  const hits = r.guessed ? `, ${r.accepted} of ${r.guessed} guesses right` : "";
                  return (
                    <div key={l} className="bar" tabIndex={0} title={`${language}: ${value(r).toFixed(1)} ${unit} per second${hits}`}>
                      <i className={l} style={{ width: `${(value(r) / most) * 82}%` }} />
                      <b>
                        <span className="sr">{language} </span>
                        {value(r).toFixed(0)}
                      </b>
                    </div>
                  );
                })}
              </div>
            ))}
          </section>
        ))}
      </div>
      <figcaption className="small">
        All users together. For one user, llama.cpp (inside Ollama {ollama.ollama}) writes{" "}
        {ollama.rows.map((r) => `${r.tokens_per_second.toFixed(0)} ${r.language === "en" ? "English" : "Hindi"} tokens a second`).join(" and ")} on the
        same card, with the same model file.
      </figcaption>
    </figure>
  );
}
