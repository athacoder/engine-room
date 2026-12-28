import { useEffect, useState } from "react";
import { type All, type Language, load } from "./data";
import { CHECKS, Matrix } from "./Matrix";
import { Replay } from "./Replay";
import { SpeedChart } from "./SpeedChart";

const HOW = [
  ["Every sum has one order", "Adding rounded numbers in another order gives another result. Each kernel here adds in a fixed order, however many words it works on."],
  ["Memory is always read back", "Fresh numbers are more exact than stored ones. So even a word that was just computed is read from memory, as it will be later."],
  ["Chance belongs to a place", "The random number for a word depends on the seed and on its place in the answer. Not on the step, and not on who else is there."],
  ["A guess is only a hint", "The large model scores every guess and picks its own word. A wrong guess costs time. It cannot change the answer."],
] as const;

export function App() {
  const [all, setAll] = useState<All | string | null>(null);
  useEffect(() => {
    load().then(setAll, (e: Error) => setAll(e.message));
  }, []);
  if (typeof all === "string") return <p className="note">The recording did not load ({all}). Reload the page to try again.</p>;
  if (!all) return <p className="note">Loading the recording…</p>;
  const { replay, study, speed, ollama, noise16, noise32 } = all;
  const planted = Object.entries(study).filter(([id]) => id !== "correct");
  const noticed = (...checks: string[]) => planted.filter(([, b]) => checks.some((c) => b.checks[c]?.noticed)).length;
  const missed = planted.length - noticed(...CHECKS.map(([id]) => id));
  const crowd = Math.max(...speed.rows.map((r) => r.users));
  const gain = (users: number, language: Language) => {
    const at = (g: string) => speed.rows.find((r) => r.users === users && r.language === language && r.guesser === g)!.tokens_per_second;
    const change = Math.round((at("small") / at("none") - 1) * 100);
    return `${Math.abs(change)}% ${change < 0 ? "slower" : "faster"}`;
  };
  return (
    <>
      <header>
        <p className="name">Engine Room</p>
        <h1>Same answer, to the last bit, alone or in a crowd</h1>
        <p className="lead">
          A language model that serves many people at once can answer you differently depending on who else is asking. Engineers
          put that down to rounding. Real mistakes hide behind the same excuse. This engine leaves no room for it: if a single bit
          changes, something is broken.
        </p>
      </header>
      <main>
        <section className="first" aria-labelledby="replay">
          <h2 id="replay">{replay.requests.length} people, one laptop, too little memory</h2>
          <p>
            A recording of the engine serving a model with 4 billion numbers on a graphics card with 6 GB. A small model guesses the
            next words, the large one checks them. When memory runs out, the last to arrive is pushed out and starts reading again.
            Still, every answer matches the one it gets alone.
          </p>
          <Replay data={replay} />
        </section>

        <section aria-labelledby="study">
          <h2 id="study">Which checks notice a broken engine?</h2>
          <p>
            I planted {planted.length} mistakes, one at a time, and ran {CHECKS.length} checks on each. The usual way, comparing text and
            allowing for rounding, noticed {noticed("same_text_loose")}. Comparing bits in random crowds noticed {noticed("random")}.
          </p>
          <p>
            Bits are not enough. An engine that is wrong in the same way every time agrees with itself. The average surprise and the numbers
            between layers find those, and the three together noticed {noticed("random", "surprise", "layers")}. The other {missed} got past
            everything. One of those does harm only when two people ask the same question and the second asks again. No check did that, so it
            now has a test of its own.
          </p>
          <Matrix study={study} />
        </section>

        <section aria-labelledby="noise">
          <h2 id="noise">How loud is rounding?</h2>
          <p>
            Common servers round every result to 16 bits. I built my engine that way too, and asked {noise16.answers} questions, alone and in
            a crowd. {noise16.other_text} answers came out in other words. Each time, the two best words stood level or one rounding
            step apart. A test that compares text must let such differences pass, and a real mistake can pass with them.
          </p>
          <p>
            With 32-bit results every answer had other bits, but {noise32.other_text === 0 ? "none" : noise32.other_text} had other words. With
            sums in a fixed order, no bit changed at all.
          </p>
        </section>

        <section aria-labelledby="speed">
          <h2 id="speed">What guessing ahead buys</h2>
          <p>
            Hindi takes more tokens per word than English here, so its readers wait longer for each word. Guessing wins a little of that back
            for a single reader: Hindi gets {gain(1, "hi")}, English {gain(1, "en")}. With {crowd} at once the card is already busy, and the
            small model takes time away from the large one: {gain(crowd, "hi")} and {gain(crowd, "en")}. Every bar below wrote the same bits.
          </p>
          <SpeedChart speed={speed} ollama={ollama} />
        </section>

        <section aria-labelledby="how">
          <h2 id="how">How the bits stay the same</h2>
          <dl className="how">
            {HOW.map(([title, why]) => (
              <div key={title}>
                <dt>{title}</dt>
                <dd>{why}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section aria-labelledby="limits">
          <h2 id="limits">What this does not show</h2>
          <ul className="limits">
            <li>I chose the mistakes. The table shows what each check can notice, not how common such mistakes are.</li>
            <li>
              After the first full run I changed two rules. One odd or changed answer had counted as an alarm, which also happens by chance. And
              the random crowds, an older test of mine, joined the table.
            </li>
            <li>These are tests, not proofs. Same bits on every run I made does not mean same bits always.</li>
            <li>Same bits on one card. Another kind of card was not tried.</li>
            <li>The same answer is not a right answer. The model still gets things wrong.</li>
            <li>For everyday use, llama.cpp is the better choice. It reads long questions many times faster and runs far more models.</li>
          </ul>
        </section>
      </main>
    </>
  );
}
