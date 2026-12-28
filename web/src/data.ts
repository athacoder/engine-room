export type Language = "en" | "hi";

export interface Replay {
  model: string;
  card: string;
  pages: number;
  requests: {
    language: Language;
    question: string;
    start: string;
    heat: number;
    prompt_tokens: number;
    tokens: number;
    same_bits: boolean;
  }[];
  steps: Step[];
  counts: { steps: number; guessed: number; accepted: number; evicted: number; shared: number };
}

export interface Step {
  ms: number;
  /** What each request did: `said` begins with the `right` guesses, and ends with the main model's own word. */
  did: { r: number; fed: number; said: string[]; wrong: string[]; right: number }[];
  held: [number, number[]][];
  kept: number[];
  waiting: number;
}

export interface Finding {
  noticed: boolean;
  crash?: string;
  [figure: string]: unknown;
}

export type Study = Record<string, { group: string; text: string; checks: Record<string, Finding> }>;

export interface Speed {
  rows: {
    language: Language;
    users: number;
    guesser: "none" | "lookup" | "small";
    tokens_per_second: number;
    words_per_second: number;
    prompt_tokens_per_second: number;
    guessed: number;
    accepted: number;
    same_bits: boolean;
  }[];
}

export interface Ollama {
  ollama: string;
  rows: { language: Language; tokens_per_second: number; prompt_tokens_per_second: number }[];
}

/** How often a crowd changes an answer on an engine that rounds in the usual way. */
export interface Noise {
  answers: number;
  tokens_each: number;
  other_text: number;
  other_bits: number;
  lead_where_they_part: number[];
}

export interface All {
  replay: Replay;
  study: Study;
  speed: Speed;
  ollama: Ollama;
  noise16: Noise;
  noise32: Noise;
}

export async function load(): Promise<All> {
  const get = async (name: string) => {
    const r = await fetch(`./${name}.json`);
    if (!r.ok) throw new Error(`${name}.json: ${r.status}`);
    return r.json();
  };
  const [replay, study, speed, ollama, noise16, noise32] = await Promise.all(
    ["replay", "study", "speed", "ollama", "noise16", "noise32"].map(get),
  );
  return { replay, study, speed, ollama, noise16, noise32 };
}
