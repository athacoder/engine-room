# Engine Room

A language model engine in Rust and CUDA. It serves eight people at once on a laptop's 6 GB graphics card,
and each of them gets exactly the answer they would get alone, down to the last bit.

I planted 20 mistakes in it, one at a time. The usual test, comparing text and allowing for rounding, noticed 7.
Comparing bits in random crowds noticed 12. It takes two more checks to get to 18, and 2 mistakes got past everything
I had.

The question I wanted to answer: a model that serves many people at once can answer differently depending on
who else is asking. Engineers put that down to rounding and allow for it in their tests. Which real mistakes
pass as rounding?

| Check | Noticed, of 20 |
|---|---|
| Answers look sensible | 1 |
| Statistics of random answers, with guessing against without | 1 |
| Score on a quiz of 100 questions | 5 |
| Average surprise on two fixed texts | 5 |
| Numbers between layers, against Hugging Face's code | 5 |
| Same text alone and in a crowd, on an engine that rounds as usual | 7 |
| Same text, on this engine | 8 |
| Same bits, on this engine | 10 |
| Same bits, random crowds on a tiny model with random weights | 12 |

The correct engine raised no alarm in any of them.

**What hides behind rounding.** One mistake accepts a guess that scores almost as high as the best word. On the
usual engine it changes 1 answer in 32 more than usual, and rounding alone already changes 6 in 32. Without
rounding noise, it stands out at once.

**What the bits miss.** Six mistakes are in the maths, such as a wrong constant. They are wrong in the same way
alone and in a crowd, so the bits agree. Average surprise and the numbers between layers notice all six. With the
random crowds, those three checks reach 18 of 20.

**What nobody noticed.** One is a missing line break in the prompt, which this model hardly minds. The other is
serious: a page of the cache is found by its own words, whatever came before them. It does harm only when two
people ask the same question and the second asks again, and none of my checks did that. It now has its own test,
`a_page_belongs_to_what_came_before_it`.

**What I changed after the first run.** At first, one more odd or changed answer counted as an alarm. That also
happens by chance, so these checks now use the rule that the quiz had from the start: clearly more answers worse
than better, by two standard deviations. I ran the usual comparison again with 32 answers in place of 12. I also added
the random crowds, a test I had already, because two mistakes in the page records had never done harm in the big run.

I chose the mistakes myself. So this says what each check can notice, not how common such mistakes are.

## Try it

You need Windows, an NVIDIA card, Rust, and [Ollama](https://ollama.com) with `qwen3:4b`. Ollama brings both
the model file and NVIDIA's compiler library, so there is no CUDA toolkit to install. I used Rust 1.101 and
an RTX 3050 with 6 GB.

    cargo build --release
    target/release/engine-room serve qwen3:4b            # an OpenAI-style server on 127.0.0.1:8811
    target/release/engine-room speed qwen3:4b 60 none    # speed, and whether all bits are the same
    target/release/engine-room study qwen3:4b no-parent  # one planted mistake through all checks

Guessing ahead with a small model also needs `Qwen3-0.6B-Q8_0.gguf` from
[Qwen's page](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), in `models/qwen3-0.6b/`.

The page replays a recorded run, because a browser cannot use CUDA:

    cd web && npm install && npm run data && npm run dev

## How the bits stay the same

- **Every sum has one order.** Adding rounded numbers in another order gives another result. Each kernel (a
  function on the graphics card) adds in a fixed order, however many tokens it works on.
- **Memory is always read back.** The cache keeps numbers in 16 bits. A number that was just computed is more
  exact, so even that one is read from the cache, as it will be later.
- **Chance belongs to a place.** The random number for a token depends on the seed and on the token's place in
  the answer. Not on the step, and not on who else is there.
- **A guess is only a hint.** The large model scores every guess and picks its own token. A wrong guess costs
  time. It cannot change the answer.

The cache is cut into pages of 16 tokens. People whose texts begin alike share pages. When memory runs out, the
last to arrive gives up its pages and reads its text again later, and still ends with the same bits.

## How I know that it is right

Same bits do not mean right bits. An engine that is always wrong in the same way agrees with itself. So there
are two kinds of checks.

| Check | Result |
|---|---|
| Every tensor against the official `gguf` package | all equal |
| Tokenizer against Hugging Face's, real texts and random mixtures | all equal |
| Numbers between layers, against Hugging Face's Qwen3 in PyTorch | worst layer has 1.16 times Hugging Face's own rounding error; same best token everywhere |
| Random crowds on a tiny model: sharing, eviction, right and wrong guesses | same bits as reading everything from scratch |
| The server with OpenAI's own client, eight at once | same text and same bits as one by one |
| Speed test, 18 cases: two languages, 1, 4 and 8 users, three ways to guess, 200 tokens each | same bits in all |

    cargo test --release
    python -m venv .venv && .venv/Scripts/pip install openai gguf tokenizers torch transformers
    .venv/Scripts/python checks/server.py      # with the server running

## How loud is rounding?

[vLLM](https://docs.vllm.ai/en/latest/configuration/engine_args.html) runs a model in the format it was
published in, which for this one is 16-bit bf16. I can build my engine that way too: results rounded to bf16,
and a crowd added up in another order than a lone token. Then I asked 32 questions, alone and in a crowd, 128
tokens each.

| | Bits differ | Text differs |
|---|---|---|
| Results rounded to 16 bits | 32 of 32 | 10 of 32 |
| Results in 32 bits, crowd still added in another order | 32 of 32 | 0 of 32 |
| This engine | 0 of 32 | 0 of 32 |

In all ten, the two best words stood level or one 16-bit step apart where the answers part.

## Speed

Tokens per second while writing, 200 tokens each, on a cool card. llama.cpp is the one inside Ollama 0.40.22, with the same
model file.

| | 1 user | 4 users | 8 users |
|---|---|---|---|
| English, no guessing | 48 | 139 | 199 |
| English, guesses looked up in the text so far | 48 | 133 | 185 |
| English, guesses by the small model | 52 | 102 | 115 |
| English, llama.cpp | 56 | not measured | not measured |
| Hindi, no guessing | 47 | 134 | 189 |
| Hindi, guesses looked up in the text so far | 58 | 136 | 168 |
| Hindi, guesses by the small model | 53 | 106 | 112 |
| Hindi, llama.cpp | 56 | not measured | not measured |

Alone, my engine writes at about five sixths of llama.cpp's speed. Guessing helps a lone reader: the small model by 9%
in English and 13% in Hindi, looking up by 23% in Hindi. With eight users the card is already busy, and the small
model makes everybody about 42% slower.

Hindi stays slow for its readers. It takes 3.5 times as many tokens per word here, so 41 words a second become 12.
Guessing wins back only a little of that.

Reading is the weak spot. A page of 423 tokens goes in at 270 tokens a second. llama.cpp does 2,421, nine times as many.

## A driver bug on the way

Starting an empty kernel costs 27 to 45 microseconds here, and one step of the large model needs hundreds. So
the engine records the whole list once and replays it: 430 kernels in 0.8 ms. With `cuStreamBeginCapture` in its global mode, the driver crashed the whole program when another thread used CUDA
at the same moment, in 3 of 3 stress runs. In thread-local mode it did not, in 3 of 3 (about 27,000
recordings). `tests/recording.rs` guards that. Seen on driver 617.71, Windows 11.

## Limits

- These are tests, not proofs. Same bits on every run I made does not mean same bits always.
- One card. Another kind of card may round some functions differently, and I had no other to try.
- It reads long prompts far slower than llama.cpp, see above. For everyday use, take llama.cpp.
- Only Qwen3 models, in the three packed formats that these two files use. Up to 2,048 tokens per person in the server.
- Of the usual sampling settings, only temperature, min-p and seed. Others are refused, not ignored.
- `qwen3:4b` in Ollama is a model that always thinks. With thinking switched off it often thinks in its answer.
- Accents on characters that joined Unicode after version 3.2 may be handled differently than by Hugging Face.
  I left those out of the comparison.

## Earlier work

- [Defeating nondeterminism in LLM inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
  (Thinking Machines, 2025): why a crowd changes answers, and kernels that prevent it.
- [vLLM's batch invariance](https://docs.vllm.ai/en/latest/usage/batch_invariance.html): the same promise in a
  real server, in beta. Its page does not say whether guessing ahead is covered.
- [Vosti](https://arxiv.org/abs/2609.38981): a proof of same bits across batching and cache reuse. It says that
  it does not prove the answers right.
- [Batch speculative decoding](https://arxiv.org/abs/2510.22876): finds wrong text in two published
  implementations, and puts the rest of the differences down to rounding. That remark started this project.
- [Where greedy evaluation noise comes from](https://arxiv.org/abs/2612.01085): how much answers vary in vLLM.
- [Ekka](https://arxiv.org/abs/2606.04594) and [a study of 929 bugs](https://arxiv.org/abs/2506.09713) in
  inference engines: more than a third of the bugs do not crash.

I found no work that plants mistakes in an engine and counts which checks notice them. I searched twice, in
December 2026.
