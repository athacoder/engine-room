//! Mistakes that can be switched on, one at a time, to measure which checks notice them. Each changes a single
//! decision. The list was written before any check had run against it.

macro_rules! bugs {
    ($($name:ident, $id:literal, $group:ident, $text:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Bug { $($name),* }
        impl Bug {
            pub const ALL: &[Bug] = &[$(Bug::$name),*];
            pub fn id(self) -> &'static str { match self { $(Bug::$name => $id),* } }
            pub fn text(self) -> &'static str { match self { $(Bug::$name => $text),* } }
            pub fn group(self) -> &'static str { match self { $(Bug::$name => stringify!($group)),* } }
            pub fn named(id: &str) -> Option<Bug> { Self::ALL.iter().copied().find(|b| b.id() == id) }
        }
    };
}

bugs! {
    LastGuessFree, "last-guess-free", Guessing, "If all other guesses were right, the last one is accepted unchecked";
    KeepsRejected, "keeps-rejected", Guessing, "Rejected guesses stay in the cache, and later tokens stand after them";
    TurnedOff, "turned-off-by-one", Guessing, "In the step after a rejected guess, the token gets the next position's rotation";
    NoiseOfStep, "noise-of-step", Guessing, "All guesses of a step are checked with the random noise of the first one";
    NearlyRight, "nearly-right", Guessing, "A guess is accepted if it scores almost as high as the best token";
    DoubleRelease, "double-release", Memory, "A shared page is given back twice, so it is reused while someone still reads it";
    NoCopy, "no-copy", Memory, "A half-filled shared page is continued in place, not copied";
    NoParent, "no-parent", Memory, "A page is found by its own words, ignoring what came before them";
    EvictionHole, "eviction-hole", Memory, "A request that was pushed out skips one word when it reads its text again";
    EarlyTrim, "early-trim", Memory, "After a rejected guess, one page too many is given back";
    Neighbour, "neighbour", Crowd, "The first word is read from the request next to it";
    NoiseOfClock, "noise-of-clock", Crowd, "Random noise depends on the engine's step number, not on the position";
    SwappedAnswers, "swapped-answers", Crowd, "When a long prompt is still being read, the choices of the last two requests are swapped";
    NotItself, "not-itself", Maths, "A token cannot see itself, only the ones before it";
    WrongBase, "wrong-base", Maths, "Positions use the base of the older Qwen3-4B (1,000,000), not the one in the model file";
    WrongEpsilon, "wrong-epsilon", Maths, "The small number in the norm is 1e-5, not 1e-6";
    WrongScale, "wrong-scale", Maths, "The last block of each 4-bit row uses its neighbour's scale";
    WrongRoot, "wrong-root", Maths, "Attention divides by the root of size/heads, not of the head size in the file";
    ShortSight, "short-sight", Maths, "Only the last 256 words are seen";
    LostNewline, "lost-newline", Prompt, "The line break after the speaker's name is missing";
}
