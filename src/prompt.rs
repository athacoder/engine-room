//! The text around a question that Qwen3 was trained to answer.

use crate::bugs::Bug;

/// `thought` replaces the model's own thinking, and `start` is the beginning of its answer. This version of
/// Qwen3 thinks in English whatever the question's language; a start in Hindi keeps the answer in Hindi.
pub fn chat(question: &str, thought: &str, start: &str, bug: Option<Bug>) -> String {
    let line = if bug == Some(Bug::LostNewline) { "" } else { "\n" };
    format!(
        "<|im_start|>user{line}{question}<|im_end|>\n<|im_start|>assistant{line}<think>\n{thought}\n</think>\n\n{start}"
    )
}

pub fn thought(language: &str) -> &'static str {
    match language {
        "hi" => "उपयोगकर्ता ने हिंदी में पूछा है। मैं सीधे हिंदी में उत्तर दूँगा।",
        _ => "The user asked in English. I will answer directly in English.",
    }
}
