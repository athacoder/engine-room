"""Same tokens as Hugging Face's tokenizer? Real text, then random mixtures meant to break the rules."""
import json, pathlib, random, subprocess, sys, unicodedata
from tokenizers import Tokenizer

cache = pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots"
hf = Tokenizer.from_file(str(next(cache.glob("*/tokenizer.json"))))
# Qwen3 has the tokens of Qwen2.5 and four more
hf.add_tokens(["<tool_response>", "</tool_response>", "<think>", "</think>"])
assert hf.token_to_id("</think>") == 151668
rng = random.Random(7)
texts = [
    "", " ", "\n", "Hello world", "it's we'RE I'LL don'T", "x  y   z    ", "a\r\n\r\n  b\n \n c", "12345 3.14 १२३ ٣٤", "\t\tif x:\n\t\t\treturn None\n\n",
    "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है।", "क़ख़ग़ ज़ड़ढ़ फ़य़ क़", "தமிழ் తెలుగు ಕನ್ನಡ বাংলা मराठी",
    "👩‍👩‍👧‍👦 🇮🇳 🏳️‍🌈 é e\u0301 Å ﬁ ½ ①", "中文字符，标点。日本語テスト 한국어", "<|im_start|>user\nनमस्ते<|im_end|>\n<|im_start|>assistant\n<|im_end|><|endoftext|>",
    "<|im_start|", "<think>\n\n</think>\n\nनमस्ते", "<tool_response> x </tool_response>", "a\u00a0b\u2003 c\u200bd\u2028e\u0085f", "ſ'ſ 'S 'Ll K", "\u0000\u0001\x7f", "Ⅷ ⅷ ª º ʰ ⓐ",
]
for p in list(pathlib.Path("src").glob("*.rs")) + list(pathlib.Path("kernels").glob("*.cu")) + list(pathlib.Path("..").glob("*/README.md")):
    texts.append(p.read_text(encoding="utf8"))
bits = [" ", "  ", "\n", "\r\n", "\t", "'s", "'LL", "a", "Z", "é", "e\u0301", "7", "९", "क", "़", "ि", "्", "।", "ॐ", "த", "ு", "中", "。", "!", "...", "_", "👍", "\u200d", "\u00a0", "\u3000", "\u2028", "<|im_end|>", "ß", "İ", "ǅ", "ʼn", "\ufeff"]
texts += ["".join(rng.choices(bits, k=rng.randint(1, 30))) for _ in range(6000)]
# Hugging Face's rules for joining accents come from an older Unicode than ours, so only characters both know
points = [c for c in range(0x3000) if unicodedata.ucd_3_2_0.category(chr(c)) != "Cn"] + list(range(0x1F300, 0x1F700))
texts += ["".join(chr(c) for c in rng.choices(points, k=rng.randint(1, 20))) for _ in range(4000)]

out = subprocess.run([str(pathlib.Path("target/release/engine-room.exe").resolve()), "tokens", sys.argv[1]], input=json.dumps(texts), capture_output=True, text=True, encoding="utf8", check=True).stdout
bad = 0
for text, (ids, back) in zip(texts, json.loads(out), strict=True):
    want = hf.encode(text, add_special_tokens=False).ids
    if ids != want or back != hf.decode(want, skip_special_tokens=False):
        bad += 1
        if bad < 6:
            print("differs:", ascii(text[:60]), ids[:20], want[:20])
print(f"{len(texts)} texts, {bad} different")
sys.exit(bad > 0)
