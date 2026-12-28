"""Speed of llama.cpp (inside Ollama) on the same model file and prompts, for comparison.

    .venv/Scripts/python checks/ollama.py qwen3:4b     (Ollama must be running, and our engine must not be)
"""
import json
import subprocess
import sys
import time
import urllib.request

model, rows = sys.argv[1], []
prompts = json.load(open("checks/prompts.json", encoding="utf8"))
passages = json.load(open("checks/passages.json", encoding="utf8"))


def ask(text, n):
    body = {"model": model, "prompt": text, "raw": True, "stream": False, "options": {"temperature": 0, "num_predict": n, "num_ctx": 1024}}
    r = urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))


def cool():
    """A hot card runs a fifth slower. The engine's own speed test starts at the same 60 degrees."""
    while int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"])) > 60:
        time.sleep(1)


ask("Hello", 5)
for language in ["en", "hi"]:
    cool()
    wrote = seconds = 0
    for p in prompts[:4]:
        question, start = p[language]
        r = ask(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{start}", 60)
        wrote, seconds = wrote + r["eval_count"], seconds + r["eval_duration"] / 1e9
    # short questions say little about reading speed, so that is taken from a page of text
    cool()
    # A card that has just rested is slow for a moment. Another first word, or Ollama would remember the page.
    ask("Warm " + passages[language], 1)
    r = ask(passages[language], 1)
    reads = r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9)
    rows.append({"language": language, "tokens_per_second": wrote / seconds, "prompt_tokens_per_second": reads, "prompt_tokens": r["prompt_eval_count"]})
    print(rows[-1])
version = json.load(urllib.request.urlopen("http://127.0.0.1:11434/api/version"))["version"]
json.dump({"model": model, "ollama": version, "rows": rows}, open("results/ollama.json", "w"), indent=2)
# give the card's memory back
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode()))
