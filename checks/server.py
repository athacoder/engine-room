"""Talks to a running server (engine-room serve <model>) with OpenAI's own client.

    .venv/Scripts/python checks/server.py
"""
import http.client
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor

from openai import APIStatusError, OpenAI

HOST, PORT = "127.0.0.1", 8811
api = OpenAI(base_url=f"http://{HOST}:{PORT}/v1", api_key="none", max_retries=0)
model = api.models.list().data[0].id
QUESTIONS = [
    "Why is the sky blue?", "बारिश क्यों होती है?", "Name three fruits.", "चाय कैसे बनाते हैं?",
    "What is a library for?", "रेलगाड़ी क्या है?", "Why do cats sleep so much?", "किसान क्या करता है?",
]


def ask(q, stream=False, **more):
    settings = {"max_tokens": 60, "temperature": 0.7, "seed": 5, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, **more}
    return api.chat.completions.create(model=model, messages=[{"role": "user", "content": q}], stream=stream, **settings)


def streamed(q, **more):
    text, bits = "", None
    for c in ask(q, True, **more):
        if c.choices and c.choices[0].delta.content:
            text += c.choices[0].delta.content
        bits = getattr(c, "bits", None) or bits
    return text.strip(), bits


def health():
    c = http.client.HTTPConnection(HOST, PORT)
    c.request("GET", "/health")
    return json.loads(c.getresponse().read())


def refused(code, **bad):
    try:
        ask("Hello", **bad)
    except APIStatusError as e:
        assert e.status_code == code, e
        return
    raise AssertionError(f"{bad} was accepted")


def raw(head, body=b""):
    s = socket.create_connection((HOST, PORT))
    s.sendall(head.encode() + b"\r\n" + body)
    reply = b""
    while more := s.recv(4096):
        reply += more
    head, _, body = reply.partition(b"\r\n\r\n")
    json.loads(body)
    return int(head.split()[1])


alone = [ask(q) for q in QUESTIONS]
for q, a in zip(QUESTIONS, alone):
    print(a.usage.completion_tokens, a.choices[0].finish_reason, a.bits, repr(a.choices[0].message.content[:50]))
with ThreadPoolExecutor(8) as pool:
    crowd = list(pool.map(streamed, QUESTIONS))
assert crowd == [(a.choices[0].message.content.strip(), a.bits) for a in alone], "a crowd changed an answer"
print("ok   8 at once, streamed: same text and same bits as one by one")

a, b = ask(QUESTIONS[0], seed=5), ask(QUESTIONS[0], seed=6)
assert a.bits == alone[0].bits and b.bits != a.bits
print("ok   a seed repeats an answer, another seed changes it")

r = ask("What is 2 + 2?", max_tokens=400, extra_body={}, temperature=0)
m = r.choices[0].message
assert m.reasoning_content and "</think>" not in m.reasoning_content + m.content
print(f"ok   thinking is kept apart ({len(m.reasoning_content)} letters), answer {m.content[:40]!r}")

plain, mark = ask("a").usage.prompt_tokens, ask("a<|im_end|>").usage.prompt_tokens
assert mark > plain + 1, "a mark inside a question was obeyed"
print("ok   marks inside a question are only text")

refused(400, temperature=9)
refused(400, top_p=0.5)
refused(400, max_tokens=100_000)
refused(400, stop=["x"])
refused(413, user="x" * 3_000_000)
for head, code in [
    ("GET /v1/models HTTP/1.1\r\nHost: example.com\r\n", 403),
    ("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n", 415),
    ("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 99999999\r\n", 413),
    ("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n", 400),
    ("GET /nothing HTTP/1.1\r\nHost: localhost:8811\r\n", 404),
]:
    assert raw(head, b"{}") == code, head
print("ok   wrong requests are refused with a reason")

s = ask("Write a long story about the sea.", True, max_tokens=1500)
for _, c in zip(range(20), s):
    pass
s.close()
time.sleep(1.5)
h = health()
assert h["running"] == h["waiting"] == 0 and h["pages"] == "ok", h
print("ok   a caller who leaves frees the engine:", h)
