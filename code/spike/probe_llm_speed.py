"""Phase 0 probe: LLM answer speed on an OpenAI-style endpoint (llama.cpp server).

Streams a short Dutch classroom question with thinking disabled and reports time to first
answer token, total time and generation speed. Runs a few rounds.

Usage: uv run python probe_llm_speed.py [base_url] [model] [rounds]
"""

import json
import sys
import time

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://172.16.41.11:11438"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3.8:27b"
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3

SYSTEM = ("Je bent een vriendelijke klasassistent in een Vlaamse IT-les. Antwoord in kort, natuurlijk "
          "Vlaams Nederlands, zonder markdown. Vertaal technische termen zoals React, Vue en Proxmox niet "
          "en zet elke Engelse term tussen <en> en </en>.")
QUESTIONS = ["Wat is het verschil tussen React en Vue, in twee zinnen?",
             "Waarvoor gebruik je Proxmox in een klein netwerk?",
             "Wat doet een pull request?"]

for i in range(ROUNDS):
    body = {"model": MODEL, "stream": True, "temperature": 0.6, "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}]}
    t0 = time.time()
    first = None
    reasoning_chars = 0
    text = ""
    timings = {}
    with requests.post(f"{BASE}/v1/chat/completions", json=body, stream=True, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            timings = d.get("timings", timings)
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                reasoning_chars += len(delta.get("reasoning_content") or "")
                c = delta.get("content") or ""
                if c and first is None:
                    first = time.time() - t0
                text += c
    total = time.time() - t0
    print(json.dumps({
        "round": i + 1,
        "question": QUESTIONS[i % len(QUESTIONS)],
        "answer": text.strip(),
        "first_token_s": first and round(first, 2),
        "total_s": round(total, 2),
        "prompt_ms": timings.get("prompt_ms") and round(timings["prompt_ms"]),
        "gen_tok_per_s": timings.get("predicted_per_second") and round(timings["predicted_per_second"], 1),
        "tokens": timings.get("predicted_n"),
        "reasoning_chars": reasoning_chars,
    }, ensure_ascii=False), flush=True)
