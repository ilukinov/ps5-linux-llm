#!/usr/bin/env python3
"""PS5LM benchmark matching issue #154: prefill at ~N prompt tokens, decode of a fixed reply.

usage: bench.py [host] [ctx sizes...]   e.g. bench.py ps5.local 1000 4000 16000 32000
Reads llama-server's own `timings` from each reply, so the numbers are the server's, not the network's.
"""
import json, random, sys, time, urllib.request

host = sys.argv[1] if len(sys.argv) > 1 else "ps5.local"
sizes = [int(x) for x in sys.argv[2:]] or [1000, 4000, 16000, 32000]
base = f"http://{host}:8081"
WORDS = ("river stone lamp market quiet orbit garden copper signal winter harbor "
         "violet engine paper canyon thread mirror ember").split()


def post(path, body, timeout=3600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def filler(n_tokens, seed):
    # A fresh seed per run, so no prompt prefix is cached from an earlier request.
    rnd = random.Random(seed)
    return " ".join(rnd.choice(WORDS) for _ in range(int(n_tokens * 0.95)))


def run(n_ctx, n_gen=512):
    prompt = (f"[{time.time_ns()}] Here are notes:\n{filler(n_ctx, time.time_ns())}\n\n"
              "Ignore the notes. Write a long, detailed story about a lighthouse keeper.")
    t0 = time.time()
    r = post("/v1/chat/completions", {
        "model": "x", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n_gen, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
    })
    t = r.get("timings") or {}
    return {
        "target": n_ctx, "prompt_n": t.get("prompt_n"), "pp_tps": round(t.get("prompt_per_second", 0), 1),
        "gen_n": t.get("predicted_n"), "tg_tps": round(t.get("predicted_per_second", 0), 1),
        "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
        "wall_s": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    assert filler(100, 1) == filler(100, 1) and filler(100, 1) != filler(100, 2)  # self-check
    print(json.dumps({"host": host}))
    for n in sizes:
        res = run(n)
        print(json.dumps(res), flush=True)
