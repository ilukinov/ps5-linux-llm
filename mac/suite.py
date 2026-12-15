"""Coding-oriented benchmark suite for the PS5 server. Usage: python3 -I suite.py LABEL [HOST]
gen: write new code (no repetition to exploit); edit: return a file with a small change (ngram-friendly);
long: 32k-token prompt then 256 tokens. Appends one JSON line per test to logs/suite.jsonl."""
import json, sys, time, urllib.request, random, os
label = sys.argv[1]; host = sys.argv[2] if len(sys.argv) > 2 else "ps5.local"
here = os.path.dirname(os.path.abspath(__file__))
def chat(content, max_tokens):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    req = urllib.request.Request(f"http://{host}:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); d = json.load(urllib.request.urlopen(req, timeout=1800)); w = time.time() - t0
    t = d["timings"]
    return {"prompt_n": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1), "gen_n": t["predicted_n"],
            "tg_tps": round(t["predicted_per_second"], 1), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"), "wall_s": round(w, 1)}
src = open(os.path.join(here, "bench.py")).read() + "\n" + open(os.path.join(here, "serve_pkg.py")).read()
rnd = random.Random(7); words = "alpha beta gamma delta kernel buffer vector queue thread socket parser token cache layer".split()
filler = " ".join(rnd.choice(words) for _ in range(26000))
tests = {
  "gen": ("Write a complete, well-commented Python module implementing a thread-safe LRU cache with TTL expiry, plus pytest unit tests.", 768),
  "edit": ("Return this code in full, unchanged except rename the function `post` to `http_post` everywhere. Output only the code.\n\n```python\n" + src + "\n```", 1500),
  "long": ("Here are notes:\n" + filler + "\n\nNow write a Python function that merges two sorted lists, with a docstring.", 256),
}
only = os.environ.get("ONLY", "gen,edit,long").split(",")
for name in only:
    r = chat(*tests[name]); r = {"label": label, "test": name, **r}
    print(json.dumps(r)); sys.stdout.flush()
    open(os.path.join(here, "..", "logs", "suite.jsonl"), "a").write(json.dumps(r) + "\n")
