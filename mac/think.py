"""Thinking-length + correctness test. Usage: python3 -I think.py LABEL EFFORT [SEEDS]
Each task asks for one Python function; the reply's last ```python block is run against hidden asserts.
Appends one JSON line per (task, seed) to logs/think.jsonl."""
import json, sys, time, urllib.request, os, re, subprocess, tempfile
label, effort = sys.argv[1], sys.argv[2]
seeds = range(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
here = os.path.dirname(os.path.abspath(__file__))
TASKS = {
 "intervals": ("Write a Python function `merge_intervals(iv)` that takes a list of [start, end] integer pairs (possibly unsorted, possibly touching like [1,2],[2,3]) and returns the merged, sorted list of disjoint intervals; touching intervals merge.",
   "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,2],[2,3]])==[[1,3]]\nassert merge_intervals([])==[]\nassert merge_intervals([[5,7],[1,2]])==[[1,2],[5,7]]"),
 "lru": ("Write a Python class `LRU(capacity)` with methods `get(key)` returning the value or -1, and `put(key, value)`; evict the least recently used key when over capacity. Both O(1).",
   "c=LRU(2);c.put(1,1);c.put(2,2);assert c.get(1)==1;c.put(3,3);assert c.get(2)==-1;c.put(4,4);assert c.get(1)==-1;assert c.get(3)==3;assert c.get(4)==4\nc=LRU(1);c.put(1,1);c.put(1,5);assert c.get(1)==5"),
 "calc": ("Write a Python function `calc(s)` that evaluates an arithmetic expression string with non-negative integers, + - * /, parentheses, unary minus and spaces. `/` is integer division truncating toward zero. Do not use eval.",
   "assert calc('1 + 2*3')==7\nassert calc('(1+2)*3')==9\nassert calc('7/-2')==-3\nassert calc('-(2+3)*2')==-10\nassert calc(' 14 - 3 / 2 ')==13\nassert calc('2*(3+(4-1))/4')==3"),
 "wordwrap": ("Write a Python function `wrap(text, width)` that greedily word-wraps text into a list of lines of at most `width` characters, splitting on whitespace; a single word longer than width is split into width-sized chunks.",
   "assert wrap('the quick brown fox',10)==['the quick','brown fox']\nassert wrap('abcdefghij',4)==['abcd','efgh','ij']\nassert wrap('',5)==[]\nassert wrap('a  b',3)==['a b']"),
}
def score(blocks, tests):
    """Pass if the joined blocks, or any single block, define code that passes the asserts (models often add demo/output blocks)."""
    err = "no code block"
    for code in (["\n".join(blocks)] if blocks else []) + blocks[::-1]:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code + "\n")
        # run_name != "__main__" skips the model's own demo block; tests run in the module's namespace
        runner = "import runpy,sys; g = runpy.run_path(sys.argv[1], run_name='solution'); exec(sys.argv[2], g)"
        try:
            pr = subprocess.run([sys.executable, "-I", "-c", runner, f.name, tests], capture_output=True, text=True, timeout=20)
            if pr.returncode == 0: return True, ""
            err = (pr.stderr.strip().splitlines() or ["?"])[-1][:160]
        except subprocess.TimeoutExpired: err = "timeout"
        finally: os.unlink(f.name)
    return False, err
def run(task, seed):
    q, tests = TASKS[task]
    body = {"messages": [{"role": "user", "content": q + " Reply with the code in a ```python block."}], "max_tokens": 24000,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort}}
    if os.environ.get("THINK_URL"):  # Citron reads the effort from the top level, not from chat_template_kwargs
        body["reasoning_effort"] = effort
    url = os.environ.get("THINK_URL", "http://ps5.local:8081") + "/v1/chat/completions"
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); d = json.load(urllib.request.urlopen(req, timeout=3600)); wall = time.time() - t0
    m = d["choices"][0]["message"]; content = m.get("content") or ""; reasoning = m.get("reasoning_content") or ""
    blocks = re.findall(r"```python\n(.*?)```", content, re.S)
    os.makedirs(os.path.join(here, "..", "logs", "think-content"), exist_ok=True)
    open(os.path.join(here, "..", "logs", "think-content", f"{label}-{task}-{seed}.md"), "w").write(content)
    ok, err = score(blocks, tests)
    t = d["timings"]
    return {"label": label, "effort": effort, "task": task, "seed": seed, "pass": ok, "err": err, "completion_tokens": d["usage"]["completion_tokens"],
            "reasoning_chars": len(reasoning), "tg_tps": round(t["predicted_per_second"], 1), "wall_s": round(wall, 1)}
for seed in seeds:
    for task in os.environ.get("TASKS", ",".join(TASKS)).split(","):
        r = run(task, seed); print(json.dumps(r)); sys.stdout.flush()
        open(os.path.join(here, "..", "logs", "think.jsonl"), "a").write(json.dumps(r) + "\n")
