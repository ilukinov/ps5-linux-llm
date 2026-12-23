# Same requests against any OpenAI-style server on :8082; prints prompt/decode speed per test.
import json, time, urllib.request, glob, sys
U = "http://localhost:8082/v1"
mid = json.load(urllib.request.urlopen(U + "/models"))["data"][0]["id"]
src = "".join(open(f).read() for f in sorted(glob.glob("/usr/lib/python3.14/[a-h]*.py")))
edit_file = open("/home/ps5/citron/lib/citron/ngram.rb").read()
def ask(name, text, n, effort="off"):
    body = {"model": mid, "messages": [{"role": "user", "content": text}], "max_tokens": n,
            "temperature": 0, "reasoning_effort": effort}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"})))
    tm = r.get("timings", {})
    print(f"{name:10s} {time.time()-t:6.1f}s  prompt {tm.get('prompt_n')} @ {tm.get('prompt_per_second',0):5.0f} tok/s"
          f"  decode {tm.get('predicted_n')} @ {tm.get('predicted_per_second',0):5.1f} tok/s", flush=True)
    return r["choices"][0]["message"]["content"]
ask("warmup", "Say hi.", 8)
ask("warmup2", src[:12000] + "\nWhat language is this?", 8)
ask("new-code", "Write a Python LRU cache class with get/put and unit tests.", 400)
ask("edit", edit_file + "\n\nReturn this whole file unchanged except rename the class to PromptLookup. Code only.", 900)
ask("ctx-3k", src[:11000] + "\n\nSummarize what this code does in five sentences.", 150)
ask("ctx-22k", src[:85000] + "\n\nSummarize what this code does in five sentences.", 150)
ask("ctx-22k-b", src[2000:87000] + "\n\nList the main classes in this code.", 150)
