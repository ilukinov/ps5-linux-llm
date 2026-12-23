#!/bin/bash
# Start the fork as production would run it (port 8082), check cache pinning, an image, a tool call, sampled speed and memory.
cd ~/citron-mv
kill $(pgrep -f "ruby.*bin/[c]itron") 2>/dev/null; sleep 2
env CITRON_ANY_AMD=1 CITRON_UMA=1 CITRON_SHARED_CACHE=1 CITRON_PREFETCH=0 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 $ENVX \
  ruby bin/citron --listen 0.0.0.0:8082 --model ~/models/Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf \
  --context-size ${CTX:-131072} --cache-ram 512 --cache-sessions 4 --reasoning high --presence-penalty 0 --model-id qwen4-35b-a3b \
  --draft ~/models/Qwen4-35B-A3B-DFlash2-Q8_0-head.gguf $EXTRA > /tmp/fc.out 2> /tmp/fc.err < /dev/null &
for i in $(seq 1 200); do curl -sf localhost:8082/v1/models >/dev/null && break; pgrep -f "ruby.*bin/[c]itron" >/dev/null || break; sleep 3; done
mem() { echo "  gtt $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1) / 1048576 ))MB  free $(free -m | awk '/Mem/{print $7}')MB"; }
mem
sed 's#8081#8082#' /tmp/cachecheck.py > /tmp/cc2.py; python3 /tmp/cc2.py; mem
python3 - <<'PY'
import json, urllib.request, base64, glob, time
U="http://localhost:8082/v1/chat/completions"
def ask(b):
    b.setdefault("model","qwen4-35b-a3b"); t=time.time()
    try: r=json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(b).encode(),{"Content-Type":"application/json"})))
    except urllib.error.HTTPError as e: return "HTTP %d %s" % (e.code, e.read()[:200])
    m=r["choices"][0]["message"]; tm=r.get("timings",{})
    return "%.1fs decode %s @ %.0f tok/s | %s" % (time.time()-t, tm.get("predicted_n"), tm.get("predicted_per_second",0), (str(m.get("tool_calls") or m.get("content")))[:160].replace("\n"," "))
png=sorted(glob.glob("/home/ps5/**/*.png", recursive=True))[0]
img=base64.b64encode(open(png,"rb").read()).decode()
print("image :", ask({"messages":[{"role":"user","content":[{"type":"text","text":"Describe this image in one sentence."},{"type":"image_url","image_url":{"url":"data:image/png;base64,"+img}}]}],"max_tokens":200,"reasoning_effort":"off"}))
tools=[{"type":"function","function":{"name":"bash","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
print("tool  :", ask({"messages":[{"role":"user","content":"List the files in /tmp using the bash tool."}],"tools":tools,"max_tokens":800,"temperature":1.0,"top_p":0.95,"top_k":20}))
print("code  :", ask({"messages":[{"role":"user","content":"Write a Python LRU cache class with get/put and unit tests."}],"max_tokens":600,"temperature":1.0,"top_p":0.95,"top_k":20,"reasoning_effort":"off"}))
PY
mem
