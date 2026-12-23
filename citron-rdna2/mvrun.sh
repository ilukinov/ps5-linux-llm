#!/bin/bash
# mvrun.sh DIR LABEL [extra args]: start citron from DIR on :8082 (Swift, 128k), run mvbench, stop.
D=$1; L=$2; shift 2
cd ~/$D
kill $(pgrep -f "ruby.*bin/[c]itron") 2>/dev/null; sleep 2
env CITRON_ANY_AMD=1 CITRON_UMA=1 CITRON_ANY_MODEL=1 CITRON_SHARED_CACHE=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 $ENVX \
  ruby bin/citron --listen 0.0.0.0:8082 --model ~/models/Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf \
  --context-size ${CTX:-131072} --cache-ram 512 --cache-sessions 2 --reasoning off --presence-penalty 0 "$@" \
  > /tmp/mv-$L.out 2> /tmp/mv-$L.err < /dev/null &
for i in $(seq 1 200); do curl -sf localhost:8082/v1/models >/dev/null && break; pgrep -f "ruby.*bin/[c]itron" >/dev/null || break; sleep 3; done
{ python3 ~/mvbench.py; echo "gtt $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1) / 1048576 ))MB  free $(free -m | awk '/Mem/{print $7}')MB"; } > /tmp/mvb-$L.txt 2>&1
kill $(pgrep -f "ruby.*bin/[c]itron") 2>/dev/null
echo done >> /tmp/mvb-$L.txt
