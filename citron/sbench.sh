#!/bin/bash
# Start citron server (CTX, EXTRA env), warm up, time the 2.8k and 22.7k prompts, stop. Output to /tmp/sbench.txt.
cd ~/citron
kill $(pgrep -f "ruby.*bin/[c]itron") 2>/dev/null; sleep 2
env CITRON_ANY_AMD=1 CITRON_UMA=1 $ENVX ./bin/citron --listen 0.0.0.0:8082 --model ${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf} --context-size ${CTX:-131072} --cache-ram 1024 --cache-sessions 2 --reasoning off $EXTRA > /tmp/srv.out 2> /tmp/srv.err < /dev/null &
for i in $(seq 1 150); do curl -sf localhost:8082/v1/models >/dev/null && break; sleep 2; done
{
python3 ~/ask.py /tmp/p.txt 8 >/dev/null
python3 ~/ask.py /tmp/p2.txt 8 >/dev/null
python3 ~/ask.py /tmp/p3.txt 8 >/dev/null
echo "2.8k:"; python3 ~/ask.py /tmp/p2b.txt 40
echo "22.7k:"; python3 ~/ask.py /tmp/p3b.txt 100
echo "peak gtt $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1) / 1048576 ))MB"
} > /tmp/sbench.txt 2>&1
kill $(pgrep -f "ruby.*bin/[c]itron") 2>/dev/null
echo done >> /tmp/sbench.txt
