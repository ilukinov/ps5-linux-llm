#!/bin/bash
# usage: citron-run.sh CTX BATCH PROMPT OUTPREFIX   (MODEL= to override)
cd ~/citron || exit 9
(while sleep 3; do echo "$(free -m | awk '/Mem/{print $3}') $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used | head -1) / 1048576 ))"; done) > $4.mem &
M=$!
CITRON_ANY_AMD=1 CITRON_UMA=1 /usr/bin/timeout 1200 ./bin/citron --model ${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf} --context-size $1 --reasoning off --max-output-tokens 200 --temperature 0 --prefill-batch $2 < $3 > $4.out 2> $4.err
echo "rc=$?" >> $4.err
kill $M
