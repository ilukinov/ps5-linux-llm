#!/bin/sh
# Qwen4-35B-A3B server for PS5 Linux (llama.cpp Vulkan). Settings come from ~/llama.env (see ~/profiles).
#   CTX context, CTK/CTV KV cache types, UB batch, PLE engram table file, SAMPLING defaults, EXTRA flags
cd /home/ps5
M=/home/ps5/models
PLE_ARG=""
[ -n "${PLE:-}" ] && [ -f "$M/$PLE" ] && PLE_ARG="--ple $M/$PLE"
if [ "${ENGINE:-}" = citron-rdna2 ]; then
  # Citron RDNA2 fork (MakerViking/citron rdna2-6900xt, ~/citron-mv branch ps5): faster prompt reading, DFlash2
  # drafting with prompt lookup. CITRON_PREFETCH=0: its weight prefetch targets the 6900 XT's Infinity Cache and
  # costs ~5% decode here. Image encoders load only for an encode (CPU, capped at 1024 tokens).
  (until curl -sf localhost:8081/health >/dev/null; do sleep 2; done
   curl -sf -o /dev/null -H "Content-Type: application/json" localhost:8081/v1/chat/completions \
     -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4,"reasoning_effort":"off"}') &
  cd /home/ps5/citron-mv
  CITRON_ANY_AMD=1 CITRON_UMA=1 CITRON_SHARED_CACHE=1 CITRON_PREFETCH=0 CITRON_VISION_LAZY=1 CITRON_VISION_GPU=0 \
  CITRON_IMAGE_MAX_TOKENS=${IMAGE_MAX_TOKENS:-1024} MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 exec ruby bin/citron --listen 0.0.0.0:8081 \
    --model $M/${MODEL:-Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf} --context-size ${CTX:-114688} --model-id qwen4-35b-a3b \
    --cache-ram ${CACHE_MIB:-512} --cache-sessions ${SESSIONS:-4} --reasoning ${REASONING:-high} --presence-penalty ${PRESENCE:-0} \
    ${DRAFT:+--draft $M/$DRAFT} ${MMPROJ:+--mmproj $M/$MMPROJ} --image-cache ${IMAGE_CACHE_MIB:-64} $EXTRA
fi
if [ "${ENGINE:-}" = citron ]; then
  # Citron (kazuho/citron, ~/citron branch ps5). The first prompt of each batch width compiles shaders for
  # tens of seconds, so warm it up in the background with a short and a ~5k-token prompt.
  (until curl -sf localhost:8081/health >/dev/null; do sleep 2; done
   for f in short /home/ps5/citron-warmup.txt; do
     if [ "$f" = short ]; then t="Say hi."; else t=$(cat "$f"); fi
     python3 -c "import json,sys; print(json.dumps({\"messages\":[{\"role\":\"user\",\"content\":sys.stdin.read()}],\"max_tokens\":4,\"reasoning_effort\":\"off\"}))" <<WARM | curl -sf -o /dev/null -H "Content-Type: application/json" -d @- localhost:8081/v1/chat/completions
$t
WARM
   done) &
  cd /home/ps5/citron
  CITRON_ANY_AMD=1 CITRON_UMA=1 CITRON_ANY_MODEL=1 CITRON_SHARED_CACHE=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 exec ruby bin/citron --listen 0.0.0.0:8081 \
    --model $M/${MODEL:-Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf} --context-size ${CTX:-131072} \
    --cache-ram ${CACHE_MIB:-512} --cache-sessions ${SESSIONS:-4} --reasoning ${REASONING:-high} --presence-penalty ${PRESENCE:-0} $EXTRA
fi
exec /home/ps5/llama.cpp/build/bin/llama-server \
  -m $M/${MODEL:-Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf} $PLE_ARG \
  -ngl 999 -fit off -c ${CTX:-131072} -fa on -ctk ${CTK:-q8_0} -ctv ${CTV:-q4_0} \
  -b ${UB:-256} -ub ${UB:-256} -np 1 --no-host -lm ${LM:-mmap} \
  -ctxcp ${CTXCP:-2} -cram ${CRAM:-0} \
  ${SAMPLING:---temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01} \
  --host 0.0.0.0 --port 8081 $EXTRA
