# Nemotron-Labs Dory2.0-4B on the PS5 (experimental)

Dory2.0-4B is a looped hybrid model (Gated DeltaProduct + attention, 24 shared layers run 1-4 times). llama.cpp
support exists only in the `nemotron-academia` branch of shan18/llama.cpp (upstream PR #32766, draft); this was tested at
commit `c7a2009`.

Its delta-net layers are rectangular (key size 64, value size 32), which the Vulkan backend did not support, so they ran on
the CPU (114 graph splits). `0001-vulkan-support-rectangular-gated-delta-net-S_k-S_v.patch` adds the key size as a shader
constant (16/32/64/128) and lets Vulkan take the op: `test-backend-ops -o GATED_DELTA_NET` passes 111/111, graph splits 2.

```sh
git clone -b nemotron-academia https://github.com/shan18/llama.cpp llama.cpp-dory && cd llama.cpp-dory
git checkout c7a2009584dce855eb7dece379010e89f1ceb521 && git am ../dory/0001-*.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON && cmake --build build -j8 --target llama-server llama-quantize
# loops: --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"
```

| Q4_K_M, generation tok/s | 1 loop | 2 loops | 4 loops |
|---|---|---|---|
| delta-net on CPU (before) | 37 | 28 | 19 |
| Vulkan (patch) | 81 | 58 | 38 |

Q8_0 at 2 loops: 25 -> 44. Prompt processing roughly doubled.

**Agent test** (the `pi-soak` SQL-engine task, scored by 53 queries checked against `sqlite3`): it fails.

- Dec 24, stock Q4_K_M: **not a valid result.** llama-server was OOM-killed after 62 min, on step 4 of 13: it was started by
  hand with the default 8 GiB prompt cache (`-cram`). Always run Dory with `-cram 0`.
- Dec 29, an uncensored community build (Q8_0), 2 loops, 112k context, 32k replies, 12k thinking cap: a valid run, no server trouble. Stopped by hand
  after 140 min with 3 of 28 steps done (CREATE, DROP, INSERT) and no working SELECT: 0/53. It mostly fought its own Python
  syntax errors. About 22 min went on re-reading context.

For comparison Muse-Glimmer at `high` scored 52/53 in 52 min and Qwen4-35B at `xhigh` 49/53 in 22 min. A one-file todo app
did work (12 min, found and fixed its own bug in the browser).
