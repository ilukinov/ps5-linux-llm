# Lab notes: Qwen4-35B-A3B on PS5 Linux (chronological)

PS5 CFI-1115A, FW 5.00, ps5-linux loader v2.5, Ubuntu 26.04 on a Samsung T7 (10 Gbps cable).
Endpoint: `http://ps5.local:8081/v1` (OpenAI-compatible, no API key, open to the LAN).

## Results (2026-12-12)

| | PS5LM (FW 5.00) | Linux, coding profile |
|---|---|---|
| writing new code | ~30 tok/s | **85 tok/s** |
| editing a file | ~30 tok/s (179 with ngram) | **130-136 tok/s** |
| output at 26k context | ~30 tok/s | **88-90 tok/s** |
| prompt reading | 306 tok/s @15k | 450-500 @26-46k, ~400 @119k |
| context | 64k | **128k** (coding), **192k** (long) |
| follow-up agent turn on a 26k conversation | | 1.5 s (prefix reuse) |

## Profiles (on the PS5)

`~/bin/llama-profile citron|swift|coding|long|show` switches and restarts the server (systemd `llama.service`, starts at boot).

- **swift** (default): UkisAI Swift Qwen4-35B-A3B, GSQ-RCO IQ2_S, 128k, ngram-mod only (MTP OOMs at 128k and at 100k). Thinks ~45% less than base, so answers finish ~35% sooner despite lower raw tok/s. Held two 109k prompts back to back.
- **coding**: base model, 128k, MTP (3 drafts) + ngram-mod drafting. Peak GPU memory ~13.0 of 14 GiB at 119k.
- **long**: 192k, ngram-mod only (MTP does not fit). 50 tok/s output at 180k.

Both use the Q8_0 engram table via `--ple` (same speed as the bundled IQ4_NL table, ~14x lower table error).

## Swift and RustingStrata (2026-12-12, evening)

Thinking test (`mac/think.py`: 4 coding tasks x 3 seeds, xhigh, temp 1.0, answers run against hidden asserts; `results/think-swift-vs-base.jsonl`):

| model | correct | output tokens | total time | raw tok/s (new code / edit / 26k) |
|---|---|---|---|---|
| base UD-IQ2_XXS, MTP | 10/12 | 22.8k | 319 s | 82 / 132 / 87 |
| Swift IQ2_XXS (UkisAI's own quant), MTP | 9/12 | 19.9k | 322 s | 72 / 123 / 89 |
| Swift GSQ-RCO IQ2_S, no MTP | 10/12 | 12.3k | 206 s | 66 / 129 / 60 |

Small sample: treat the correctness column as "no worse", not "better". The Swift IQ2_XXS quant kept little of Swift's shorter thinking; the GSQ-RCO quant kept it.
The GSQ-RCO single file is shard 1 of a split; llama.cpp needs split names, so `~/models/GSQ-IQ2_S-0000{1,2}-of-00002.gguf` are symlinks (shard 2 -> the identical n-gram table from the Swift IQ2_XXS download).

RustingStrata 1.8.2 (pure-Rust engine, Vulkan; not the CUDA/HIP-only Strata) runs on the PS5 GPU: `bench` gave 508 pp / 86 tg at 128k ctx (q8 KV, MTP 3, 10% of experts on CPU), 340 pp / 75 tg at 26k depth. Its `serve` at 128k ran the PS5 out of memory and wedged the amdgpu driver (needed a reboot). Its in-place expert mapping is HIP-only. Not adopted: no faster than llama.cpp here and less memory headroom.

## Upstream work and the current build (2026-12-12, night)

The PS5 runs branch `ps5` in `~/llama.cpp`: upstream a96a04d + PR #34421 (jeffbolznv's Vulkan port of `ggml_internal_top_k_rows`, which replaced ours: +19% / +37% prompt reading at 32k / 64k vs master, ours was equal or slower) + our server fix `upstream/0001-server-keep-the-oldest-context-checkpoint.patch`.

The server fix: with `-ctxcp 2` the make-room loop evicted the oldest checkpoint, which is the one at the end of the system/tools prefix, so every new Pi chat after another conversation re-read ~9.7k tokens (26 s). Keeping it: 1.5 s. The RAM prompt cache (`-cram`) does not help with this.

Not posted anywhere: draft comments in `upstream/` for PR #34421 (our PS5 benchmarks) and PR #34490 (the eviction fix). Upstream's AGENTS.md: you are responsible for every line, post only after review, one open PR at a time for a first-time contributor.

Shelved: the MTP draft-vocab subset from halo-box/strix-llama.cpp (#101 + #289, ~+10% decode with MTP): 8 conflicts against upstream, and it only helps the MTP profiles.

## Citron port (2026-12-13)

[kazuho/citron](https://github.com/kazuho/citron) (MIT, Ruby + Vulkan GLSL, Qwen4-only, written for an RX 7900 XTX) runs on the PS5 with two local patches in `citron/` (PS5 tree: `~/citron`, branch `ps5`):

1. `CITRON_ANY_AMD=1` lifts the 7900 XTX check; `CITRON_UMA=1` uses the loaded arena in place instead of staging it and copying it to a second GPU buffer (on 16 GB of shared memory the copy ran out of memory at 32k context).
2. `-DNO_COOPMAT` shader fallbacks: the six prompt shaders that use WMMA (RDNA3 matrix cores; RADV aborts with `Unsupported opcode v_wmma` on gfx1013) get a stand-in with the same lane layout (`shaders/coopmat_emu.glsl`); the two hot ones (dense backbone, routed experts) read A rows straight from shared memory. Build with the `glslc-wrapper` first in PATH. fp16 and 16-bit storage are enabled without cooperative matrices.

UD-IQ2_XXS, 128k context, no speculative decoding, server mode after warm-up (`citron/sbench.sh`):

| | Citron (ported) | llama.cpp coding profile (MTP + ngram) |
|---|---|---|
| output, short prompt | **100 tok/s** | 85 |
| output after 22.7k tokens | 84-95 tok/s | 88 |
| prompt reading, 2.8k | 503 tok/s | ~500 |
| prompt reading, 22.7k | **547 tok/s** | ~450-500 |
| peak GPU memory at 128k | 12.4 GiB | ~13.0 GiB |
| coding test (`mac/think.py`, xhigh, 12 runs) | 11/12, 22.0k tokens, 311 s | 10/12, 22.8k tokens, 319 s |

**Default since 2026-12-13 evening:** `llama-profile citron` (`ps5/citron.env`); `run-llama.sh` starts Citron on :8081 when `ENGINE=citron`, so Pi needs no change and it starts at boot. Patch 3 adds server options for a single-user agent: `CITRON_ANY_MODEL` (accept Pi's model id), the effort level from `chat_template_kwargs`, and `CITRON_SHARED_CACHE` (ignore per-session cache keys; pin a checkpoint at the end of the system message). Measured with Pi: a new session after another conversation reuses 9.6k of 9.7k tokens and answers in 2 s (24 s before); a tool-using fix-the-bug task completed in 52 s.

Gotchas: Citron rebuilds its whole GPU graph (~25 s, reloads weights) when top-k or the presence/repetition penalties change between requests; its default presence penalty is 1.5 with thinking off and 0 with it on, so the profile pins `--presence-penalty 0` (llama.cpp's default). The first requests after a start compile shaders; `run-llama.sh` sends a short and a ~5k-token warm-up. Swift (IQ2_S, 12.5 GiB), the DFlash2 drafter and full 128k sessions are untested. Profiled prefill is now arithmetic-bound in both big kernels (emulated backbone ~36%, Citron's own expert kernel ~28%).

## What mattered, in order

1. **Linux instead of PS5LM on FW 5.00**: the FW 5.00 GPU completion latency is gone (30 -> 53 tok/s with the same settings).
2. **A 10 Gbps cable for the T7**: the first cable linked at USB 2.0 (480M); model load went from 11 min to ~35 s.
3. **GPU memory limit**: `ttm.pages_limit=3670016` in `/boot/efi/cmdline.txt` (14 GiB GTT; default 8 GiB). Backup: `cmdline.txt.orig`.
4. **Flags**: `--no-host -lm mmap` (otherwise GTT overflow or OOM), `-ctxcp 2 -cram 0` (llama.cpp defaults keep up to 8 GB of prompt cache in RAM and swap), `-ub 256` (512 OOMs at >100k).
5. **Speculative decoding**: `--spec-type ngram-mod,draft-mtp --spec-draft-n-max 3` (4 drafts is slower).
6. **Vulkan `top_k_rows` port** (`vulkan-top-k-rows/`): Qwen4's sparse attention op had CPU/CUDA kernels only, so llama.cpp fell back to dense masked attention. With the port: prompt reading +27% at 95k, -500 MB peak GPU memory, which is what lets MTP run at 128k. Passes all 54 `test-backend-ops` cases. Apply: `python3 -I apply.py ~/llama.cpp top_k_rows.comp`, rebuild. Base commit in `BASE_COMMIT`.
7. Headless: `multi-user.target`, printing/modem/avahi/fwupd/oomd disabled, `SupplementaryGroups=render video` in the service (without it the service silently runs CPU-only).

Tried, no gain: CPU/GPU boost (`ps5_control`, GPU-bound), f16 KV (does not fit), quantized MTP KV (slower), `RADV_PERFTEST=cswave32` (noise), batch 512 (OOM at >100k).
Other engines (Strata, PolyStrata, NInfer, Basalt): CUDA/HIP only, none runs on gfx1013 via Vulkan.

## Boot routine

Fresh PS5 boot -> jailbreak **without kstuff** -> send `ps5-linux-loader.elf` to port 9021 -> wait for solid orange -> power button.
The server starts by itself ~90 s after boot.

## Mac-side tools (`mac/`)

`ps5start "KEY=val ..."` restart with a temporary config; `suite.py LABEL` coding benchmark; `bench.py HOST N...` long-context benchmark.

### Citron with Pi subagents (2026-12-13, later)
- **502 connect-refused** = the kernel OOM-killed Citron (GPU arena ~12.1 GiB + Ruby's parked-session cache on a 15 GiB machine); systemd restarts it in ~1 min. Now `--cache-ram 512` (was 1024) plus `MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2` so freed cache buffers go back to the OS. Free memory under load went from ~0.8 to ~1.7 GiB.
- **500 Inference failed** = WEBrick's 30 s request-read timeout: while the GPU works, Ruby's interpreter lock is held, so a parallel subagent request could not be read. Patch 4 raises it to an hour; parallel requests now just wait their turn.
- Not fixable within 16 GB: two 60k-token conversations alternating (main agent + subagent) cannot both stay cached, so each switch re-reads the whole context (~2.5 min at 400 tok/s).

### Speedups explored (2026-12-14)
- **Fixed: 5-10 s stall on every new conversation (patch 5).** Citron reads the Qwen4 PLE n-gram table (~11 GB, second GGUF shard) through mmap. The USB SSD's read-ahead is 64 MiB, so a 1-token request read 3.5-7 GB. `MADV_RANDOM` on the mapping: short new prompt 0.3-0.5 s instead of 5-10 s, 0-5 MB read. Cold 22k prefill unchanged (~455 tok/s); a repeated identical 22k prompt was faster with the old behaviour (549 vs ~460) because the big reads happened to cache it.
- **No gain: GPU governor.** `ps5_control --boost on` already runs at boot; devfreq `simple_ondemand` reaches 2.23 GHz under load. `performance` changed decode +1%, prefill within noise.
- **N/A on PS5:** BC-250 tricks (40-CU unlock, cyan-skillfish governor) — the PS5 kernel already reports 36 active CUs and clocks are managed by `ps5-gpufreq`.
- **Tested, not worth it: DFlash2 drafter.** Two blockers on our UD-IQ2_XXS target: the drafter borrows the target's token embedding (IQ4_NL, not accepted; a one-word whitelist change works since it is a CPU gather) and output head (Q5_K; the drafter's head shaders read only Q8_0/Q6_K), so we built a drafter carrying its own Q6_K head (`~/add-head.py` + `llama-quantize --tensor-type '^output\.weight=q6_k'`, 968 MB). With it, 128k context no longer fits (Vulkan -2); at 64k, sampled decode: code +14% (thinking off) / +6% (on), prose -35% / -18%. Reverted; drafter files kept in `~/models`.

### N-gram speculation in Citron (2026-12-14)

Idea from Betelgeuse's `ngram-mod` (its other tricks are NVIDIA-specific or solve VRAM limits a unified-memory PS5 does not have).
Citron patch `citron/0006`: when the last tokens (a 4-token match by default, `CITRON_NGRAM_MIN`) occurred earlier in the context,
propose up to 7 following tokens and check them in one verifier pass. Exact sampling (deterministic drafts through DFlash2's
rejection sampler), no drafter weights, 128k context still fits. On by default in the `citron` profile (`CITRON_NGRAM=1`).

| tok/s | new code | prose | edit (echo a file with changes) |
|---|---|---|---|
| Citron before | 97 | 96–98 | 99–101 |
| Citron + n-gram | 97–99 | 95–105 | **154–198** |
| llama.cpp + ngram-mod, for comparison | 66–68 | 67–68 | 67–114 |

Pi task suite (12 tasks x 2 rounds): output 97 → 104 tok/s overall (most of the output is new reasoning), 46% of drafted tokens
accepted, 23/24 tasks passed (the miss is a model error also seen without n-gram). Prompt reading is unchanged within noise
(494 vs 542 tok/s at 5.5k, 456 vs 424 at 69k).

### Image input in Citron (2026-12-19)

Citron patch `citron/0008`. Citron ships text-only. Its `ps5/vision/citron-vision` (built with `ps5/vision/build.sh`
against llama.cpp's libmtmd) encodes an image with the Qwen4 mmproj (`unsloth/Qwen4-35B-A3B-GGUF` `mmproj-F16.gguf`,
0.9 GB) on the GPU. Citron then feeds in the embeddings with Qwen's interleaved M-RoPE positions (t, y, x per image token,
and text resumes at start + max(nx, ny), as llama.cpp does). Enable it with `CITRON_MMPROJ=` in the profile. It accepts
OpenAI `image_url` parts with base64 `data:` URLs (Pi works once its model has `"input": ["text","image"]`).

- Text output is bit-identical to before (greedy, 35- and 5.5k-token prompts). Decode stays ~97 tok/s.
- A 1024-token image: ~7.5 s to encode plus ~2 s prefill. A repeated image skips the encoder (it is cached by digest) and
  reuses the prompt cache.
- Images are capped at 1024 tokens (`CITRON_VISION_MAX_TOKENS`). 1536 fails to allocate beside the 128k server, and the
  default 2116 OOM-killed it.
- Memory (patch `citron/0009`): the encoder uses a Q8_0 mmproj (611 MB on disk, ~700 MiB peak against ~800 for F16, mean
  cosine 0.998 to F16), made with `citron/quant_mmproj.py` (gguf-py). It also needs `MemAvailable` ≥ 1100 MiB
  (`CITRON_VISION_MIN_FREE_MIB`). An OOM kill of the encoder does not reliably save the server: its GPU buffers are kernel
  memory, so killing it frees them too late, and once the OOM killer went on to kill Citron. If the encoder is refused
  or fails, the image becomes a text note (`[image not shown: …]`) instead of an HTTP 400, so an agent turn continues.
- Agent test: Pi plus the SolidCraft MCP designed a phone stand and checked it with `solidcraft-cli snapshot` renders
  that it opened with `read`. Over 67 tool calls and ~14 minutes, 5 screenshots were encoded during a session past 50k
  tokens. From the renders it judged that a phone would cover the cable hole in the back plate, so it moved the cable
  to a notch in the front lip.
- Not supported: http(s) image URLs, video, and image input with the DFlash2 drafter.

## TV stats dashboard (2026-12-20)

`dash/` is a text dashboard for the TV console in AI mode: the last reply's decode speed in large digits, prefill speed,
a chart of recent decode speeds, GPU busy %/clock, GTT and RAM use, CPU, fan and temperatures.
Go, standard library only; build on the Mac with
`CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o ps5dash .` and copy to `~/bin/ps5dash`.
`ps5dash.service` runs it on tty1, starts with `llama.service` (WantedBy + PartOf) and stops for Steam.
It switches the console to the kernel's built-in TER16x32 font (120x33) and turns console blanking off.
tok/s comes from Citron's (or llama-server's) log lines via `journalctl -u llama.service -f`.
Cost: ~6 MB RSS + ~15 MB for the journalctl child (mostly file-backed), ~0.4% of one core, no GPU work.
It also runs over ssh in any terminal of at least 120x33 (`ssh -t ps5.local bin/ps5dash`, or `ps5 dash` from `mac/ps5`);
it skips the font and blanking setup when it is not on the console. Fixed 2026-12-21: llama-server's `eval time` lines
were never matched, so llama.cpp profiles showed no tok/s (`dash/main_test.go` checks the real lines).

## Thinking budget in Citron (2026-12-20)

Citron patch `citron/0010`. In long Pi agent sessions the base model at `xhigh` (and once at `high`) sometimes kept thinking
until `max_tokens` (32k) and never acted. With `CITRON_THINK_BUDGET=N`, once a reply has N thinking tokens the server writes
a short note, closes the thought with `</think>` and lets the model continue with its answer from the prompt cache (only ~22
tokens are read again). The note asks the model to write its plan and numbers into the reply first, because Pi drops earlier
reasoning between turns. Logged as `citron: thinking budget of N tokens reached`.

It ended the loops (12288 in our profile), but a cut-short plan is a weak plan: in one session the model then acted
incoherently turn after turn. Since the default moved to Swift (below), which thinks much less, the budget is **off** in the
profiles and left as a commented line. It may help with the base model at `xhigh` or with any model that loops in thought.

## Swift on Citron (2026-12-20)

UkisAI's Swift fine-tune of Qwen4-35B-A3B in the same IQ2_XXS format Citron runs (`ukisai/Swift-Qwen4-35B-A3B-GGUF`; its
second shard, the per-layer embedding table, is byte-identical to the base model's). Profile `citron-swift`, now the
default. ~99 tok/s, image input and tool calls work. On two single-sample prompts it used 1872 vs 2240 output tokens
(a primes task) and 755 vs 1563 (a tool task) against the base model.

## Muse Glimmer 1.5 30B (2026-12-20/21)

Meta's dense 30B (unsloth GGUFs). Its model card scores it above Qwen4-35B-A3B (Artificial Analysis index 34 vs 25, with
about a third of the output tokens per task), but it is dense, so on the PS5 it is ~5x slower than Qwen4 on Citron, and
Citron cannot run it. Profile `glimmer` (llama.cpp, UD-IQ3_XXS 13.1 GB, 64k context; the KV cache is small because 39 of 52
layers use a 2048-token sliding window and there are 2 KV heads). llama.cpp parses its `<atem:function_calls>` tool format.

- Speed: ~19 tok/s output, ~95-105 tok/s prompt reading.
- As a text-to-cad agent (build123d phone stand): at reasoning effort `high` it thought for 6000+ tokens without writing
  anything; at `low` it wrote the script in ~2 min and fixed one API error on the second turn, with a sensible design.
- 2-bit (UD-IQ2_XXS, 10.7 GB): ~21 tok/s. With Glimmer's DFlash-2 drafter (`dflash-...Q4_K_M.gguf`, 1.9 GB,
  `--spec-type draft-dflash2`): 22-25 tok/s on code at 7 drafted tokens (~50% accepted), 13-14 tok/s at 15, ~14 tok/s while
  reasoning. Verifying a block costs the PS5 GPU nearly as much as decoding it token by token for this dense model. The
  2-bit model needed three turns for the same CAD task (it invented build123d functions) and made a worse design.
  Not kept.

## Upstream check and the RDNA2 fork (2026-12-21)

Upstream Citron is now **Citri** (Ruby gems, one engine per model and GPU; the server moved into a core gem, so our
`server.rb` patches no longer rebase onto it). One fix was ported: message text is tokenized as text (upstream `3b5115c`,
patch `citron/0011`), so a message mentioning `<|im_end|>` or `<think>` is no longer rejected or read as control tokens.

**MakerViking/citron `rdna2-6900xt`** (RX 6900 XT, the same GPU generation as the PS5's; based on the same `1dae5ce`):
dot-product kernels instead of WMMA, DFlash2 drafting together with prompt lookup, sampling changes without a graph
rebuild, a GPU vision encoder. Built on the PS5 as `~/citron-mv` branch `ps5` (patches `citron-rdna2/0001-0004`,
`JOBS=4 rake`, needs `libwebp-dev` and `pkg-config`).

- Needed: rank the iGPU and use the arena in place (as `citron/0001`), `MADV_RANDOM` on the mapped weights (without it a
  19k-token prompt read swung 94-625 tok/s), `CITRON_PREFETCH=0` (its Infinity Cache prefetch costs ~5% here), accept the
  IQ4_NL token embeddings of UD-IQ2_XXS in the drafter, and a drafter with its own head (`citron-rdna2/add-head.py`, then
  `llama-quantize` with a Q6_K `output.weight`): the fork's drafter cannot use the model's Q5_K head.
- Speed vs upstream Citron with our patches (Swift, sampled unless noted): new code 145-156 (159 greedy) vs 101, edits 243
  vs 206, prose ~90 vs ~97, 19k-token prompt ~620 vs 390-516 tok/s, short-prompt first token ~0.2-0.5 s slower. think.py
  at `xhigh`, 12 runs: 10/12 both, 194 s vs 230 s (~134 vs ~105 tok/s).
- Memory: 128k plus the drafter fits, but the output head the fork builds for a new sampling setting then fails to
  allocate (Vulkan -2, HTTP 500), so the profile `citron-rdna2` uses 112k (114688). The GPU image encoder (BF16 mmproj,
  899 MiB arena) does not fit: RADV reports two heaps with separate budgets (557 MiB and 1.09 GiB left at 96k plus the
  drafter) and the VRAM carve-out is 512 MiB. Images use the CPU encoder with the Q8_0 mmproj, loaded only for an encode
  and capped at 1024 tokens: small image 6 s, full screenshot 24 s (70 s at the fork's 2116), repeat 2 s, lowest free
  memory 688 MB.
- **Do not let GPU allocations spill past the heap budgets.** A fallback that did so caused a global out-of-memory and
  hard-hung the console (power cycle needed); it was reverted.
- Thinking cap (patch 0003, a port of `citron/0010`) is on at 12288 tokens: at `xhigh` without it, the model planned an
  entire task for the whole 32768-token reply limit. When the cut falls inside a DFlash2 round, the resume can fall back to
  the last checkpoint (seen: 346 of 389 tokens re-read).
- Patch 0004: after the cap, the model once wrote a tool call as text with a stray `</parameter>` and `<` between
  parameters; `salvage_call` now rebuilds the call from the parameters it finds (test `ps5/salvage_test.rb`).

**Autonomous agent runs** (Pi in print mode, `pi-soak`): write `TODO.md` for a small SQL engine in Python (lexer, parser,
SELECT with joins, grouping and NULL semantics, UPDATE/DELETE, JSON persistence, a REPL, differential tests against
`sqlite3`), then implement, test and commit each step unattended.

| run | result |
|---|---|
| `xhigh`, no cap | stopped after 4 min: one reply thought for all 32768 tokens, no file written |
| `high` | 29 min: 13/13 steps, 15 commits, 185 tests pass, ~2700 lines; 113 tok/s writing, 456 reading; lowest free 746 MB |
| `xhigh` + cap | stopped after 3 min: tool call written as text with stray fragments (fixed by patch 0004) |
| `xhigh` + cap + 0004 | 22 min: 14/14 steps, 13 commits, 143 tests pass, ~2900 lines; 109 tok/s writing, 481 reading; cap hit twice |

No server errors in any run. `citron-rdna2` is now the default profile; `llama-profile citron-swift` (or `ps5 ai
citron-swift`) goes back to upstream Citron at 128k without a drafter.

## Dec 23-24: DFlash2 tuning, Glimmer by thinking level, Dory2.0-4B

- Patch `citron-rdna2/0005`: `CITRON_DFLASH2_CONFIDENCE` (draft cutoff), `CITRON_DFLASH2_PLAIN_COST` (cost of a plain
  decode step used in the draft/no-draft guess), `CITRON_DFLASH2_MARGIN` (fallback margin) and `CITRON_DFLASH2_STATS=1`
  (per-round log). A sweep found nothing better than the defaults, which stay unchanged.
- SQL-engine task (`pi-soak`) scored with 53 queries/DML checked against `sqlite3` plus 9 error cases and save/load:

| run | score | time |
|---|---|---|
| Glimmer `low` | 47 | 12 min |
| Glimmer `medium` | 48 | 19 min |
| Glimmer `high` | **52** | 52 min |
| Glimmer `xhigh` | 50 | ~85 min |
| Qwen4-35B `high` | 46 | |
| Qwen4-35B `xhigh` | 49 | |
| Dory2.0-4B (Dec 24 run cut off by an OOM; valid rerun Dec 29, see `dory/`) | 0 | 140 min, stopped |

- The ISTA GSQ-RCO IQ3_XXS of Glimmer runs at the same ~20 tok/s as the unsloth UD-IQ3_XXS.
- Dory2.0-4B: Vulkan patch for rectangular gated delta net, 2.1-2.2x faster; details in `dory/README.md`.

## Dec 24-26: tool-call recovery, Pi context, Glimmer has no thinking cap

- Patch `citron-rdna2/0006`: Qwen sometimes ends a reply on a broken tool call, and Pi then takes the reply as the final
  answer and stops. Seen in game-building runs at `high` and `xhigh`. The patch:
  - recovers a text call whose last parameter has no `</parameter>`, but only when the reply was not cut off by the token
    limit, so a half-written file is never saved;
  - ends the thought when a `<tool_call>` token appears inside it (Ollama does the same, ollama#15022);
  - closes and resumes a reply that stops inside the thought while tools are on, like the thinking budget does.
- Patch `citron-rdna2/0007`: accepts a call closed with an extra `</function>` (seen as
  `<function=browser_screenshot></function></function>`).
- Patch `citron-rdna2/0008` (Dec 29): accepts `<function=function/write>` as the tool `write`. Seen in OpenCode at `xhigh`, where
  it ended a run after 7 minutes; the server parses calls for every harness, so Pi gets the fix too.
- Patch `citron-rdna2/0009`: `CITRON_TOOL_REPAIR=0` in the profile turns all tool-call repairs off. They were made for mistakes seen with
  Qwen4 at low bits, so turn them off if another model does not need them, if normal text gets turned into a tool call, or to
  benchmark the model alone. On by default; restart the server after a change.
- Test: `ruby ps5/salvage_test.rb` in `~/citron-mv`. With both patches the next game-building runs reached the end
  instead of stopping after a few steps.
- Pi's `contextWindow` must match the server's `CTX`. With 131072 against 114688, Pi compacted too late and a long
  session failed with "prompt has 114754 tokens with a context size of 114688". README updated.
- llama.cpp ignores `--reasoning-budget` (`LLAMA_ARG_THINK_BUDGET`) for Muse Glimmer: the budget needs thinking tags the
  chat parser knows, and Glimmer's Harmony-style template has none it recognises. A 300-token test budget let it think
  for all 1500 tokens, with no warning. Every Glimmer run so far was therefore uncapped. Give Pi a `maxTokens` large enough
  for long thoughts (32768 worked; 16384 cut one reply off).
