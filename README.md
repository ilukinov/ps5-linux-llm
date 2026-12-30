# Qwen4-35B-A3B on a PS5 (Linux, Vulkan)

A 35B mixture-of-experts model running locally on a jailbroken PlayStation 5 under Linux, served over an
OpenAI-compatible API and used as a coding agent backend ([Pi](https://pi.dev)). Everything here was measured on one
console: PS5 CFI-1115A, firmware 5.00, Ubuntu 26.04 via ps5-linux-loader v2.5, booted from a Samsung T7 USB SSD.

**Current setup:** MakerViking's RDNA2 fork of [Citron](https://github.com/kazuho/citron) (Ruby + Vulkan,
[MakerViking/citron `rdna2-6900xt`](https://github.com/MakerViking/citron/tree/rdna2-6900xt), written for the RX 6900 XT)
with the patches in [`citron-rdna2/`](citron-rdna2/), a DFlash2 draft model, 112k context. Model: UkisAI's Swift fine-tune of
Qwen4-35B-A3B (`IQ2_XXS` from [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)),
which thinks less than the base model. The base `UD-IQ2_XXS` from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) runs the same way.

| | fork + drafter (current) | upstream Citron + our patches ([previous](#previous-setup-more-memory-headroom)) |
|---|---|---|
| writing new code | **~145–159** | ~97–101 |
| writing prose | ~90 | ~97–100 |
| file edits (copy-heavy) | **~243** | 150–206 (n-gram speculation) |
| prompt reading (19k tokens) | **~620** | ~390–516 |
| thinking benchmark (12 runs, `xhigh`) | ~134, 194 s | ~105, 230 s |
| real Pi agent session | ~110 writing, ~470 reading | ~104 writing |
| context | 112k | 128k |
| draft model in memory | ~1 GB | none |
| image input | CPU encoder, loaded per image: 6 s small, 24 s full screenshot | GPU encoder: ~7.5 s + ~2 s to read |

An autonomous Pi run on the current setup (write a checklist for a small SQL engine in Python, then build and test it
step by step, unattended) finished in 22 min at `xhigh`: 14/14 steps, 13 commits, 143 tests passing, no server errors.

For comparison on the same console: PS5LM (the native homebrew app) on FW 5.00 ~30 tok/s; llama.cpp on PS5 Linux 53–68 tok/s
without speculation, 85 with MTP + n-gram.

## What made it work

1. **Linux instead of the PS5 homebrew app.** On FW 5.00 the app waits on GPU fences (30 tok/s); Linux has no such latency.
2. **USB SSD on a 10 Gbps cable.** At USB 2.0 the 23 GB model loads in 11 minutes; at 10 Gbps in ~35 s.
3. **A bigger GPU memory window:** `ttm.pages_limit=3670016` on the kernel command line (14 GiB GTT; the default 8 GiB is too small).
4. **Citron ported to RDNA2** (patches 1–2): Citron targets the RX 7900 XTX and its WMMA matrix cores, which the PS5 GPU
   (gfx1013) lacks. Patch 2 adds non-matrix fallbacks for the six WMMA shaders (`-DNO_COOPMAT`); patch 1 lifts the GPU check
   and uses the weight arena in place on unified memory.
5. **Agent-friendly server** (patches 3–4): accept any model id, read the reasoning effort from `chat_template_kwargs`,
   share one prompt cache across sessions with a pinned system-prompt checkpoint, and an hour-long request-read timeout so
   parallel subagent requests queue instead of failing.
6. **`MADV_RANDOM` on the mmapped per-layer embedding table** (patch 5): USB disks often have a huge read-ahead; without it
   every new prompt stalled 5–10 s reading gigabytes.
7. **N-gram (prompt-lookup) speculation** (patch 6): when the recent tokens occurred earlier in the context, propose up to 7
   following tokens and verify them in one pass. Exact sampling, no drafter model, no extra memory. About 2x on edits,
   no loss on new text; +7% overall in agent tasks.
8. **Tool calls written as text** (patch 7): the low-bit model sometimes writes a call without the `<tool_call>` token;
   the server recovers it when the reply ends with that shape and names a known tool, so agent turns do not stop early.
9. **Image input** (patches 8–9): Citron is text-only. `citron/ps5/vision/citron-vision` (llama.cpp libmtmd) encodes
   an image with the Qwen4 mmproj on the GPU. Citron feeds in the embeddings with Qwen's interleaved M-RoPE positions,
   and text output stays bit-identical. A free-memory check and a text fallback keep the encoder from taking the server
   down on a 16 GB machine.
10. **Optional thinking cap** (patch 10, off by default): with `CITRON_THINK_BUDGET=N`, a reply that has thought for N
   tokens gets a short note and `</think>`, and the model goes on to answer from the prompt cache. It ended the base model's
   occasional endless thinking at `xhigh` in long agent sessions, though the model then works from a cut-short plan.
   Swift on upstream Citron has not needed it; those profiles carry it as a commented line. The current profile has it on.
11. **Message text stays text** (patch 11, a port of upstream `3b5115c`): a message that mentions `<|im_end|>` or `<think>`
   is tokenized as plain text instead of being rejected or read as control tokens.
12. **The RDNA2 fork** ([`citron-rdna2/`](citron-rdna2/)): MakerViking's fork replaces the WMMA shaders with dot-product
   kernels, which read prompts faster here (~620 vs ~390–516 tok/s at 19k tokens) even though the PS5 GPU has no accelerated int8 dot product, and adds
   DFlash2 drafting combined with prompt lookup, switching sampling settings without a graph rebuild, and a GPU image
   encoder. Our four patches on top: run on the PS5 iGPU with unified memory (patch 1 also carries the server options,
   `MADV_RANDOM` and tool-call recovery of `citron/` patches 3–5 and 7), load the image encoders only while an image is encoded (CPU, Q8_0 mmproj), the thinking cap, and recovery
   of a text tool call with stray fragments between its parameters. `CITRON_PREFETCH=0` turns off the fork's weight
   prefetch, which targets the 6900 XT's Infinity Cache and costs ~5% here.

Tried and not worth it on this hardware: the DFlash2 drafter in upstream Citron (−18 to −35% on prose, needs 64k context;
the fork's implementation is what made it pay), GPU governor tweaks,
RustingStrata (OOM at 128k), HarnessMM, Muse Glimmer 1.5 30B as the daily model (stronger on paper but dense, ~19 tok/s;
profile `glimmer` is kept) and its 2-bit build with the DFlash-2 drafter (~22-25 tok/s, worse answers). Details and numbers for everything are in [NOTES.md](NOTES.md).

## Setup

You need a PS5 that can run ps5-linux-loader (jailbreak without kstuff, then send the loader), a USB SSD
with Ubuntu on it, and ~24 GB for the model. The scripts assume user `ps5` and host `ps5.local`; adjust to yours.

1. **Kernel command line** (`/boot/efi/cmdline.txt`): append `ttm.pages_limit=3670016`. Keep a backup of the original.
   Optional: boot to `multi-user.target` (no desktop) to free memory.
2. **Model** into `~/models`: both shards of `IQ2_XXS/Swift-Qwen4-35B-A3B-IQ2_XXS-0000{1,2}-of-00002.gguf` from
   ukisai/Swift-Qwen4-35B-A3B-GGUF, or of `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-0000{1,2}-of-00002.gguf`
   from unsloth/Qwen4-35B-A3B-GGUF for the base model (23.4 GB). For images, also `mmproj-F16.gguf` from unsloth/Qwen4-35B-A3B-GGUF, converted to Q8_0
   with `citron/quant_mmproj.py` (needs numpy, pyyaml and llama.cpp's `gguf-py`) and saved as
   `~/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf`. Delete the `CITRON_MMPROJ` line from the profile to run text-only.
3. **Citron.** The current setup is the RDNA2 fork at commit `f79db45`:
   ```sh
   sudo apt install libwebp-dev pkg-config      # on top of Citron's own build dependencies (below)
   git clone -b rdna2-6900xt https://github.com/MakerViking/citron ~/citron-mv && cd ~/citron-mv
   git checkout -b ps5 f79db45 && git am /path/to/this/repo/citron-rdna2/000*.patch
   JOBS=4 rake                                  # no wrapper needed; more jobs can run out of memory
   ```
   It needs the DFlash2 drafter with its own output head. Download `Qwen4-35B-A3B-DFlash2-BF16.gguf` from
   [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF), add the model's head and
   quantize (llama.cpp's `gguf-py` and `llama-quantize`):
   ```sh
   cd ~/models
   python3 /path/to/this/repo/citron-rdna2/add-head.py Qwen4-35B-A3B-DFlash2-BF16.gguf \
     Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf /tmp/dflash2-head.gguf    # the base model's head; we run it with Swift too
   llama-quantize --allow-requantize --tensor-type "selector_.*=bf16" --tensor-type "^output\.weight=q6_k" \
     /tmp/dflash2-head.gguf Qwen4-35B-A3B-DFlash2-Q8_0-head.gguf q8_0
   ```
   Images use the fork's built-in CPU encoder (libmtmd, built by `rake`) with the Q8_0 mmproj from step 2.

   For the [previous setup](#previous-setup-more-memory-headroom), use upstream Citron at commit `1dae5ce` with the patches:
   ```sh
   git clone https://github.com/kazuho/citron ~/citron && cd ~/citron
   git checkout -b ps5 1dae5ce && git am /path/to/this/repo/citron/00*.patch
   mkdir -p ps5 && cp /path/to/this/repo/citron/glslc-wrapper ps5/glslc && chmod +x ps5/glslc
   PATH=$PWD/ps5:$PATH JOBS=4 rake      # the wrapper builds shaders with -DNO_COOPMAT; more jobs can run out of memory
   rake chat_ui
   ```
   For image input, also build the encoder against a llama.cpp tree built with Vulkan (it links libmtmd):
   `LLAMA=~/llama.cpp ps5/vision/build.sh`.
   Install Citron's build dependencies first (see its README: Ruby with headers, Rake, CMake, compilers with OpenMP, Vulkan
   headers, `glslc`, the `webrick` gem).
4. **Service:** copy `ps5/run-llama.sh` to `~/`, `ps5/llama-profile` to `~/bin/`, the `ps5/*.env` profiles to `~/profiles/`,
   `ps5/citron-rdna2.env` (or `ps5/citron-swift.env` for the previous setup, `ps5/citron.env` for it with the base model) to
   `~/llama.env`, and `ps5/llama.service` to `/etc/systemd/system/`, then
   `sudo systemctl enable --now llama.service`. For image input also install `ps5/llama.service.d-oom.conf` as
   `/etc/systemd/system/llama.service.d/oom.conf`. The service needs `SupplementaryGroups=render video`, or it silently runs on the CPU.
   The first requests after a start compile shaders; `run-llama.sh` sends warm-up prompts (put any ~5k-token text in
   `~/citron-warmup.txt` to warm up the long-prompt shaders too).
5. **Client:** any OpenAI-compatible client at `http://ps5.local:8081/v1`, model id `qwen4-35b-a3b` (any id is accepted).
   For Pi, add a provider to `~/.pi/agent/models.json`:
   ```json
   {"providers": {"ps5": {"baseUrl": "http://ps5.local:8081/v1", "api": "openai-completions", "apiKey": "none",
     "compat": {"thinkingFormat": "chat-template", "maxTokensField": "max_tokens", "supportsDeveloperRole": false,
       "chatTemplateKwargs": {"enable_thinking": {"$var": "thinking.enabled"},
                              "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": true}}},
     "models": [{"id": "qwen4-35b-a3b", "reasoning": true, "input": ["text", "image"], "contextWindow": 114688, "maxTokens": 32768}]}}}
   ```
   Set `contextWindow` to the server's `CTX` (114688 in the default profile). If it is larger, Pi compacts too late
   and a long session ends with "prompt has N tokens with a context size of 114688".

**Security:** the server has no authentication and listens on all interfaces. Keep it on a trusted LAN.

## Previous setup (more memory headroom)

Before the fork, the console ran upstream Citron with the patches in [`citron/`](citron/): no draft model, 128k context,
and no ~1 GB draft model in memory. New code is ~35% slower (~100 tok/s) and prompts read slower, but it leaves
more room on the 16 GB shared between CPU and GPU, keeps the full 128k context, and encodes images on the GPU. Use it if
the fork runs out of memory with your workload, or if you want the full context.

Both setups install side by side (`~/citron` and `~/citron-mv`). Switch on the PS5 with `llama-profile citron-swift`
(previous) or `llama-profile citron-rdna2` (current), or from another machine with `mac/ps5`: `ps5 ai citron-swift` /
`ps5 ai citron-rdna2`. The profile restarts the server; `ps5 status` shows which one is running. With the previous
setup the thinking cap is off by default; if the model sometimes thinks until the reply limit at `xhigh`, uncomment
`CITRON_THINK_BUDGET` in its profile or use Pi's `high`.

The current setup repairs broken tool calls that Qwen4 sometimes writes at low bits, such as `function/write` instead of
`write`; without this, one typo ends an agent's run. To turn it off, for another model or if normal text gets turned into a
tool call, set `CITRON_TOOL_REPAIR=0` in `~/profiles/citron-rdna2.env` and run `llama-profile citron-rdna2`.

Other profiles (`llama-profile coding|long|swift|glimmer`) run llama.cpp instead; they need llama.cpp built with Vulkan
(see [NOTES.md](NOTES.md) for flags, the `vulkan-top-k-rows/` port, which upstream has since superseded, and `upstream/` for
the llama.cpp fixes).

## TV stats dashboard

[`dash/`](dash/) shows live stats on the TV while the PS5 is in AI mode: the last reply's speed in large digits, a chart of
recent speeds, GPU, memory, CPU, fan and temperatures. Go, standard library only, ~6 MB of memory. Build on any machine with
`CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o ps5dash .`, copy it to `~/bin/ps5dash` and install
`ps5dash.service`, which runs it on tty1 alongside `llama.service`. The same screen works over ssh in a 120x33 terminal
(`ssh -t ps5.local bin/ps5dash`).

`mac/ps5` is the client-side helper: `ps5 status` (shows the profile), `ps5 ai [profile]` (switch the engine or model), `ps5 models`, `ps5 dash`, and
`ps5 game`/`ps5 pad` for a Steam setup that shares the console (its units are not in this repo).

## Known limits

- 16 GB is shared by CPU and GPU: two long (60k-token) conversations alternating cannot both stay cached, so each switch
  re-reads the whole context (~2.5 min).
- Upstream Citron rebuilds its GPU graph (~25 s) when top-k or the penalties change between requests; the profile pins
  `--presence-penalty 0`. The fork switches without a rebuild, but it allocates a new output head, which at 128k plus the
  drafter no longer fits (HTTP 500): that is why the current profile uses 112k.
- The fork's GPU image encoder (BF16 mmproj, ~900 MiB) does not fit next to the model and drafter: RADV splits the memory
  into two heaps with their own budgets, and the PS5 has only a 512 MiB VRAM carve-out. Do not make GPU allocations spill
  past those budgets: an experiment that did hard-hung the console (global out-of-memory).
- Prompt reading in upstream Citron is limited by the emulated matrix math (no WMMA on RDNA2); the fork's dot-product
  kernels are faster but still have no hardware int8 dot product here.
- With a thinking cap, the model works from a cut-short plan; the note asks it to write the plan down first.
- Images: base64 `data:` URLs only, capped at 1024 tokens. An image is encoded only when at least 1100 MiB is free;
  otherwise the model gets the note `[image not shown: ...]` in place of the image. No video.

## Layout

| path | what |
|---|---|
| `citron-rdna2/` | patches 0001–0009 for MakerViking's RDNA2 fork, `add-head.py` for the drafter, its benchmark and check scripts |
| `citron/` | upstream Citron patches 0001–0011, `glslc-wrapper`, `quant_mmproj.py`, server benchmark scripts |
| `ps5/` | systemd service and OOM drop-in, `run-llama.sh`, profiles, `llama-profile` |
| `mac/` | client-side benchmarks (`suite.py`, `bench.py`, `think.py`), a restart helper and the `ps5` command |
| `dash/` | the TV stats dashboard and its service |
| `results/`, `logs/` | raw benchmark data |
| `upstream/` | llama.cpp fix and benchmark comments drafted for upstream (not posted) |
| `vulkan-top-k-rows/` | Vulkan kernel for Qwen4's sparse attention in llama.cpp (superseded upstream) |
| `NOTES.md` | the full lab notebook, in order |

## License

MIT, see [LICENSE](LICENSE). The patches in `citron/` modify [kazuho/citron](https://github.com/kazuho/citron) (MIT), those
in `citron-rdna2/` modify [MakerViking/citron](https://github.com/MakerViking/citron) (a fork of it), and
those in `upstream/` and `vulkan-top-k-rows/` modify [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); they keep
their projects' licenses. Model weights are not included.
