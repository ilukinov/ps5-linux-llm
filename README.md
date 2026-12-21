# Qwen4-35B-A3B on a PS5 (Linux, Vulkan)

A 35B mixture-of-experts model running locally on a jailbroken PlayStation 5 under Linux, served over an
OpenAI-compatible API and used as a coding agent backend ([Pi](https://pi.dev)). Everything here was measured on one
console: PS5 CFI-1115A, firmware 5.00, Ubuntu 26.04 via ps5-linux-loader v2.5, booted from a Samsung T7 USB SSD.

**Current setup:** [Citron](https://github.com/kazuho/citron) (Ruby + Vulkan) with the patches in [`citron/`](citron/),
128k context, model: UkisAI's Swift fine-tune of Qwen4-35B-A3B (`IQ2_XXS` from
[ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)), which thinks less than the base
model. The base `UD-IQ2_XXS` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) runs the same way.

| | tok/s |
|---|---|
| writing (new code, prose) | **~97–100** |
| writing copy-heavy output (file edits), with n-gram speculation | **150–200** |
| prompt reading | ~430–550 (2.8k–69k tokens) |
| context | 128k tokens, one GPU arena of ~12.1–12.4 GiB |
| follow-up turn of an agent session | ~2 s (cached prefix) |
| image input (1024-token image) | ~7.5 s to encode + ~2 s to read |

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
   Swift has not needed it; the profiles carry it as a commented line.

Tried and not worth it on this hardware: the DFlash2 drafter (−18 to −35% on prose, needs 64k context), GPU governor tweaks,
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
3. **Citron** at upstream commit `1dae5ce`, with the patches:
   ```sh
   git clone https://github.com/kazuho/citron ~/citron && cd ~/citron
   git checkout -b ps5 1dae5ce && git am /path/to/this/repo/citron/000*.patch
   mkdir -p ps5 && cp /path/to/this/repo/citron/glslc-wrapper ps5/glslc && chmod +x ps5/glslc
   PATH=$PWD/ps5:$PATH JOBS=4 rake      # the wrapper builds shaders with -DNO_COOPMAT; more jobs can run out of memory
   rake chat_ui
   ```
   For image input, also build the encoder against a llama.cpp tree built with Vulkan (it links libmtmd):
   `LLAMA=~/llama.cpp ps5/vision/build.sh`.
   Install Citron's build dependencies first (see its README: Ruby with headers, Rake, CMake, compilers with OpenMP, Vulkan
   headers, `glslc`, the `webrick` gem).
4. **Service:** copy `ps5/run-llama.sh` to `~/`, `ps5/llama-profile` to `~/bin/`, the `ps5/*.env` profiles to `~/profiles/`,
   `ps5/citron-swift.env` (or `ps5/citron.env` for the base model) to `~/llama.env`, and `ps5/llama.service` to `/etc/systemd/system/`, then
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
     "models": [{"id": "qwen4-35b-a3b", "reasoning": true, "input": ["text", "image"], "contextWindow": 131072, "maxTokens": 32768}]}}}
   ```

**Security:** the server has no authentication and listens on all interfaces. Keep it on a trusted LAN.

Other profiles (`llama-profile coding|long|swift|glimmer`) run llama.cpp instead; they need llama.cpp built with Vulkan
(see [NOTES.md](NOTES.md) for flags, the `vulkan-top-k-rows/` port, which upstream has since superseded, and `upstream/` for
the llama.cpp fixes).

## TV stats dashboard

[`dash/`](dash/) shows live stats on the TV while the PS5 is in AI mode: the last reply's speed in large digits, a chart of
recent speeds, GPU, memory, CPU, fan and temperatures. Go, standard library only, ~6 MB of memory. Build on any machine with
`CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o ps5dash .`, copy it to `~/bin/ps5dash` and install
`ps5dash.service`, which runs it on tty1 alongside `llama.service`. The same screen works over ssh in a 120x33 terminal
(`ssh -t ps5.local bin/ps5dash`).

`mac/ps5` is the client-side helper: `ps5 status`, `ps5 ai [profile]` (switch the model), `ps5 models`, `ps5 dash`, and
`ps5 game`/`ps5 pad` for a Steam setup that shares the console (its units are not in this repo).

## Known limits

- 16 GB is shared by CPU and GPU: two long (60k-token) conversations alternating cannot both stay cached, so each switch
  re-reads the whole context (~2.5 min).
- Citron rebuilds its GPU graph (~25 s) when top-k or the penalties change between requests; the profile pins
  `--presence-penalty 0`.
- Prompt reading is limited by the emulated matrix math (no WMMA on RDNA2).
- Images: base64 `data:` URLs only, capped at 1024 tokens. An image is encoded only when at least 1100 MiB is free;
  otherwise the model gets the note `[image not shown: ...]` in place of the image. No video.

## Layout

| path | what |
|---|---|
| `citron/` | Citron patches 0001–0010, `glslc-wrapper`, `quant_mmproj.py`, server benchmark scripts |
| `ps5/` | systemd service and OOM drop-in, `run-llama.sh`, profiles, `llama-profile` |
| `mac/` | client-side benchmarks (`suite.py`, `bench.py`, `think.py`), a restart helper and the `ps5` command |
| `dash/` | the TV stats dashboard and its service |
| `results/`, `logs/` | raw benchmark data |
| `upstream/` | llama.cpp fix and benchmark comments posted upstream |
| `vulkan-top-k-rows/` | Vulkan kernel for Qwen4's sparse attention in llama.cpp (superseded upstream) |
| `NOTES.md` | the full lab notebook, in order |

## License

MIT, see [LICENSE](LICENSE). The patches in `citron/` modify [kazuho/citron](https://github.com/kazuho/citron) (MIT) and
those in `upstream/` and `vulkan-top-k-rows/` modify [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); they keep
their projects' licenses. Model weights are not included.
