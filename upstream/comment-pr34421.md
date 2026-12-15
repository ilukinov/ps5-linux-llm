<!-- Posted 2026-12-12: https://github.com/ggml-org/llama.cpp/pull/34421#issuecomment-7666069706 -->

Tested on an AMD RDNA2 iGPU with unified memory (PS5 APU, gfx1013, RADV), where this PR gives +19% / +37% prompt processing at 32k / 64k depth and about +4% decode at depth on Qwen4-35B-A3B UD-IQ2_XXS. `test-backend-ops -b Vulkan0` passes the 57 top_k_rows cases and 6104/6104 FLASH_ATTN_EXT cases on this GPU.

I had written a separate Vulkan port of this op for the same machine; this PR matched or beat it in every row below, so I dropped mine in favor of this one.

<details>
<summary>llama-bench, PS5 (AMD Custom Zen 2 "Oberon", RADV GFX1013, Mesa 26.2.4, kernel 7.3.3, 14 GiB GTT)</summary>

Both builds are a96a04da0; "PR" is a96a04da0 plus 9f51103cc cherry-picked.

```
llama-bench -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf -ngl 999 -fa 1 -ctk q8_0 -ctv q4_0 -b 2048 -ub 256 -lm mmap --no-host 1 -p 512 -n 64 -d 0,32768,65536 -r 2
```

| test | master | PR |
| --- | ---: | ---: |
| pp512 | 507.73 +- 4.54 | 509.99 +- 9.32 |
| tg64 | 71.47 +- 0.22 | 70.56 +- 0.74 |
| pp512 @ d32768 | 336.39 +- 4.25 | 399.56 +- 0.84 |
| tg64 @ d32768 | 60.68 +- 0.85 | 62.87 +- 0.10 |
| pp512 @ d65536 | 275.85 +- 1.28 | 376.95 +- 13.50 |
| tg64 @ d65536 | 56.30 +- 0.04 | 58.51 +- 0.27 |

</details>

_Written with Claude Opus 5.5_
