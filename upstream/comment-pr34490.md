<!-- Posted 2026-12-12: https://github.com/ggml-org/llama.cpp/pull/34490#issuecomment-7666069981 -->

With a small `--ctx-checkpoints` the first-user-message checkpoint from this PR can still be lost, because the make-room loop in `create_checkpoint()` always evicts the oldest checkpoint, which is that one. Would it make sense to keep the oldest checkpoint there while another one can be dropped, as the min-step thinning above it already intends?

https://github.com/ggml-org/llama.cpp/blob/a96a04da020c5ca9bc881d9752d67d409436295a/tools/server/server-context.cpp#L2725-L2760

On a memory-limited box (Qwen4-35B-A3B, `-ctxcp 2`, one slot) a new chat after any other conversation re-processed the whole ~9.7k-token system/tools prefix (26 s); with the change below it restores the checkpoint and starts in 1.5 s. Happy to send it as a follow-up after this PR instead, if that is preferred.

<details>
<summary>change and measurement</summary>

```diff
         while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
             // make room for the new checkpoint, if needed
-            const auto & cur = *slot.prompt.checkpoints.front();
+            // keep the oldest checkpoint while there is another one to drop: it sits at the first user message, the end
+            // of the system/tools prefix that a new conversation shares, and a recurrent state cannot be rewound to it
+            auto it = slot.prompt.checkpoints.begin();
+            if (slot.prompt.checkpoints.size() > 1) {
+                ++it;
+            }
+            const auto & cur = **it;
 
             SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                     cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
 
-            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
+            slot.prompt.checkpoints.erase(it);
         }
```

Setup: a96a04da0, Vulkan (AMD gfx1013 iGPU), Qwen4-35B-A3B, `-np 1 -c 131072 -ctxcp 2 -cram 0`, client is a coding agent with a 9.7k-token system/tools prompt. Sequence: new chat, then another conversation (about 6k new tokens), then a new chat. Wall time of the last request: 25.8 s before, 1.5 s after. Before, the log shows `erasing old context checkpoint (... n_tokens = 9745 ...)` during the second conversation.

Not tested: `-np > 1`, and the pytest server suite.

</details>

_Written with Claude Opus 5.5_
