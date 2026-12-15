"""Adds a Vulkan implementation of ggml_internal_top_k_rows (qwen4exp QSA row lists) to a llama.cpp tree.
Usage: python3 -I apply.py LLAMA_CPP_DIR SHADER_FILE"""
import sys, shutil, os

root, shader = sys.argv[1], sys.argv[2]
vk = os.path.join(root, "ggml/src/ggml-vulkan")

def patch(path, anchor, text, after=True):
    p = os.path.join(vk, path)
    s = open(p).read()
    if "top_k_rows" in text and text.strip() in s:
        print("already:", path); return
    assert s.count(anchor) == 1, (path, anchor[:60], s.count(anchor))
    s = s.replace(anchor, anchor + text if after else text + anchor)
    open(p, "w").write(s)
    print("patched:", path)

shutil.copy(shader, os.path.join(vk, "vulkan-shaders/top_k_rows.comp"))

patch("vulkan-shaders/vulkan-shaders-gen.cpp",
      '    string_to_spv("top_k_mask_f32", "top_k_mask.comp", {{"MASK_TYPE", "uint"}});\n',
      '    string_to_spv("top_k_rows_i32", "top_k_rows.comp", {{"OUT_TYPE", "int"}, {"OUT_I32", "1"}});\n'
      '    string_to_spv("top_k_rows_f16", "top_k_rows.comp", {{"OUT_TYPE", "uint16_t"}});\n'
      '    string_to_spv("top_k_rows_f32", "top_k_rows.comp", {{"OUT_TYPE", "uint"}});\n'
      '    string_to_spv("top_k_rows_grouped_i32", "top_k_rows.comp", {{"OUT_TYPE", "int"}, {"OUT_I32", "1"}, {"GROUPED", "1"}});\n'
      '    string_to_spv("top_k_rows_grouped_f16", "top_k_rows.comp", {{"OUT_TYPE", "uint16_t"}, {"GROUPED", "1"}});\n'
      '    string_to_spv("top_k_rows_grouped_f32", "top_k_rows.comp", {{"OUT_TYPE", "uint"}, {"GROUPED", "1"}});\n')

patch("ggml-vulkan-types.h",
      "    vk_pipeline pipeline_top_k_mask_f32;\n",
      "    vk_pipeline pipeline_top_k_rows[2][3]; // [grouped][i32, f16, f32]\n")

patch("ggml-vulkan-push-constants.h",
      "struct vk_op_top_k_mask_push_constants {\n",
      """struct vk_op_top_k_rows_push_constants {
    uint32_t n_kv, n_group, n_res, n_top, n_pick, n_blk, n_extra, flags, ninf;
    uint32_t ne1, ne2, n_grp1, dne1, dne2;
    uint32_t sd1, sd2, sd3, sk1, sk2, sk3, ss1, ss2, ss3, sb1, se1, se2, se3;
    uint32_t k_offset, s_offset, b_offset, e_offset, d_offset;
};

""", after=False)

patch("ggml-vulkan.cpp",
      '    ggml_vk_create_pipeline(device, device->pipeline_top_k_mask_f32, "top_k_mask_f32", top_k_mask_f32_len, top_k_mask_f32_data, "main", 6, sizeof(vk_op_top_k_mask_push_constants), {1, 1, 1}, {top_k_mask_wg}, 1);\n',
      '''    ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[0][0], "top_k_rows_i32", top_k_rows_i32_len, top_k_rows_i32_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
    ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[0][1], "top_k_rows_f16", top_k_rows_f16_len, top_k_rows_f16_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
    ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[0][2], "top_k_rows_f32", top_k_rows_f32_len, top_k_rows_f32_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
    if (device->properties.limits.maxComputeSharedMemorySize >= 12288*4 + 256*4) {
        ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[1][0], "top_k_rows_grouped_i32", top_k_rows_grouped_i32_len, top_k_rows_grouped_i32_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
        ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[1][1], "top_k_rows_grouped_f16", top_k_rows_grouped_f16_len, top_k_rows_grouped_f16_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
        ggml_vk_create_pipeline(device, device->pipeline_top_k_rows[1][2], "top_k_rows_grouped_f32", top_k_rows_grouped_f32_len, top_k_rows_grouped_f32_data, "main", 5, sizeof(vk_op_top_k_rows_push_constants), {1, 1, 1}, {256}, 1);
    }
''')

patch("ggml-vulkan.cpp",
      "void ggml_vk_top_k_mask(ggml_backend_vk_context * ctx, vk_context& subctx, ggml_tensor * dst) {\n",
      '''static bool ggml_vk_is_top_k_rows(const ggml_tensor * op) {
    const char * id = op->op == GGML_OP_CUSTOM ? ggml_internal_op_id(op) : nullptr;
    return id != nullptr && strcmp(id, "ggml_internal_top_k_rows") == 0;
}

static int ggml_vk_top_k_rows_type_idx(ggml_type t) {
    return t == GGML_TYPE_I32 ? 0 : t == GGML_TYPE_F16 ? 1 : t == GGML_TYPE_F32 ? 2 : -1;
}

// see ggml_compute_forward_top_k_rows; strides are in elements
static void ggml_vk_top_k_rows(ggml_backend_vk_context * ctx, vk_context& subctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const uint32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const uint32_t n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const uint32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const uint32_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const bool     grouped = n_group > 1;

    vk_pipeline pipeline = ctx->device->pipeline_top_k_rows[grouped][ggml_vk_top_k_rows_type_idx(dst->type)];
    GGML_ASSERT(pipeline != nullptr);
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);

    const vk_subbuffer k_buf = ggml_vk_tensor_subbuffer(ctx, top_k, true);
    const vk_subbuffer s_buf = score  ? ggml_vk_tensor_subbuffer(ctx, score,  true) : k_buf;
    const vk_subbuffer b_buf = blocks ? ggml_vk_tensor_subbuffer(ctx, blocks, true) : k_buf;
    const vk_subbuffer e_buf = extra  ? ggml_vk_tensor_subbuffer(ctx, extra,  true) : k_buf;
    const vk_subbuffer d_buf = ggml_vk_tensor_subbuffer(ctx, dst, true);

    auto nb = [](const ggml_tensor * t, int i) -> uint32_t { return t ? (uint32_t)(t->nb[i] / ggml_type_size(t->type)) : 0u; };
    auto off = [&](const ggml_tensor * t) -> uint32_t { return t ? get_misalign_bytes(ctx, t) / (uint32_t)ggml_type_size(t->type) : 0u; };

    const vk_op_top_k_rows_push_constants pc = {
        n_kv, n_group, (uint32_t)dst->ne[0], (uint32_t)top_k->ne[0], n_pick,
        blocks ? (uint32_t)blocks->ne[0] : 1u, extra ? (uint32_t)extra->ne[0] : 0u,
        (score ? 1u : 0u) | (blocks ? 2u : 0u),
        dst->type == GGML_TYPE_F16 ? 0xFC00u : 0xFF800000u,
        (uint32_t)top_k->ne[1], (uint32_t)top_k->ne[2], n_grp1, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
        nb(dst, 1), nb(dst, 2), nb(dst, 3),
        nb(top_k, 1), nb(top_k, 2), nb(top_k, 3),
        nb(score, 1), nb(score, 2), nb(score, 3),
        nb(blocks, 1),
        nb(extra, 1), nb(extra, 2), nb(extra, 3),
        off(top_k), off(score), off(blocks), off(extra), off(dst),
    };

    if (grouped) {
        const uint32_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { k_buf, s_buf, b_buf, e_buf, d_buf }, pc, { n_groups, 1, 1 });
    } else {
        const uint32_t n_rows   = dst->ne[1]*dst->ne[2]*dst->ne[3];
        const uint32_t n_chunks = (dst->ne[0] + 255)/256;
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { k_buf, s_buf, b_buf, e_buf, d_buf }, pc, { n_rows, n_chunks, 1 });
    }
}

''', after=False)

patch("ggml-vulkan.cpp",
      "    case GGML_OP_TOP_K_MASK:\n        ggml_vk_top_k_mask(ctx, compute_ctx, node);\n\n        break;\n",
      "\n    case GGML_OP_CUSTOM:\n        GGML_ASSERT(ggml_vk_is_top_k_rows(node));\n        ggml_vk_top_k_rows(ctx, compute_ctx, node);\n\n        break;\n")

patch("ggml-vulkan.cpp",
      "        case GGML_OP_TOP_K_MASK:\n            {\n                const ggml_tensor * mask = op->src[0];\n",
      '''        case GGML_OP_CUSTOM:
            {
                if (!ggml_vk_is_top_k_rows(op)) {
                    return false;
                }
                const ggml_tensor * top_k  = op->src[0];
                const ggml_tensor * score  = op->src[1];
                const ggml_tensor * blocks = op->src[2];
                const ggml_tensor * extra  = op->src[3];
                const int ti = ggml_vk_top_k_rows_type_idx(op->type);
                if (ti < 0 || !top_k || top_k->type != GGML_TYPE_I32 ||
                    (score && score->type != GGML_TYPE_F32) || (blocks && blocks->type != GGML_TYPE_I32) || (extra && extra->type != GGML_TYPE_I32)) {
                    return false;
                }
                // innermost dimension contiguous everywhere; blocks is 2D
                for (const ggml_tensor * t : { top_k, score, blocks, extra, (const ggml_tensor *) op }) {
                    if (t && t->nb[0] != ggml_type_size(t->type)) {
                        return false;
                    }
                }
                if (blocks && (blocks->ne[2] != 1 || blocks->ne[3] != 1)) {
                    return false;
                }
                const int64_t n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
                const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 0);
                const auto & max_wg = device->properties.limits.maxComputeWorkGroupCount;
                if (n_group > 1) {
                    const int64_t n_groups = (top_k->ne[1] + n_group - 1)/n_group*top_k->ne[2]*top_k->ne[3];
                    return n_group <= 8 && n_pick <= 4*12288 && n_groups <= max_wg[0] && device->pipeline_top_k_rows[1][ti] != nullptr;
                }
                return n_group == 1 && top_k->ne[0] <= 1024 && ggml_nrows(op) <= max_wg[0] && (op->ne[0] + 255)/256 <= max_wg[1];
            }
''', after=False)
print("done")
