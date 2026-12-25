"""Produce benchmark-only probe sources. Never included in production."""
from pathlib import Path as P
from shutil import copytree,ignore_patterns
import sys
def sub(s,old,new):
    assert s.count(old)==1,(old,s.count(old))
    return s.replace(old,new)
def generate(name):
    src=P("head/hopper")
    dst=P(name)/'hopper'
    copytree(src,dst,ignore=ignore_patterns('build','__pycache__','*.so'),dirs_exist_ok=True)
    def edit(f,old,new):
        p=dst/f
        p.write_text(sub(p.read_text(),old,new))
    if name in ('probe','early','each'):
        api='flash_api.cpp'
        launch='flash_bwd_launch_template.h'
        main='mainloop_bwd_sm80.hpp'
        pre='''
    char const* setting = std::getenv("SWA_TEST");
    auto mode = [&](char const* value) { return setting && std::strcmp(setting, value) == 0; };
    bool const trace145 = std::getenv("SWA_TRACE") != nullptr;
'''
        k='    bool const raw_local_dq = local_dq.stripe_shift == D256LocalDqWorkspace::RawContributions;'
        edit(api,k,pre+'''
    if (ordered_hd256) {
        if (mode("ordered") || mode("reverse") || mode("fused") || mode("separate")
                || mode("keyfirst") || mode("rect") || mode("packkey") || mode("packio")) {
            local_dq = {};
            reverse_q = mode("reverse") || mode("rect") || mode("packkey") || mode("packio");
            interleave_keys = reverse_q && is_varlen && packed_contention;
            fuse_kv = mode("fused");
            TORCH_CHECK(!fuse_kv || (ordered_window && group > 1 && q_type == torch::kBFloat16));
        } else if (mode("stripe") || mode("raw")) {
            TORCH_CHECK(ordered_window && q_type == torch::kBFloat16 && left >= 0 && right >= 0);
            reverse_q = interleave_keys = fuse_kv = false;
            if (mode("stripe") && right == 0 && rows(left) <= m_blocks) {
                int const slots = D256LocalDqWorkspace::short_slots_before(n_blocks, m_blocks, int(rows(left)));
                TORCH_CHECK(slots > 0 && q_heads * slots <= 880);
                local_dq = {nullptr, 0, 0, int(rows(left)), slots};
            }
            TORCH_CHECK(local_dq.slots_per_boundary > 0 &&
                (mode("raw") == (local_dq.stripe_shift == D256LocalDqWorkspace::RawContributions)));
        }
    }
'''+k+'''
    if (trace145) std::fprintf(stderr, "PLAN mode=%s rev=%d stripe=%d slots=%d fuse=%d group=%d n=%d m=%d workers=%ld\\n",
           setting, int(reverse_q),local_dq.stripe_shift,local_dq.slots_per_boundary,
           int(fuse_kv && !raw_local_dq && !reverse_q),group,n_blocks,m_blocks,long(workers));''')
        edit(api,'} else if (reverse_q && is_varlen && num_heads_k != num_heads) {','} else if (reverse_q && is_varlen && num_heads_k != num_heads && !mode("packio")) {')
        edit(api,'if (!(reverse_q && is_varlen)) { dk_semaphore.zero_(); }','if (!(reverse_q && is_varlen) || mode("packio")) { dk_semaphore.zero_(); }')
        edit(launch,'    // Only HD256 instantiations need',pre+'    // Only HD256 instantiations need')
        edit(launch,'            using Packed = flash::FlashAttnBwdPreprocessPackedKv<PreprocessKernel>;', '''            if (mode("packio")) {
                cutlass::kernel_launch<PreprocessKernel>(grid_m, PreprocessKernel::MaxThreadsPerBlock, PreprocessKernel::SharedStorageSize, stream, preprocess_params, false);
            } else {
            using Packed = flash::FlashAttnBwdPreprocessPackedKv<PreprocessKernel>;''')
        edit(launch,'stream, packed, false /*launch_with_pdl*/);','stream, packed, false /*launch_with_pdl*/);\n            }')
        edit(launch,'bool const compact = is_varlen_k && packed_n <= 65535','''bool const compact = !mode("rect") && !mode("packkey") && is_varlen_k && packed_n <= 65535''')
        edit(launch,'    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);','''    if constexpr (OrderedWindow && !RawLocalDq) {
        auto& ord = kernel_params.scheduler;
        if (mode("keyfirst") || mode("packkey")) {
            ord.stripe_tiles=0; ord.batch_first=false; ord.group_k_tiles=false;
            ord.key_first=true; ord.wide_tiles=false; ord.packed_tiles=0; ord.packed_group=1;
        }
        if (trace145) std::fprintf(stderr,"GRID keyfirst=%d batchfirst=%d grouped=%d wide=%d compact=%d pgroup=%d\\n",
             int(ord.key_first),int(ord.batch_first),int(ord.group_k_tiles),int(ord.wide_tiles),ord.packed_tiles,ord.packed_group);
    }
    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);''')
        edit(launch,'bool const joint = ReverseQ && Varlen && GQA','bool const joint = !mode("packio") && ReverseQ && Varlen && GQA')
        edit(launch,'    if (!joint) {','    if (trace145) std::fprintf(stderr,"POST joint=%d compactq=%d\\n",int(joint),int(compact_q));\n    if (!joint) {')
        edit(launch,'if (params.b <= 65535 / 2 && (RawLocalDq','if (!mode("separate") && params.b <= 65535 / 2 && (RawLocalDq')
        if name=='early':
            edit(main,'constexpr bool WaitAfterMma = WaitLocalDq','constexpr bool WaitAfterMma = false && WaitLocalDq')
        if name=='each':
            edit(main,'return FusedLocalKv || ReverseQ || !use_local_cursor','return true || FusedLocalKv || ReverseQ || !use_local_cursor')
for n in sys.argv[1:]: generate(n)
