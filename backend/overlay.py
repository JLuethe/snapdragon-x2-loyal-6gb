"""Generate a dedicated single-device CPU + TQ1_0 backend from the pinned sources."""
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
g=Path(sys.argv[1])/'ggml'
dst=root/'build/loyal-ggml'
h=dst/'src/ggml-hexagon'
if not dst.exists():
    shutil.copytree(g,dst)
else:
    shutil.copytree(g/'src/ggml-hexagon',h,dirs_exist_ok=True)

def replace(name,anchor,text):
    path=h/name
    data=path.read_text()
    if data.count(anchor)!=1:
        raise ValueError((name,anchor))
    path.write_text(data.replace(anchor,text))

shutil.copy(root/'kernels/hvx.cpp',h/'htp/loyal.cc')
shutil.copy(root/'backend/dispatch.inc',h/'htp')
shutil.copy(root/'rpc/resident.hpp',h)
subprocess.run(['patch','-s','-p1','-i',root/'rpc/resident.patch'],cwd=h,check=True)
replace('htp/htp-ops.h','    HTP_TYPE_Q2_0    = 42,','    HTP_TYPE_TQ1_0  = 34,\n    HTP_TYPE_Q2_0    = 42,')
replace('htp/htp-tensor.h','case HTP_TYPE_Q2_0:   return (ne00 / 64) * 18;',
        'case HTP_TYPE_TQ1_0: return (ne00 / 256) * 54;\n        case HTP_TYPE_Q2_0:   return (ne00 / 64) * 18;')
# Only the TQ1_0 dispatcher and the upstream queue/fence infrastructure are
# needed. Give this skel its own name to prevent stock backend mixups.
cm=(h/'htp/CMakeLists.txt').read_text()
replace('htp/CMakeLists.txt',cm[cm.index('    matmul-ops.c'):cm.index(')\n',cm.index('    matmul-ops.c'))],'    loyal.cc\n')
replace('htp/CMakeLists.txt','set(HTP_LIB ggml-htp-', 'set(HTP_LIB loyal-htp-')
replace('ggml-hexagon.cpp','prefix + "libggml-htp-v"', 'prefix + "libloyal-htp-v"')
replace('htp/cmake-toolchain.cmake',' -flto ',' ')
main=(h/'htp/main.c').read_text()
replace('htp/main.c',main[main.index('static int execute_op('):main.index('static inline bool reuse_buf(')],'''#include "dispatch.inc"
static int execute_op(struct htp_ops_context *octx) {
    switch(octx->op) {
        case HTP_OP_MDEV_GROUP: return op_mdev_group(octx);
        case HTP_OP_FENCE: return op_fence(octx);
        case HTP_OP_MUL_MAT: return loyal_dispatch(octx);
        default: return HTP_STATUS_NO_SUPPORT;
    }
}
''')
anchor='static bool htp_kparams_solve_matmul('
replace('htp-kparams.cpp',anchor,'''static bool loyal_params(const ggml_hexagon_session *sess,const ggml_tensor *w,
                         const ggml_tensor *x,const ggml_tensor *y,htp_mm_kernel_params *kp) {
    if(!x || !y || y->op!=GGML_OP_MUL_MAT || x->type!=GGML_TYPE_F32 || y->type!=GGML_TYPE_F32 ||
       ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1) ||
       !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
       !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
       w->ne[0]<=0 || w->ne[0]%256 || w->ne[0]>17408 || w->ne[1]<=0 || w->ne[1]>17408 ||
       x->ne[1]<=0 || x->ne[1]>512 || x->ne[0]!=w->ne[0] ||
       y->ne[0]!=w->ne[1] || y->ne[1]!=x->ne[1]) return false;
    *kp={};
    kp->n_hvx=htp_session_n_hvx(sess);
    kp->vtcm_size=(w->ne[0]/256)*292;
    return kp->n_hvx && size_t(kp->vtcm_size)<=htp_session_vtcm_size(sess);
}

'''+anchor)
a='    if (!htp_matmul_check_types(src0, src1, dst)) {\n        return false;\n    }'
replace('htp-kparams.cpp',a,'''    if(src0->type==GGML_TYPE_TQ1_0) return loyal_params(sess,src0,src1,dst,kparams);
'''+a)
a='    if (tmp.opcode == HTP_OP_MUL_MAT || tmp.opcode == HTP_OP_MUL_MAT_ID) {'
replace('htp-kparams.cpp',a,'''    if(src0 && src0->type==GGML_TYPE_TQ1_0)
        return tmp.opcode==HTP_OP_MUL_MAT && loyal_params(sess,src0,src1,dst,tmp.kparams<htp_mm_kernel_params>());
'''+a)
a='static bool ggml_backend_hexagon_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {'
replace('ggml-hexagon.cpp',a,a+'''
    static_assert((int)HTP_TYPE_TQ1_0==(int)GGML_TYPE_TQ1_0);
    if(!ggml_op_is_empty(op->op) && !ggml_is_empty(op) &&
       (opt_dma64 || opt_opfusion || opt_oplower || op->op!=GGML_OP_MUL_MAT ||
        !op->src[0] || op->src[0]->type!=GGML_TYPE_TQ1_0)) return false;''')
# A completion record from the DSP response is required for each HTP trial.
anchor='    uint32_t op_usec = pd.usecs;'
replace('ggml-hexagon.cpp',anchor,'''    if (node.opcode==HTP_OP_MUL_MAT && !node.inputs.empty() && node.inputs[0]->type==GGML_TYPE_TQ1_0) {
        fprintf(stderr, "LOYAL_DSP %s %u %u\\n", node.inputs[0]->name, pd.usecs, pd.cycles_stop-pd.cycles_start);
    }
'''+anchor)

# Separate host memcpy and registration costs from DSP profile records.
target = h/'ggml-hexagon.cpp'
source = '#include <chrono>\n' + target.read_text()
for kind, stmt in [('upload','memcpy((char *) tensor->data + offset, data, size);'),
                   ('download','memcpy(data, (const char *) tensor->data + offset, size);'),
                   ('map','int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);'),
                   ('unmap','fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size());')]:
    assert stmt in source
    amount = 'size()' if kind in ('map','unmap') else 'size'
    timed = 'auto loyal_start = std::chrono::steady_clock::now();\n' + stmt
    timed += f'''
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-loyal_start).count();
    if (opt_profile) fprintf(stderr, "LOYAL_IO {kind} %zu %lld\\n", size_t({amount}), (long long)ns);'''
    source = source.replace(stmt,timed)
target.write_text(source)
