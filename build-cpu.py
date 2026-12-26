"""Relink graph and validator translation units against the pinned Makefiles build."""
import os
from pathlib import Path
import shlex
import subprocess

root = Path(os.environ.get('LOYAL_HOME', Path.home()/'local-ai/loyal-x2')).resolve()
src = root/'llama.cpp'
build = src/'build/src'
meta = build/'CMakeFiles/llama.dir'
out = root/'experimental'
out.mkdir(exist_ok=True)
code = (src/'src/llama-graph.cpp').read_text()
anchor = '    if (t.signs && !hdmd->signs_after) {'
mul = 'ggml_mul_mat_ext(ctx0, w, cur_mm, get_weight_scale(w), get_input_scale(w))'
if code.count(anchor)!=1 or code.count(mul)!=1:
    raise SystemExit('Expected the pinned Loyal graph')
code = code.replace(anchor, '''    if (loyal::enabled("LOYAL_FWHT") && hdmd->signs_after && t.signs &&
            t.rot->ne[0]==1024 && x->ne[0]%1024==0 && x->type==GGML_TYPE_F32 &&
            t.signs->type==GGML_TYPE_F32 && t.signs->ne[0]==x->ne[0] && ggml_is_contiguous(x)) {
        x=ggml_map_custom2(ctx0,x,t.signs,loyal::transform,GGML_N_TASKS_MAX,nullptr);
        res->set_hdmd_input(cur,t.rot,x);
        return x;
    }
''' + anchor).replace(mul,mul.replace('ggml_mul_mat_ext','loyal::matmul'))
(out/'graph.cpp').write_text('#include "graph.hpp"\n'+code)
flags = []
for line in (meta/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):
        flags.extend(shlex.split(line.split('=',1)[1]))
link = shlex.split((meta/'link.txt').read_text())
subprocess.run([link[0],*flags,'-march=armv8.7-a+dotprod+i8mm','-I'+str(Path(__file__).resolve().parent/'kernels'),
                '-c',out/'graph.cpp','-o',out/'graph.o'],cwd=build,check=True)
link[link.index('CMakeFiles/llama.dir/llama-graph.cpp.o')] = out/'graph.o'
validator = (src/'src/llama-context.cpp').read_text()
guard = '        if (!transformed) {'
if validator.count(guard) != 1:
    raise SystemExit('Expected the pinned Loyal validator')
validator = validator.replace(guard, """        extern bool loyal_fused_input(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *);
        if (!transformed && !loyal_fused_input(unwrap(node->src[1]), it->second.signs, it->second.rot)) {""")
(out/'context.cpp').write_text(validator)
subprocess.run([link[0], *flags, '-c', out/'context.cpp', '-o', out/'context.o'], cwd=build, check=True)
link[link.index('CMakeFiles/llama.dir/llama-context.cpp.o')] = out/'context.o'
link[link.index('-o')+1] = out/'libllama.so.1'
subprocess.run([a for a in link if not str(a).startswith('-Wl,--dependency-file=')],cwd=build,check=True)
