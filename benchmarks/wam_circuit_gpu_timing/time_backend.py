import sys,json,time,re; sys.path[:0]=['src/unifyweaver/targets','scripts']
import jax, jax.numpy as jnp, numpy as np
from wam_circuit_py.jax_circuit_jit import *
from wam_circuit_py.jax_circuit_jit import _pack_state,_call_compiled
from wam_circuit_py.jax_backend import JaxBackend
case=[c for c in map(json.loads,open(sys.argv[1])) if c['name']==sys.argv[2]][0]; plat=jax.devices()[0].platform
eng=compile_whole_circuit(case); args=_pack_state(load_circuit_state(case,backend=JaxBackend()),eng.enc)
def once():
    t=time.perf_counter(); o=_call_compiled(eng.compiled,*args); jax.block_until_ready(o); return 1000*(time.perf_counter()-t)
first=once(); ts=[]; t0=time.time()
while len(ts)<(1 if first>15000 else 3) or (len(ts)<15 and time.time()-t0<15): ts.append(once())
ok=states_equal(eng.run(),case['expected'])
r=dict(case=case['name'],platform=plat,ops=case['op_count'],depth=case['lowered_depth'],ticks=case.get('ticks_per_invocation_oracle'),budget=case['budget'],slots=len(eng.enc.slot_names),compile_ms=eng.jit_compile_ms,first_ms=first,warm_median_ms=float(np.median(ts)),warm_min_ms=min(ts),runs=len(ts),us_per_op=1000*float(np.median(ts))/case['op_count'],matches_expected=bool(ok))
if plat=='gpu': r['peak_gpu_mib']=jax.devices()[0].memory_stats()['peak_bytes_in_use']/2**20
print('RESULT '+json.dumps(r))
