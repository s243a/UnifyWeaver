import sys,json,glob,gzip,collections,time; sys.path[:0]=['src/unifyweaver/targets']
import jax
from wam_circuit_py.jax_circuit_jit import *
from wam_circuit_py.jax_circuit_jit import _pack_state,_call_compiled
from wam_circuit_py.jax_backend import JaxBackend
case=[c for c in map(json.loads,open(sys.argv[1])) if c['name']=='nested_calls_serial_1'][0]
case=dict(case); K=int(sys.argv[3]); case['ops']=case['ops'][:K]      # a prefix keeps the trace within its event limit
eng=compile_whole_circuit(case); args=_pack_state(load_circuit_state(case,backend=JaxBackend()),eng.enc)
jax.block_until_ready(_call_compiled(eng.compiled,*args)); t=time.perf_counter(); jax.block_until_ready(_call_compiled(eng.compiled,*args)); plain=time.perf_counter()-t
with jax.profiler.trace(sys.argv[2],create_perfetto_trace=False): jax.block_until_ready(_call_compiled(eng.compiled,*args))
f=sorted(glob.glob(sys.argv[2]+'/**/*.trace.json.gz',recursive=True))[-1]; ev=json.load(gzip.open(f))['traceEvents']
pid={e['pid']:e['args']['name'] for e in ev if e.get('name')=='process_name'}; tid={(e['pid'],e['tid']):e['args']['name'] for e in ev if e.get('name')=='thread_name'}
g=[e for e in ev if e.get('ph')=='X' and 'GPU' in pid.get(e['pid'],'') and 'Stream' in tid.get((e['pid'],e['tid']),'')]
kern=[e for e in g if 'mem' not in tid[(e['pid'],e['tid'])].lower() or 'Compute' in tid[(e['pid'],e['tid'])]]
by=collections.Counter(); dur=collections.Counter()
for e in g:
    n='memcpy/memset' if 'mem' in e['name'].lower() else 'kernel'; by[n]+=1; dur[n]+=e['dur']
api=collections.Counter(); ad=collections.Counter()
for e in ev:
    if e.get('ph')=='X' and e.get('name','').startswith('cu'): api[e['name']]+=1; ad[e['name']]+=e['dur']
mix=collections.Counter(o['op'] for o in case['ops'])
print('RESULT',json.dumps(dict(ops=len(case['ops']),mix=mix,untraced_ms=1000*plain,gpu_events=by,gpu_busy_ms={k:v/1000 for k,v in dur.items()},host_api_calls=dict(api.most_common(8)),host_api_ms={k:round(v/1000,1) for k,v in ad.most_common(6)},total_events=len(ev))))
