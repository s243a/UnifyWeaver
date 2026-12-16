"""mode interp: the repo's scan interpreter under vmap (its per-call error callback replaced by returning the flag).
mode line: straight-line jnp, no interpreter."""
import sys,json,time; S,mode,name=sys.argv[1:4]; BS=[int(x) for x in sys.argv[4].split(",")]; sys.argv=[sys.argv[0],S]; exec(open(S+'/generate_step.py').read().split("if __name__=='__main__':")[0])
import jax,jax.numpy as jnp; jax.config.update('jax_enable_x64',True); plat=jax.devices()[0].platform
c=CASES[name+'_serial_1']; T,W,I,O=states(c); off,w,n=layout(c); I=np.array(I); O=np.array(O); K=len(I)
def timed(f,a,cap):
    ts=[]; t0=time.time()
    while len(ts)<2 or (len(ts)<30 and time.time()-t0<cap): t=time.perf_counter(); r=f(*a); jax.block_until_ready(r); ts.append(1e6*(time.perf_counter()-t))
    return r,float(np.median(ts)),len(ts)
for B in ([1,1024,16384] if mode=='interp' else BS):
    X=I[np.arange(B)%K]; Y=O[np.arange(B)%K]; res=dict(what='jax_'+mode,case=name,platform=plat,batch=B)
    if mode=='line':
        f=gen_jax(c); a=({t:jnp.asarray(X[:,k:k+m],jnp.int32) for t,(k,m) in off.items()},{x:jnp.asarray(X[:,k],jnp.int32) for x,k in w.items()})
    else:
        import wam_circuit_py.jax_circuit_jit as J
        from wam_circuit_py.jax_backend import JaxBackend
        J.jax.debug.callback=lambda *a,**k:None
        enc=J._encode_circuit(c); ap=jax.vmap(J._build_scan_apply(enc,len(enc.table_names),len(enc.slot_names))); t0_,s0=J._pack_state(load_circuit_state(c,backend=JaxBackend()),enc)
        sl=np.tile(np.asarray(s0),(B,1)); 
        for i,x in enumerate(enc.wire_names): sl[:,i]=X[:,w[x]]
        f=ap; a=(tuple(jnp.asarray(X[:,off[t][0]:off[t][0]+off[t][1]],jnp.float32) for t in enc.table_names),jnp.asarray(sl,jnp.float32))
    t=time.perf_counter(); g=jax.jit(f).lower(*a).compile(); res['compile_s']=time.perf_counter()-t
    r,us,k=timed(g,a,6); res.update(step_us=us,runs=k)
    if mode=='line': got=np.concatenate([np.asarray(r[0][t]) for t in off]+[np.asarray(r[1][x])[:,None] for x in w],1); res['inexact']=int(np.asarray(r[2]).sum())
    else: d=dict(zip(enc.table_names,r[0])); sl=np.asarray(r[1]); got=np.concatenate([np.asarray(d[t]) for t in off]+[sl[:,enc.wire_names.index(x)][:,None] for x in w],1)
    res['wrong_cells']=int((got!=Y).sum()); tx=g.as_text(); res['fusions_in_program']=tx.count(' fusion(')
    if plat=='gpu': res['peak_gpu_mib']=jax.devices()[0].memory_stats()['peak_bytes_in_use']/2**20
    print('RESULT '+json.dumps(res),flush=True)
