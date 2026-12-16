"""One full step circuit -> straight-line C/CUDA (gen) and straight-line jnp (gen_jax). Scratch experiment, timing only.
Same exactness rule as the JAX backend: values are int32, intermediates int64, anything outside +-2^24 sets `bad`."""
import sys,json,numpy as np; sys.path[:0]=['src/unifyweaver/targets']
from wam_circuit_py.evaluator import evaluate_ops,load_circuit_state
from wam_circuit_py.numpy_backend import NumpyBackend
S=sys.argv[1]; be=NumpyBackend(); CASES={c['name']:c for c in map(json.loads,open(S+'/cases.jsonl'))}
def states(case,n=12):
    """successive machine states and what one more step gives, from the repo's own evaluator"""
    st=load_circuit_state(case,backend=be); T=[t['name'] for t in case['decls']['tables']]; W=[w['name'] for w in case['decls']['wires']]
    flat=lambda s:[int(x) for t in T for x in s.snapshot(be)['tables'][t]]+[int(s.snapshot(be)['wires'][w]) for w in W]
    I,O=[],[]
    for _ in range(n):
        I.append(flat(st)); st=evaluate_ops(case['ops'],st,backend=be); O.append(flat(st))
    return T,W,I,O
def layout(case):
    off,k={},0
    for t in case['decls']['tables']: off[t['name']]=(k,t['size']); k+=t['size']
    w={x['name']:k+i for i,x in enumerate(case['decls']['wires'])}; return off,w,k+len(w)
def gen_c(case):
    off,w,n=layout(case); ids={}; L=[]
    def v(x):
        if isinstance(x,(int,float)): return str(int(x))
        return f"s[{w[x]}]" if x in w else f"v{ids[x]}"
    def b(e):
        if isinstance(e,(int,float)): return str(int(e!=0))
        if isinstance(e,str): return f"({v(e)}!=0)"
        o,a=e['op'],e['args']
        if o=='not': return f"(!{b(a[0])})"
        if o in('and','or'): return f"({b(a[0])}{'&' if o=='and' else '|'}{b(a[1])})"
        return f"({v(a[0])}{dict(eq='==',eq_round='==',neq='!=',ge='>=',gt='>',le='<=',lt='<')[o]}{v(a[1])})"
    for o in case['ops']:
        k=o['op']
        if k!='slot_assign':
            t=o['out']
            if t not in w and t not in ids: ids[t]=len(ids)
            d=v(t)
        if k=='affine':
            L.append(f"t={int(o['bias'])}LL;"+"".join(f"t+=ck({int(x['w'])}LL*{v(x['x'])},bad);ck(t,bad);" for x in o['terms'])+f"{d}=(int)t;")
        elif k=='reglu': L.append(f"{d}={v(o['gate'])}>0?(int)ck((long long){v(o['gate'])}*{v(o['val'])},bad):0;")
        elif k=='boolean': L.append(f"{d}={b(o['expr'])};")
        elif k=='index_read':
            a,m=off[o['table']]; L.append(f"x={v(o['index'])};in=(x>=0)&(x<{m});{d}=in?s[{a}+(in?x:0)]:0;if(!in&&s[{w['fail']}]!=1)s[{w['incomplete']}]=1;")
        elif k=='param': L.append(f"{d}={int(o['init'])};")
        elif k=='slot_assign': L.append(f"s[{off[o['table']][0]+int(o['index'])}]={v(o['value'])};")
    return n,"HD long long ck(long long z,int&bad){bad|=(z>16777216LL)|(z<-16777216LL);return z;}\nHD void step(int*s,int&bad){long long t;int x;bool in;\nint "+",".join(f"v{i}=0" for i in range(len(ids)))+";\n"+"\n".join(L)+"\n}\n"
def gen_jax(case):
    import jax,jax.numpy as jnp
    off,w,n=layout(case)
    def step(T,Wi):                              # T: name -> [B, size] int32; Wi: name -> [B] int32
        T,W,env=dict(T),dict(Wi),{}; B=next(iter(W.values())).shape[0]; bad=jnp.zeros(B,bool); LIM=2**24
        v=lambda x:jnp.full(B,int(x),jnp.int32) if isinstance(x,(int,float)) else (W[x] if x in W else env[x])
        def bl(e):
            if isinstance(e,(int,float)): return jnp.full(B,e!=0)
            if isinstance(e,str): return v(e)!=0
            o,a=e['op'],e['args']
            if o=='not': return ~bl(a[0])
            if o=='and': return bl(a[0])&bl(a[1])
            if o=='or': return bl(a[0])|bl(a[1])
            p,q=v(a[0]),v(a[1]); return dict(eq=p==q,eq_round=p==q,neq=p!=q,ge=p>=q,gt=p>q,le=p<=q,lt=p<q)[o]
        for o in case['ops']:
            k=o['op']
            if k=='affine':
                t=jnp.full(B,int(o['bias']),jnp.int64)
                for x in o['terms']: p=int(x['w'])*v(x['x']).astype(jnp.int64); t=t+p; bad|=(abs(p)>LIM)|(abs(t)>LIM)
                r=t.astype(jnp.int32)
            elif k=='reglu': g=v(o['gate']); p=g.astype(jnp.int64)*v(o['val']); bad|=(g>0)&(abs(p)>LIM); r=jnp.where(g>0,p,0).astype(jnp.int32)
            elif k=='boolean': r=bl(o['expr']).astype(jnp.int32)
            elif k=='index_read':
                x=v(o['index']); t=T[o['table']]; m=t.shape[1]; i=(x>=0)&(x<m); r=jnp.where(i,jnp.take_along_axis(t,jnp.clip(x,0,m-1)[:,None],1)[:,0],0)
                W['incomplete']=jnp.where(~i&(W['fail']!=1),1,W['incomplete'])
            elif k=='param': r=jnp.full(B,int(o['init']),jnp.int32)
            else: T[o['table']]=T[o['table']].at[:,int(o['index'])].set(v(o['value'])); continue
            if o['out'] in W: W[o['out']]=r
            else: env[o['out']]=r
        return T,W,bad
    return step
MAIN=r'''
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <algorithm>
#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD static inline
#endif
@CODE@
const int N=@N@,K=@K@; int IN[K][N]=@IN@; int OUT[K][N]=@OUT@;
typedef std::chrono::steady_clock C; double us(C::time_point a){return std::chrono::duration<double,std::micro>(C::now()-a).count();}
double med(std::vector<double>&v){std::sort(v.begin(),v.end());return v[v.size()/2];}
#ifdef __CUDACC__
__global__ void kern(const int*in,int*out,int*bad,int B,int steps){int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=B)return;int s[N];for(int i=0;i<N;i++)s[i]=in[(size_t)i*B+b];int e=0;for(int k=0;k<steps;k++)step(s,e);for(int i=0;i<N;i++)out[(size_t)i*B+b]=s[i];bad[b]=e;}
__global__ void nop(int*x){if(x)x[threadIdx.x]=0;}
int main(){ {std::vector<double>v;nop<<<1,1>>>(0);cudaDeviceSynchronize();for(int i=0;i<300;i++){auto a=C::now();nop<<<1,1>>>(0);cudaDeviceSynchronize();v.push_back(us(a));}printf("{\"what\":\"empty_launch_synced\",\"us\":%.2f}\n",med(v));
 auto a=C::now();for(int i=0;i<5000;i++)nop<<<1,1>>>(0);cudaDeviceSynchronize();printf("{\"what\":\"empty_launch_queued\",\"us\":%.2f}\n",us(a)/5000);}
 for(int B:{1,64,1024,16384,131072,1048576}){size_t z=(size_t)N*B*4;if(2*z>3200000000ull)break;int*h=(int*)malloc(z),*in,*out,*bad;for(int i=0;i<N;i++)for(int b=0;b<B;b++)h[(size_t)i*B+b]=IN[b%K][i];
  cudaMalloc(&in,z);cudaMalloc(&out,z);cudaMalloc(&bad,4*(size_t)B);cudaMemcpy(in,h,z,cudaMemcpyHostToDevice);int bs=128,g=(B+bs-1)/bs;kern<<<g,bs>>>(in,out,bad,B,1);if(cudaDeviceSynchronize()!=cudaSuccess||cudaGetLastError()!=cudaSuccess){printf("{\"what\":\"fused_kernel\",\"batch\":%d,\"error\":1}\n",B);break;}
  std::vector<double>v;for(int i=0;i<(B>100000?15:200);i++){auto a=C::now();kern<<<g,bs>>>(in,out,bad,B,1);cudaDeviceSynchronize();v.push_back(us(a));}
  cudaMemcpy(h,out,z,cudaMemcpyDeviceToHost);long w=0;for(int i=0;i<N;i++)for(int b=0;b<B;b++)w+=h[(size_t)i*B+b]!=OUT[b%K][i];std::vector<int>e(B);cudaMemcpy(e.data(),bad,4*(size_t)B,cudaMemcpyDeviceToHost);long be=0;for(int x:e)be+=x;
  std::vector<double>u;for(int i=0;i<(B>100000?5:30);i++){auto a=C::now();kern<<<g,bs>>>(in,out,bad,B,100);cudaDeviceSynchronize();u.push_back(us(a));}
  size_t fr,to;cudaMemGetInfo(&fr,&to);printf("{\"what\":\"fused_kernel\",\"batch\":%d,\"step_us\":%.2f,\"step_us_100_in_one_launch\":%.3f,\"wrong_cells\":%ld,\"inexact\":%ld,\"state_mib\":%.1f}\n",B,med(v),med(u)/100,w,be,(2*z+4.0*B)/1048576);fflush(stdout);
  cudaFree(in);cudaFree(out);cudaFree(bad);free(h);}}
#else
#include <thread>
int main(){for(int B:{1,64,1024,16384,131072}){std::vector<int>in((size_t)N*B),o((size_t)N*B);for(int b=0;b<B;b++)for(int i=0;i<N;i++)in[(size_t)b*N+i]=IN[b%K][i];
 for(int th:{1,8}){if(th>1&&B<1024)continue;auto run=[&](int lo,int hi){for(int b=lo;b<hi;b++){int s[N],e=0;for(int i=0;i<N;i++)s[i]=in[(size_t)b*N+i];step(s,e);if(e)abort();for(int i=0;i<N;i++)o[(size_t)b*N+i]=s[i];}};
 std::vector<double>v;int R=B>10000?9:(B>100?200:2000);for(int r=0;r<R;r++){auto a=C::now();if(th==1)run(0,B);else{std::vector<std::thread>t;for(int k=0;k<th;k++)t.emplace_back(run,(long)B*k/th,(long)B*(k+1)/th);for(auto&x:t)x.join();}v.push_back(us(a));}
 long w=0;for(int b=0;b<B;b++)for(int i=0;i<N;i++)w+=o[(size_t)b*N+i]!=OUT[b%K][i];printf("{\"what\":\"cpu_cpp\",\"threads\":%d,\"batch\":%d,\"step_us\":%.3f,\"wrong_cells\":%ld}\n",th,B,med(v),w);fflush(stdout);}}}
#endif
'''
if __name__=='__main__':
    for nm in('nested_calls','straight_writes','compound_pdl'):
        c=CASES[nm+'_serial_1']; T,W,I,O=states(c); n,code=gen_c(c); arr=lambda A:"{"+",".join("{"+",".join(map(str,r))+"}" for r in A)+"}"
        src=MAIN.replace('@CODE@',code).replace('@N@',str(n)).replace('@K@',str(len(I))).replace('@IN@',arr(I)).replace('@OUT@',arr(O))
        for x in('cu','cpp'): open(f'{S}/{nm}.{x}','w').write(src)
        print(nm,'cells',n,'ops',len(c['ops']),'distinct states',len(set(map(tuple,I))),'of',len(I))
