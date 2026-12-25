#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One straight-line kernel per sentence with shared sub-results: a chart of counts.

Hand-built Circuit IR, not output of the row lowerer. Every noun phrase is
computed once per span and every sentence prefix once per end position, so
the kernel holds numbers of parses instead of one branch per parse. With
``marg`` it also outputs, for each noun-phrase slot and span, how many
complete parses use it. Every row is compared with SWI-Prolog's phrase/2.
"""
import random
from toy_grammar import *
G16=16777216
class B:
    def __init__(s): s.ops=[];s.w=[];s.memo={}
    def new(s,g): n=f"w{len(s.w)}"; s.w.append((n,g)); return n
    def emit(s,key,g,mk):
        if key not in s.memo: o=s.new(g); s.ops.append(dict(mk,out=o)); s.memo[key]=o
        return s.memo[key]
    def read(s,t,i,g): return s.emit(('r',t,i),g,dict(op='index_read',table=t,index=i))
    def shift(s,x,k): return x if k==0 else s.emit(('a',x,k),[0,G16],dict(op='affine',bias=k,terms=[dict(x=x,w=1)]))
    def land(s,a,b):
        a,b=sorted((a,b)); return s.emit(('&',a,b),[0,1],dict(op='boolean',expr=dict(op='and',args=[a,b])))
    def mul(s,a,b,bit):   # a is 0/1 or a count; relu(gate)*val is exact
        if a is None or b is None: return None
        if bit: return s.land(a,b)
        return s.emit(('*',a,b),[0,G16],dict(op='reglu',gate=a,val=b))
    def add(s,xs):
        xs=[x for x in xs if x is not None]
        if not xs: return None
        if len(xs)==1: return xs[0]
        xs=tuple(sorted(xs)); return s.emit(('+',)+xs,[0,G16],dict(op='affine',bias=0,terms=[dict(x=x,w=1) for x in xs]))
def build(T,L,marg):
    b=B(); b.w=[]; base='in_1'
    pos=[b.shift(base,k-1) for k in range(L+2)]           # 0-based token rows
    def cat(c,k):
        if k>L+1: return None
        w=b.read('t_tok',pos[k],[0,99]); return b.read('t_'+c,w,[0,1])
    npc={}
    def np(i,j):
        if (i,j) not in npc:
            alts=[]
            for body in NPB.values():
                if len(body)==j-i:
                    x=cat(body[0],i)
                    for k,c in enumerate(body[1:],1): x=b.mul(x,cat(c,i+k),True)
                    alts.append(x)
            npc[i,j]=b.add(alts)     # a count: two shapes can cover one span
        return npc[i,j]
    # trie of sentence bodies (shared prefixes), each ending stop eos
    trie=[{}]; end={}
    for t,body in T:
        q=0
        for x in body+['stop','eos']:
            if x not in trie[q]: trie.append({}); trie[q][x]=len(trie)-1
            q=trie[q][x]
        end.setdefault(q,[]).append(t)
    F={(0,0):'one'}; order=[]; st=[(0,0)]; edges=[]
    # forward, position by position
    inc={}
    for i in range(L+2):
        for q in range(len(trie)):
            if (q,i)!=(0,0):
                F[q,i]=b.add([ (item if F[p,h]=='one' else b.mul(F[p,h],item,False)) for p,h,item in inc.get((q,i),[])])
            if F.get((q,i)) is None: continue
            for x,r in trie[q].items():
                for j in (range(i+1,i+5) if x=='np' else [i+1]):
                    if j>L+1: continue
                    it=np(i,j) if x=='np' else cat(x,i)
                    if it is None: continue
                    inc.setdefault((r,j),[]).append((q,i,it)); edges.append((q,i,x,r,j,it))
    # Two attachments can share one body: the end node counts once per template.
    tot=[F.get((q,j)) for q in end for j in range(L+2) for _ in end[q]]
    total=b.emit(('T',),[0,G16],dict(op='affine',bias=0,terms=[dict(x=x,w=1) for x in tot if x]))
    outs=[total]
    if marg:   # for each noun-phrase slot and span: the number of parses that use it
        Bk={}
        for q in end:
            for j in range(L+2): Bk[q,j]=('const',len(end[q]))
        by={}
        for e in edges: by.setdefault((e[0],e[1]),[]).append(e)
        def back(q,j):
            if (q,j) not in Bk:
                xs=[]
                for (_,_,x,r,k,it) in by.get((q,j),[]):
                    v=back(r,k)
                    if v is None: continue
                    if isinstance(v,tuple):
                        xs.append(it if v[1]==1 else b.emit(('s',it,v[1]),[0,G16],dict(op='affine',bias=0,terms=[dict(x=it,w=v[1])])))
                    else: xs.append(b.mul(it,v,False))
                Bk[q,j]=b.add(xs)
            return Bk[q,j]
        depth={0:0}
        slot={}
        for q in range(len(trie)):
            for x,r in trie[q].items(): depth[r]=depth[q]+(x=='np')
        for (q,i,x,r,j,it) in edges:
            if x!='np': continue
            v=back(r,j)
            if v is None or isinstance(v,tuple): continue
            m=b.mul(it,v,False)
            if F[q,i]!='one': m=b.mul(F[q,i],m,False)
            slot.setdefault((depth[r],i,j),[]).append(m)
        margs={k:b.add(v) for k,v in sorted(slot.items())}
        outs+= [margs[k] for k in margs]; keys=list(margs)
    else: keys=[]
    return b,outs,keys
def reach_prune(b,outs):
    need=set(outs); keep=[]
    for o in reversed(b.ops):
        if o['out'] in need:
            keep.append(o)
            if o['op']=='affine': need|={t['x'] for t in o['terms']}
            elif o['op']=='index_read': need.add(o['index'])
            elif o['op']=='reglu': need|={o['gate'],o['val']}
            else: need|=set(o['expr']['args'])
    return keep[::-1]
def go(tag,T,marg,L=16,n=200,seed=11):
    r=random.Random(seed)
    ss=["the cool cat went to the store to buy some smokes .".split(),"the cat chased the dog . dog".split(),"the cat saw the dog with the light .".split()]+[s for s in (gen(r,T) for _ in range(n)) if len(s)<=L]
    b,outs,keys=build(T,L,marg); ops=reach_prune(b,outs)
    tok=[];st=[]
    for s in ss: st.append(len(tok)+1); tok+=[VOC[w] for w in s]+[99]
    tok+=[0]*(L+6)
    V=100; tabs={'t_tok':tok}
    for c in CAT: tabs['t_'+c]=[int(any(VOC[w]==v for w in CAT[c])) for v in range(V)]
    tabs['t_eos']=[int(v==99) for v in range(V)]
    # zero-op statuses: the row lowerer's names
    w=[dict(name=n,grid=[0,1]) for n in('fail','incomplete')]+[dict(name='in_1',grid=[-G16,G16])]+[dict(name=n,grid=g) for n,g in b.w]+[dict(name='bad',grid=[0,1])]
    ops=ops+[dict(op='affine',out=x,bias=0,terms=[]) for x in('fail','bad','incomplete')]
    grid={t:([0,V-1] if t=='t_tok' else [0,1]) for t in tabs}
    used={o['out'] for o in ops}|{'in_1'}; w=[x for x in w if x['name'] in used]
    case=dict(name=tag,ops=ops,decls=dict(wires=w,tables=[dict(name=t,size=len(v),grid=grid[t]) for t,v in tabs.items()]),state0=dict(status='ok',tables=tabs,wires={x['name']:0 for x in w}))
    ex=dict(case=case,inputs=['in_1'],outputs=outs+['bad'],head_inputs=[1],head_outputs=list(range(2,2+len(outs))),priors=[],ids=len(tok),id_inputs=[1],lists=[],mode=['+']+['-']*len(outs),predicate='chart',checked=[])
    rp=R.RowPredicate(ex); ref=reference(ss,T); g=rp.run_cpu([[x] for x in st]); ok=0
    body={t:x for t,x in T}
    for o,codes,s in zip(g,ref,ss):
        want={}
        for c in codes:
            t=c//1000*1000; ds=str(c)[-body[t].count('np'):]; p=0;k=0
            for x in body[t]:
                if x=='np':
                    ln=len(NPB[int(ds[k])]); k+=1; want[k,p,p+ln]=want.get((k,p,p+ln),0)+1; p+=ln
                else: p+=1
        got={k:v for k,v in zip(keys,o['outputs'][1:]) if v}
        good=o['status']=='ok' and o['outputs'][0]==len(codes) and (not marg or got==want); ok+=good
        if not good and ok>-3: print(s,o['status'],o['outputs'][0],codes,got,want); ok-=100
    return tag,'marginals' if marg else 'count','L',L,'ops',len(ops),'outputs',len(outs),'agree',ok,'/',len(ss),'ambiguous',sum(len(c)>1 for c in ref)
