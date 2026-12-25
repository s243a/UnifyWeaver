#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One straight-line kernel per sentence with shared sub-results: a chart of counts.

Hand-built Circuit IR, not output of the row lowerer. Every noun phrase is
computed once per span and every sentence prefix once per end position, so
the kernel holds numbers of parses instead of one branch per parse. Modes:

count      the number of parses
marginals  also, per noun-phrase slot and span, how many parses use it
event      also, the number of parses in which one transitive event has the
           two queried head words as its first and second noun phrase: the
           same chart with every other phrase switched off in those slots

Every row is compared with SWI-Prolog's phrase/2.
"""
import random
from toy_grammar import *
G16=16777216
EVENT={1000,4000,5000}      # the patterns whose slots 1 and 2 are agent and theme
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
def build(T,L,mode,event=EVENT):
    marg=mode=='marginals'; b=B(); b.w=[]; base='in_1'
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
    if mode=='event':     # joint count: agent and theme fixed in the same parse
        depth={0:0}
        for q in range(len(trie)):
            for x,r in trie[q].items(): depth[r]=depth[q]+(x=='np')
        good={q for q in end if any(t in event for t in end[q])}
        J={(0,0):'one'}; jin={}; by={}
        for e in edges: by.setdefault((e[0],e[1]),[]).append(e)
        for i in range(L+2):
            for q in range(len(trie)):
                if (q,i)!=(0,0): J[q,i]=b.add([it if J[p,h]=='one' else b.mul(J[p,h],it,False) for p,h,it in jin.get((q,i),[])])
                if J.get((q,i)) is None: continue
                for (_,_,x,r,j,it) in by.get((q,i),[]):
                    if x=='np' and depth[r]<=2:
                        w=b.read('t_tok',pos[j-1],[0,99])
                        m=b.emit(('=',w,depth[r]),[0,1],dict(op='boolean',expr=dict(op='eq',args=[w,f'in_{1+depth[r]}'])))
                        it=b.mul(m,it,False)
                    jin.setdefault((r,j),[]).append((q,i,it))
        js=[J.get((q,j)) for q in good for j in range(L+2) for t in end[q] if t in event]
        outs.append(b.emit(('J',),[0,G16],dict(op='affine',bias=0,terms=[dict(x=x,w=1) for x in js if x])))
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
def go(tag,T,mode,event=EVENT,L=MAX_TOKENS):
    ss=corpus(T); b,outs,keys=build(T,L,mode,event); ops=reach_prune(b,outs)
    tok=[];st=[]
    for s in ss: st.append(len(tok)+1); tok+=[VOC[w] for w in s]+[99]
    tok+=[0]*(L+6)
    V=100; tabs={'t_tok':tok}
    for c in CAT: tabs['t_'+c]=[int(any(VOC[w]==v for w in CAT[c])) for v in range(V)]
    tabs['t_eos']=[int(v==99) for v in range(V)]
    ins=['in_1']+(['in_2','in_3'] if mode=='event' else [])
    w=[dict(name=n,grid=[0,1]) for n in('fail','incomplete')]+[dict(name=n,grid=[-G16,G16]) for n in ins]+[dict(name=n,grid=g) for n,g in b.w]+[dict(name='bad',grid=[0,1])]
    ops=ops+[dict(op='affine',out=x,bias=0,terms=[]) for x in('fail','bad','incomplete')]
    grid={t:([0,V-1] if t=='t_tok' else [0,1]) for t in tabs}
    used={o['out'] for o in ops}|set(ins); w=[x for x in w if x['name'] in used]
    case=dict(name=tag,ops=ops,decls=dict(wires=w,tables=[dict(name=t,size=len(v),grid=grid[t]) for t,v in tabs.items()]),state0=dict(status='ok',tables=tabs,wires={x['name']:0 for x in w}))
    k=len(ins); hi=list(range(1,k+1))
    ex=dict(case=case,inputs=ins,outputs=outs+['bad'],head_inputs=hi,head_outputs=list(range(k+1,k+1+len(outs))),priors=[],ids=len(tok),id_inputs=[1],lists=[],mode=['+']*k+['-']*len(outs),predicate='chart',checked=[])
    ref=reference(ss,T); body={t:x for t,x in T}
    def phrases(c,s):     # (slot, start, end) of each noun phrase of a parse code
        t=c//1000*1000; ds=str(c)[-body[t].count('np'):]; p=0; n=0; out=[]
        for x in body[t]:
            if x=='np': ln=len(NPB[int(ds[n])]); n+=1; out.append((n,p,p+ln)); p+=ln
            else: p+=1
        return t,out
    rows=[[x] for x in st]; rs=ss; want=[]
    if mode=='event':     # every pair of nouns of the sentence as the query
        rows=[];rs=[]
        for s,x,codes in zip(ss,st,ref):
            for a in sorted(set(s)&set(CAT['noun'])):
                for t in sorted(set(s)&set(CAT['noun'])):
                    rows.append([x,VOC[a],VOC[t]]); rs.append(s+['?',a,t])
                    heads=[(p,[s[j-1] for _,_,j in ph]) for p,ph in (phrases(c,s) for c in codes)]
                    want.append(('ok',[len(codes),sum(p in event and h[:2]==[a,t] for p,h in heads)]))
    else:
        for s,codes in zip(ss,ref):
            m={}
            for c in codes:
                for key in phrases(c,s)[1]: m[key]=m.get(key,0)+1
            want.append(('ok',[len(codes)]+[m.pop(key,0) for key in keys])); assert not (keys and m)
    got=[(g['status'],g['outputs']) for g in R.RowPredicate(ex).run_cpu(rows)]
    n=check(tag,rs,got,want); extra=('event stated by every parse, some, none',[sum(f(w[1]) for w in want) for f in (lambda v:v[0]>0 and v[1]==v[0],lambda v:0<v[1]<v[0],lambda v:v[1]==0)]) if mode=='event' else ()
    return (tag,'chart',mode,{'ops':len(ops),'outputs':len(outs)},'rows',n)+extra
