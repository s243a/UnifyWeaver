#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The same grammars as a token table read by one small loop.

A grammar with bounded phrases accepts finitely many category strings, so a
minimal automaton over token classes recognises it. The kernel is two table
reads per token and does not change with the grammar. It only accepts or
rejects. Lowered by today's row compiler, looped in the kernel or unrolled.
"""
import itertools, random
from toy_grammar import *
def dfa(T):
    strs=set()
    for _,b in T:
        for combo in itertools.product(range(6),repeat=b.count('np')):
            it=iter(combo); s=[]
            for x in b: s+=NPB[next(it)] if x=='np' else [x]
            strs.add(tuple(s+['stop']))
    nfa=[{}]; acc=set()
    for s in strs:
        q=0
        for c in s:
            if c not in nfa[q]: nfa.append({}); nfa[q][c]=len(nfa)-1
            q=nfa[q][c]
        acc.add(q)
    cs={w:frozenset(c for c in CAT if w in CAT[c]) for w in WORDS}
    cl=sorted(set(cs.values()),key=sorted); cid={c:i+1 for i,c in enumerate(cl)}
    st={frozenset([0]):1}; todo=[frozenset([0])]; d={}
    while todo:
        S=todo.pop()
        for c in cl:
            t=frozenset(nfa[q][k] for q in S for k in c if k in nfa[q])
            if t not in st: st[t]=len(st)+1; todo.append(t)
            d[st[S],cid[c]]=st[t]
    # merge equivalent states (Moore)
    ids=list(st.values()); ac={i:int(bool(S&acc)) for S,i in st.items()}; block=dict(ac)
    while True:
        sig={i:(block[i],)+tuple(block[d[i,c]] for c in range(1,len(cl)+1)) for i in ids}
        m={}; nb={i:m.setdefault(sig[i],len(m)) for i in ids}
        if len(set(nb.values()))==len(set(block.values())): break
        block=nb
    order={}; order[nb[1]]=1
    for i in ids: order.setdefault(nb[i],len(order)+1)
    dm={(order[nb[i]],c):order[nb[t]] for (i,c),t in d.items()}
    am={order[nb[i]]:ac[i] for i in ids}
    return dm,am,{w:cid[cs[w]] for w in WORDS},len(st)
P="""
:- ptx_id_domain({N}).
:- ptx_table(cls/2,[key([1]),ids([2])]).
:- ptx_table(next/2,[key([1]),ids([2])]).
:- ptx_table(eos/1,[key([1])]).
:- ptx_table(delta/3,[key([1,2]),ids([3])]).
:- ptx_table(accept/1,[key([1])]).
:- ptx_disjoint(eos/1, cls/2).
:- ptx_bound(scan/2, max_depth({D})).
scan(I, S) :- eos(I), accept(S).
scan(I, S) :- cls(I, C), delta(S, C, S1), next(I, J), scan(J, S1).
:- mode(accepts(+, +, -)).
:- ptx_id_inputs(accepts/3, [1, 2]).
accepts(I, S0, R) :- scan(I, S0), R = 1.
"""
def go(tag,T,opts):
    ss=corpus(T)
    d,a,cw,raw=dfa(T); fs=[];st=[];i=1
    for s in ss:
        st.append(i)
        for w in s: fs.append(f"cls({i},{cw[w]}). next({i},{i+1}).");i+=1
        fs.append(f"eos({i}).");i+=1
    N=max(i,len(a)); D=max(len(s) for s in ss)
    fs+=[f"delta({s},{c},{t})." for (s,c),t in d.items()]+[f"accept({s})." for s,v in a.items() if v]
    ex=R.lower([],'accepts/3','\n'.join(fs),program_text=P.format(N=N,D=D),**opts); rp=R.RowPredicate(ex)
    got=[(x['status'],x['outputs'][0]) for x in rp.run_cpu([[x,1] for x in st])]
    n=check(tag,ss,got,[('ok',1) if y else ('fail',0) for y in reference(ss,T)])
    return tag,'token table',"loop" if opts else "unrolled",{'ops per trip' if opts else 'ops':len(ex['case']['ops']),'max_trips':((ex.get('loop') or {}).get('in_kernel') or {}).get('max_trips')},'rows',n,'states',len(a),'classes',len(set(cw.values()))
