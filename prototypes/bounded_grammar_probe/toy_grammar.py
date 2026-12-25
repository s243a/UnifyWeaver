#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The toy grammars of the probe, today's row lowering of them, and SWI's answers.

T3 is the proposal's three sentence patterns. T5 adds "np tv np with np" with
two attachments, so some sentences have two parses. Neither is the reference
parser of the proposal's step G1: there are no spans, roles or diagnostics.
Every probe here uses the rows of ``corpus(T)``, and stops on any mismatch.

``run(name, T, "direct")`` lowers the clauses as written, one launch.
``run(name, T, "staged")`` lowers np/3 for every token first, hands its
answers over as facts on the host, then lowers the sentence clauses.
With ``count`` they return the number of parses instead of the list of parses.
Both compare every row with SWI-Prolog's phrase/2 on the word lists.
"""
import json, random, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/unifyweaver/targets"))
from wam_circuit_py import ptx_rows as R
WORDS='the a some cool old cat dog store smokes chased saw went walked to buy see with . light'.split()
VOC={w:i+1 for i,w in enumerate(WORDS)}
CAT={'det':['the','a','some'],'adj':['cool','old','light'],'noun':['cat','dog','store','smokes','light','cool'],
 'tv':['chased','saw'],'mv':['went','walked'],'bv':['buy','see','light'],'to':['to'],'with':['with'],'stop':['.']}
NPB={0:['noun'],1:['adj','noun'],2:['adj','adj','noun'],3:['det','noun'],4:['det','adj','noun'],5:['det','adj','adj','noun']}
T3=[(1000,['np','tv','np']),(2000,['np','mv','to','np']),(3000,['np','mv','to','np','to','bv','np'])]
T5=T3+[(4000,['np','tv','np','with','np']),(5000,['np','tv','np','with','np'])]  # verb / noun attachment: a true ambiguity
def clause(head,body,code,base):
    gs=[];i=0;ns=[]
    for k,b in enumerate(body):
        a='I' if k==0 else f'J{k}'; c=f'J{k+1}'
        if b=='np': ns.append(f'S{len(ns)}'); gs.append(f'np({a}, {c}, {ns[-1]})')
        else: gs.append(f'at_{b}({a}, {c})')
    e=f'J{len(body)}'
    gs+= [f'at_stop({e}, Z)','eos(Z)']
    ex=' + '.join([str(base)]+[f'{10**(len(ns)-1-j)}*{n}' if j<len(ns)-1 else n for j,n in enumerate(ns)])
    return f"s(I, T) :- {', '.join(gs)}, T is {ex}.\n"
LEX=''.join(f":- ptx_table({c}/1, [key([1])]).\nat_{c}(I, J) :- tok(I, W), {c}(W), next(I, J).\n" for c in CAT)
HDR=":- ptx_id_domain({N}).\n:- ptx_table(tok/2, [key([1]), ids([2])]).\n:- ptx_table(next/2, [key([1]), ids([2])]).\n:- ptx_table(eos/1, [key([1])]).\n"
NPC=''.join('np(I, J%d, %d) :- %s.\n'%(len(b),s,', '.join(f"at_{c}({'I' if k==0 else f'J{k}'}, J{k+1})" for k,c in enumerate(b))) for s,b in NPB.items())
Q=""":- mode(parses(+, -)).
:- ptx_id_inputs(parses/2, [1]).
:- ptx_list_output(parses/2, 2, max_length(4)).
parses(I, L) :- findall(T, s(I, T), L).
"""
QC=""":- mode(nparses(+, -)).
:- ptx_id_inputs(nparses/2, [1]).
nparses(I, C) :- aggregate_all(count, s(I, _), C).
"""
ST1=""":- mode(nps(+, -)).
:- ptx_id_inputs(nps/2, [1]).
:- ptx_list_output(nps/2, 2, max_length(6)).
nps(I, L) :- findall(S, np(I, _, S), L).
"""
def facts(ss):
    fs=[];st=[];i=1
    for s in ss:
        st.append(i)
        for w in s: fs.append(f"tok({i},{VOC[w]}). next({i},{i+1}).");i+=1
        fs.append(f"eos({i}).");i+=1
    for c,ws in CAT.items(): fs+=[f"{c}({VOC[w]})." for w in ws]
    return max(i,len(VOC)),'\n'.join(fs),st
def reference(ss,T):
    d=''
    for base,b in T:
        ns=[f'S{k}' for k in range(b.count('np'))]; it=iter(ns)
        ex=' + '.join([str(base)]+[f'{10**(len(ns)-1-j)}*{n}' for j,n in enumerate(ns)])
        d+="sentence(T) --> "+', '.join(f'np({next(it)})' if x=='np' else x for x in b)+f", stop, {{ T is {ex} }}.\n"
    for s,b in NPB.items(): d+=f"np({s}) --> {', '.join(b)}.\n"
    for c in CAT: d+=f"{c} --> [W], {{ is_{c}(W) }}.\n"
    for c,ws in CAT.items(): d+=''.join(f"is_{c}('{w}').\n" for w in ws)
    d+="main :- "+', '.join("findall(T,phrase(sentence(T),[%s]),L%d),writeln(L%d)"%(','.join(f"'{w}'" for w in s),k,k) for k,s in enumerate(ss))+", halt.\n:- initialization(main).\n"
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'ref.pl'; f.write_text(d)
        p=subprocess.run(['swipl','-q',str(f)],capture_output=True,text=True,timeout=100)
    if p.returncode or p.stderr: raise RuntimeError(f'swipl failed ({p.returncode}): {p.stderr[:500]}')
    out=[json.loads(l) for l in p.stdout.splitlines()]
    if len(out)!=len(ss): raise RuntimeError(f'swipl answered {len(out)} of {len(ss)} rows')
    return out
def gen(r,T):
    np=lambda:([r.choice(CAT['det'])] if r.random()<.6 else [])+[r.choice(CAT['adj']) for _ in range(r.choice([0,0,1,2]))]+[r.choice(CAT['noun'])]
    s=[]
    for x in r.choice(T)[1]: s+=np() if x=='np' else [r.choice(CAT[x])]
    s+=['.']
    if r.random()<.35:
        k=r.randrange(len(s)); s=s[:k]+[r.choice(WORDS)]+s[k+r.randrange(2):]
    return s
FIXED=["the cool cat went to the store to buy some smokes .","the cat chased the dog . dog","dog dog","the cat saw the dog with the light ."]
MAX_TOKENS=16
def corpus(T,n=100,seed=11):
    """The one frozen row set of a grammar, shared by every way to run it."""
    r=random.Random(seed); ss=[x.split() for x in FIXED]
    while len(ss)<len(FIXED)+n:
        s=gen(r,T)
        if len(s)<=MAX_TOKENS: ss.append(s)
    return ss
def check(name,ss,got,want):
    """Stop unless there is one result per row and every one is equal."""
    if not len(ss)==len(got)==len(want): raise AssertionError(f'{name}: {len(got)} results and {len(want)} answers for {len(ss)} rows')
    for s,g,w in zip(ss,got,want):
        if g!=w: raise AssertionError(f'{name}: {" ".join(s)}: got {g}, want {w}')
    return len(ss)
def run(name,T,mode,count=False):
    ss=corpus(T); N,F,st=facts(ss); ref=reference(ss,T); H=HDR.format(N=N)
    S=''.join(clause('s',b,None,base) for base,b in T); pred,q=('nparses/2',QC) if count else ('parses/2',Q)
    if mode=='direct':
        ex=R.lower([],pred,F,program_text=H+LEX+NPC+S+q); info={'ops':len(ex['case']['ops'])}
    else:
        e1=R.lower([],'nps/2',F,program_text=H+LEX+NPC+ST1)
        toks=[int(x.split('tok(')[1].split(',')[0]) for x in F.splitlines() if x.startswith('tok(')]
        o1=R.RowPredicate(e1).run_cpu([[i] for i in toks]); assert len(o1)==len(toks) and all(o['status']=='ok' for o in o1)
        nf=[f"np({i},{i+len(NPB[s])},{s})." for i,o in zip(toks,o1) for s in o['outputs'][0]]; A=max(len(o['outputs'][0]) for o in o1)
        H2=H+f":- ptx_table(np/3, [max_answers({A}), ids([2])]).\n"
        ex=R.lower([],pred,F+'\n'+'\n'.join(nf),program_text=H2+LEX+S+q)
        info={'ops':(len(e1['case']['ops']),len(ex['case']['ops'])),'max_np_per_start':A}
    got=[(g['status'],g['outputs'][0]) for g in R.RowPredicate(ex).run_cpu([[i] for i in st])]
    n=check(name,ss,got,[('ok',len(w) if count else w) for w in ref])
    return name,mode,'count' if count else 'list',info,'rows',n,'parses per row',{k:sum(len(x)==k for x in ref) for k in sorted({len(x) for x in ref})}
