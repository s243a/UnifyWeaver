#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Does a dictionary-sense filter improve a cosine shortlist on public text?

    python3 prototypes/bounded_grammar_probe/wordnet_filter.py dev 4000
    python3 prototypes/bounded_grammar_probe/wordnet_filter.py report 11000 0.2

Task and catalog of prototypes/embedding_student_sweep: file each childless
WordNet noun under "whole, unit" in its parent, over 6,174 folders, from
"lemmas: definition". The ranker is TF-IDF cosine, not a neural encoder. The
rule: take the head noun of the definition with a few string rules, take all
its WordNet senses, and call a folder compatible when a sense is the folder,
above it or below it. The rules and the bonus were chosen on `dev`; `report`
is the other half of the items. Needs numpy, scipy and WordNet 3.0 (WNDB, or
/usr/share/wordnet from Debian's wordnet-base).
"""
import collections, math, os, re, sys
from pathlib import Path

import numpy as np, scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "embedding_student_sweep"))
from build_data import load_nouns, subtree, definition
W=os.environ.get('WNDB','/usr/share/wordnet').rstrip('/')+'/'; syn=load_nouns(W+'data.noun'); order,kids=subtree(syn,'00003553')
folders=[o for o in order if kids.get(o)]; items=[o for o in order if not kids.get(o)]
idx={}                                      # lemma -> synsets, most frequent first
for l in open(W+'index.noun',encoding='utf-8'):
    if l[0]==' ': continue
    f=l.split(); n=int(f[2]); idx[f[0]]=f[-n:]
exc={a:b for a,b,*_ in (l.split()+[''] for l in open(W+'noun.exc'))}
def lemma(w):
    for c in [w,exc.get(w)]+[w[:-len(a)]+b for a,b in(('ies','y'),('ses','s'),('xes','x'),('ches','ch'),('shes','sh'),('men','man'),('s','')) if w.endswith(a)]:
        if c and c in idx: return c
STOP=set('of that which who whose whom for in on with to by from used having made where when at as consisting containing and or is are was were than between under over into like resembling characterized found known worn located situated native formed produced not usually often especially without designed intended'.split())
LIGHT=set('kind type sort any one some form variety breed'.split())
DET=set('a an the any some one several various each another'.split())
def head(g):
    g=re.sub(r'\([^)]*\)',' ',g.lower()); t=re.findall(r"[a-z][a-z'\-]*|[,;:]",g); k=0
    for _ in range(3):
        np_=[]
        while k<len(t) and t[k] not in STOP and t[k] not in ',;:': np_.append(t[k]); k+=1
        if np_ and k<len(t) and t[k]=='of' and (np_[-1] in LIGHT or lemma(np_[-1]) in LIGHT): k+=1; continue
        break
    while np_ and np_[0] in DET: np_=np_[1:]
    if not np_ or np_[-1] in DET or np_[-1].endswith(('ing','ed')): return None
    for m in (3,2):
        if len(np_)>m:
            l=lemma('_'.join(np_[-m:]))
            if l: return l
    return lemma(np_[-1])
anc={}
def up(o):
    if o not in anc:
        anc[o]={o}
        for h in syn[o][2]: anc[o]|=up(h)
    return anc[o]
def text(o): return ', '.join(syn[o][0])+': '+definition(syn[o][1])
tk=lambda s:re.findall(r'[a-z]+',s.lower())
voc={}; 
def mat(os,grow):
    r,c,v=[],[],[]
    for i,o in enumerate(os):
        for w,n in collections.Counter(tk(text(o))).items():
            if w not in voc:
                if not grow: continue
                voc[w]=len(voc)
            r.append(i);c.append(voc[w]);v.append(1+math.log(n))
    return r,c,v
F=mat(folders,True); X=mat(items,False); D=len(voc); df=np.bincount(F[1],minlength=D); idf=np.log((1+len(folders))/(1+df))+1
def norm(m,n):
    M=sp.csr_matrix((np.array(m[2])*idf[np.array(m[1])],(m[0],m[1])),shape=(n,D)); s=np.sqrt(M.multiply(M).sum(1)).A1 if hasattr(M.multiply(M).sum(1),'A1') else np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); return sp.diags(1/np.maximum(s,1e-9))@M
FM=norm(F,len(folders)); XM=norm(X,len(items)); pos={o:i for i,o in enumerate(folders)}
rng=np.random.default_rng(0); perm=rng.permutation(len(items)); half=len(items)//2
which={'dev':perm[:half],'report':perm[half:]}[sys.argv[1]][:int(sys.argv[2])]
K=50; res=collections.defaultdict(lambda:collections.Counter())
fanc=[up(f) for f in folders]
def compat(R,fi): f=folders[fi]; A=fanc[fi]; return any(r in A or f in up(r) for r in R)
S=(XM[which]@FM.T).toarray(); n=len(which)
ex=[]; W10={}; LAM=[0,.02,.05,.1,.2,.3,.5]
def nouns(g):
    g=re.sub(r'\([^)]*\)',' ',g.lower()); return [l for l in (lemma(t) for t in re.findall(r"[a-z][a-z'\-]*",g) if t not in STOP and t not in DET) if l]
LA=[.05,.1,.2,.3] if sys.argv[1]=='dev' else None
modes=[('cosine only',None),('prune, all readings','all'),('prune, all readings, abstain if none left','safe'),('prune, most frequent reading','one')]+([(f'{t} +{l}',(t,l)) for t in('head','any noun','shuffled head') for l in LA] if LA else [('head +0.2',('head',.2)),('any noun +%s'%sys.argv[3],('any noun',float(sys.argv[3]))),('shuffled head +0.2',('shuffled head',.2))])
heads=[head(definition(syn[items[i]][1])) for i in which]; sh=np.random.default_rng(2).permutation(n)
for row,i in enumerate(which):
    o=items[i]; gold=pos[syn[o][2][0]]; h=head(definition(syn[o][1])); s=S[row]
    top=np.argsort(-s,kind='stable')[:K]; allR=idx.get(h,[]) if h else []
    C=np.array([compat(allR,f) for f in top]) if allR else None
    C1=np.array([compat(allR[:1],f) for f in top]) if allR else None
    gall=compat(allR,gold) if allR else True; g1=compat(allR[:1],gold) if allR else True
    ns=set(r for l in nouns(definition(syn[o][1])) for r in idx[l]); CN=np.array([compat(ns,f) for f in top]) if ns else np.ones(len(top),bool)
    hs=heads[sh[row]]; CS=np.array([compat(idx[hs],f) for f in top]) if hs else np.ones(len(top),bool)
    for name,m in modes:
        c=res[name]; dec=bool(allR); keep=top
        if dec:
            if m=='all': keep=top[C]
            elif m=='safe':
                dec=bool(C.any()); keep=top[C] if dec else top
            elif m=='one': keep=top[C1]
            
        if isinstance(m,tuple):
            cc={'head':C,'any noun':CN,'shuffled head':CS}[m[0]]
            if cc is not None: keep=top[np.argsort(-(s[top]+m[1]*cc),kind='stable')]
        c['decided']+=dec
        if dec and m in('all','safe','one'):
            c['gold_pruned']+=not(g1 if m=='one' else gall); c['wrong']+=int((top!=gold).sum()); c['wrong_pruned']+=int(((top!=gold)&~(C1 if m=='one' else C)).sum())
            if m=='safe' and not gall and len(ex)<12: ex.append((syn[o][0][0],definition(syn[o][1])[:70],h,syn[folders[gold]][0][0]))
        q=np.where(keep==gold)[0]; q=int(q[0]) if len(q) else 999
        for k in (1,5,10): c[f'hit{k}']+=q<k
        c['hit50']+=q<999; c['listlen']+=len(keep)
        W10.setdefault(name,[]).append((q<1,q<10,q<999))
G=np.unique([syn[items[i]][2][0] for i in which],return_inverse=True)[1]; NG=G.max()+1; PICK=np.random.default_rng(1).integers(0,NG,(2000,NG))
def boot(v):          # 95% interval, resampling whole folders
    a=np.bincount(G,v,NG); m=np.bincount(G,minlength=NG); return np.round(100*np.percentile(a[PICK].sum(1)/m[PICK].sum(1),[2.5,97.5]),1).tolist()
SHORT=np.array(W10['cosine only'],bool)[:,2]; print('items',n,'folders',NG,'right folder in the cosine top 50',int(SHORT.sum()))
for a,c in res.items():
    d=np.array(W10[a],float)-np.array(W10['cosine only'],float); lost=int((SHORT&~np.array(W10[a],bool)[:,2]).sum())
    ci=[boot(d[:,j]) for j in(0,1)]
    print(sys.argv[1],a,{'n':n,'decided%':round(100*c['decided']/n,1),'rejected% of decided':round(100*c['gold_pruned']/max(1,c['decided']),1),'eps% of shortlisted':round(100*lost/int(SHORT.sum()),1),'rho%':round(100*c['wrong_pruned']/max(1,c['wrong']),1),'list':round(c['listlen']/n,1),**{k:round(100*c[k]/n,1) for k in('hit1','hit5','hit10','hit50')},'d1':ci[0],'d10':ci[1]})
p=np.array(W10['head +0.2'],float)-np.array(W10['any noun +0.2'],float); print('head - any noun', (100*p.mean(0)).round(1)[:2], [boot(p[:,j]) for j in(0,1)]) if 'head +0.2' in W10 else 0
if sys.argv[1]=='dev': [print(e) for e in ex]
