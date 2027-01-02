"""Synthetic exact entry-point checks and native proof replay."""
import argparse, itertools, json, hashlib, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
def term(r): return "row("+",".join(r)+")"
def terms(rs): return "["+",".join(map(term,rs))+"]"
def oracle(rows,c):
    # Independently collect each witness set, with provenance unchanged.
    local=sorted(set(r for r in rows if r[0]==c))
    pos=sorted({r for r in local if (r[1],r[2])==("hard","pos")})
    neg=sorted({r for r in local if (r[1],r[2])==("hard","neg")})
    missing=all(r[1]=="default" for r in local)
    defaults=[r for r in local if r[1]=="default"] if missing else []
    return f"result(signs({int(bool(pos))},{int(bool(neg))}),{'missing' if missing else 'present'},{terms(pos)},{terms(neg)},{terms(local)},{terms(defaults)})"

def build():
    rows=[]
    def add(name,rs,c="a"):
        rows.append((name,terms(rs),c,oracle(rs,c)))
    pool=[("a",q,s,"s"+str(i),"p"+str(i)) for i,(q,s) in enumerate(
        [("hard",s) for s in ("pos","neg","straddle","blocked")]+
        [(q,s) for q in ("assumed","default","likely","probably") for s in ("pos","neg")])]
    for bits in itertools.product((0,1),repeat=len(pool)):
        chosen=[r for r,b in zip(pool,bits) if b]
        add("subset",chosen)
        add("permuted_duplicate_unrelated",list(reversed(chosen))+chosen[:1]+[("other","hard","neg","alien","premise")])
    h=("a","hard","neg","measurement1","exact250")
    a=("a","assumed","pos","measurement2","about310_tol3pct")
    p=("a","hard","pos","measurement3","exact400")
    d=("a","default","pos","prior","explicit_policy")
    add("assumed_not_conflict",[h,a])
    add("hard_conflict",[h,a,p])
    add("conflict_reverse",[p,a,h])
    add("straddle_blocks_default",[("a","hard","straddle","s","range"),d])
    add("blocked_blocks_default",[("a","hard","blocked","s","unread"),d])
    add("default_only",[d])
    add("other_context_only",[h],"b")
    add("qualified_straddle",[("a","assumed","straddle","s","range"),d])
    add("distinct_provenance",[h,("a","hard","neg","measurement4","exact250")])
    rows.extend([("bad_after_conflict","["+term(h)+","+term(p)+",row(a,invalid,pos,s,p)]","a","error(evidence_row)"),
                 ("bad_other_context","[row(b,hard,invalid,s,p)]","a","error(evidence_row)"),
                 ("bad_default","[row(a,default,straddle,s,p)]","a","error(evidence_row)"),
                 ("bad_list","not_list","a","error(type(list))"),
                 ("bad_context","[]","q(a)","error(type(atom))")])
    return rows

MUTANTS={
    "promote":("hard_sign(S,row(_,hard,S,_,_)).","hard_sign(S,row(_,_,S,_,_)).","assumed_not_conflict"),
    "last_wins":("include(hard_sign(pos),Local,Ps),\n    include(hard_sign(neg),Local,Ns),",
                 "include(is_hard_signed,Local0,Hs), (Hs=[] -> Last=[] ; last(Hs,X),Last=[X]),\n    include(hard_sign(pos),Last,Ps), include(hard_sign(neg),Last,Ns),","hard_conflict"),
    "silence_as_missing":("Relevant==[] -> Status=missing","Ps==[], Ns==[] -> Status=missing","straddle_blocks_default"),
    "drop_provenance":("Result=result(signs(P,N),Status,Ps,Ns,Local,Eligible).","Result=result(signs(P,N),Status,Ps,Ns,[],Eligible).","distinct_provenance")
}
def need(condition, message):
    if not condition: raise RuntimeError(message)
def run(args,out,name,data=None):
    r=subprocess.run(args,input=data,capture_output=True,timeout=120)
    (out/(name+".stdout")).write_bytes(r.stdout)
    (out/(name+".stderr")).write_bytes(r.stderr)
    return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--swipl",default="swipl");ap.add_argument("--lean",default="lean");ap.add_argument("--out",required=True,type=Path)
    a=ap.parse_args();out=a.out.resolve();out.mkdir(exist_ok=False)
    for p in ("provenance.pl","run_cases.pl","Provenance.lean","replay.py"):
        (out/p).write_bytes((HERE/p).read_bytes())
    rows=build(); data="".join(f"case({i},{rs},{c}).\n" for i,(_,rs,c,_) in enumerate(rows)).encode()
    (out/"cases.pl").write_bytes(data);(out/"oracle.json").write_text(json.dumps(rows))
    expected=[f"result({i},{r[3]})" for i,r in enumerate(rows)]
    src=(out/"provenance.pl").read_text(); results={}
    prefix=[a.swipl,"-q","-f","none","-F","none"]
    for name in ["correct",*MUTANTS]:
        file=out/"provenance.pl"; witness=None
        if name in MUTANTS:
            old,new,witness=MUTANTS[name]; need(src.count(old)==1,"mutant source "+name)
            file=out/(name+".pl");changed=src.replace(old,new)
            if name=="last_wins": changed+="\nis_hard_signed(row(_,hard,S,_,_)) :- memberchk(S,[pos,neg]).\n"
            file.write_text(changed)
        r=run(prefix+["-s",str(file),"-s",str(out/"run_cases.pl"),"-g","run_provenance_cases:run","-t","halt"],out,name,data)
        got=r.stdout.decode().splitlines()
        need(r.returncode==0 and len(got)==len(rows) and all(x.startswith(f"result({i},") for i,x in enumerate(got)),name)
        bad=[{"row":i,"name":rows[i][0],"expected":w,"actual":g} for i,(w,g) in enumerate(zip(expected,got)) if w!=g]
        first=next((x for x in bad if x["name"]==witness),None)
        need((not bad and not r.stderr) if name=="correct" else first is not None,"expected contract result "+name)
        results[name]={"exit":r.returncode,"rows":len(got),"mismatches":len(bad),"witness":first}
    e=run(prefix+["-s",str(out/"provenance.pl"),"-s",str(out/"run_cases.pl"),"-g","run_provenance_cases:entry","-t","halt"],out,"entry")
    need(e.returncode==0 and e.stdout==b"entry_ok\n" and not e.stderr,"entry controls")
    lean=run([a.lean,str(out/"Provenance.lean")],out,"lean")
    axioms=lean.stdout.decode().splitlines()
    expected_axioms = {
        "signs_qualified":"[propext]",
        "membership_preserves":None,"default_membership_preserves":None,"relevant_blocks_default":None,
        "hard_straddle_blocks_default":None,"hard_blocked_blocks_default":None,"missing_has_no_hard_sign":None,
        "straddle_is_not_missing":"[propext, Quot.sound]",
        "assumed_does_not_conflict":"[propext, Quot.sound]",
        "hard_addition_conflicts":"[propext, Quot.sound]","promotion_wrong":"[propext, Quot.sound]"}
    need(lean.returncode==0 and not lean.stderr and sorted(axioms)==sorted(
        f"'Provenance.{t}' "+("depends on axioms: "+x if x else "does not depend on any axioms")
        for t,x in expected_axioms.items()),"Lean axiom scope")
    for name,statement in [
        ("promotion_false","theorem false_promotion : Provenance.witness [Provenance.hard250,Provenance.assumed310] 0 .pos := by simp [Provenance.witness,Provenance.hard250,Provenance.assumed310]"),
        ("missing_false","theorem false_missing : Provenance.eligible [⟨0,.hard,.straddle,1,1⟩] 0 := by simp [Provenance.eligible,Provenance.relevant]")]:
        file=out/(name+".lean");file.write_text((out/"Provenance.lean").read_text()+"\n"+statement+"\n")
        r=run([a.lean,str(file)],out,name)
        need(r.returncode==1 and b"unsolved goals" in r.stdout+r.stderr,"expected failed proof "+name)
    for name,cmd in [("swipl_version",[a.swipl,"--version"]),("lean_version",[a.lean,"--version"])]:
        need(run(cmd,out,name).returncode==0,"version probe "+name)
    rec={"cases":len(rows),"runtime":results,"entry_exit":0,"lean_exit":0,"false_lean_exits":[1,1],"axioms":axioms,
         "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}}
    (out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps({k:v for k,v in rec.items() if k!="files"},indent=2))
if __name__=="__main__": main()
