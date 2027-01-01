; Hybrid reference extract for PLAWK Stage A2a (commit 1454df8cd25a0325be3cf6f8ad300a2e89c652d4)
; Source: templates/targets/llvm_wam/runtime/strnum.ll.mustache
; Symbols: wam_looks_numeric, wam_strnum_truth, wam_strnum_cmp,
;          wam_awk_numeric_start, wam_awk_strtod
; Standalone host decls for smoke linking:
declare double @strtod(i8*, i8**)
declare i32 @strcmp(i8*, i8*)

define i1 @wam_looks_numeric(i8* %s) {
entry:
  %ln.isnull = icmp eq i8* %s, null
  br i1 %ln.isnull, label %ln.no, label %ln.check

ln.check:
  %ln.start = call i1 @wam_awk_numeric_start(i8* %s)
  br i1 %ln.start, label %ln.parse, label %ln.no

ln.parse:
  %ln.endp = alloca i8*, align 8
  %ln.val = call double @strtod(i8* %s, i8** %ln.endp)
  %ln.end = load i8*, i8** %ln.endp
  %ln.consumed = icmp ne i8* %ln.end, %s
  br i1 %ln.consumed, label %ln.wsloop, label %ln.no

ln.wsloop:
  %ln.p = phi i8* [ %ln.end, %ln.parse ], [ %ln.pn, %ln.wsstep ]
  %ln.c = load i8, i8* %ln.p
  %ln.sp = icmp eq i8 %ln.c, 32
  %ln.tab = icmp eq i8 %ln.c, 9
  %ln.blank = or i1 %ln.sp, %ln.tab
  br i1 %ln.blank, label %ln.wsstep, label %ln.wsdone

ln.wsstep:
  %ln.pn = getelementptr i8, i8* %ln.p, i64 1
  br label %ln.wsloop

ln.wsdone:
  %ln.atnul = icmp eq i8 %ln.c, 0
  br i1 %ln.atnul, label %ln.yes, label %ln.no

ln.yes:
  ret i1 1

ln.no:
  ret i1 0
}

define i1 @wam_strnum_truth(i8* %s) {
entry:
  %st.null = icmp eq i8* %s, null
  br i1 %st.null, label %st.no, label %st.test

st.test:
  %st.num = call i1 @wam_looks_numeric(i8* %s)
  br i1 %st.num, label %st.numeric, label %st.text

st.numeric:
  %st.v = call double @strtod(i8* %s, i8** null)
  %st.nz = fcmp une double %st.v, 0.0
  ret i1 %st.nz

st.text:
  %st.c = load i8, i8* %s
  %st.ne = icmp ne i8 %st.c, 0
  ret i1 %st.ne

st.no:
  ret i1 false
}

define i32 @wam_strnum_cmp(i8* %as, i8 %akind, i8* %bs, i8 %bkind) {
entry:
  ; operand A numeric-typed?
  %sc.a_isnum = icmp eq i8 %akind, 0
  %sc.a_isstrnum = icmp eq i8 %akind, 1
  br i1 %sc.a_isnum, label %sc.a_yes, label %sc.a_maybe

sc.a_maybe:
  br i1 %sc.a_isstrnum, label %sc.a_look, label %sc.a_no

sc.a_look:
  %sc.a_ln = call i1 @wam_looks_numeric(i8* %as)
  br label %sc.a_done

sc.a_yes:
  br label %sc.a_done

sc.a_no:
  br label %sc.a_done

sc.a_done:
  %sc.a_num = phi i1 [ 1, %sc.a_yes ], [ %sc.a_ln, %sc.a_look ], [ 0, %sc.a_no ]
  ; operand B numeric-typed?
  %sc.b_isnum = icmp eq i8 %bkind, 0
  %sc.b_isstrnum = icmp eq i8 %bkind, 1
  br i1 %sc.b_isnum, label %sc.b_yes, label %sc.b_maybe

sc.b_maybe:
  br i1 %sc.b_isstrnum, label %sc.b_look, label %sc.b_no

sc.b_look:
  %sc.b_ln = call i1 @wam_looks_numeric(i8* %bs)
  br label %sc.b_done

sc.b_yes:
  br label %sc.b_done

sc.b_no:
  br label %sc.b_done

sc.b_done:
  %sc.b_num = phi i1 [ 1, %sc.b_yes ], [ %sc.b_ln, %sc.b_look ], [ 0, %sc.b_no ]
  %sc.both = and i1 %sc.a_num, %sc.b_num
  br i1 %sc.both, label %sc.numeric, label %sc.lexical

sc.numeric:
  %sc.av = call double @strtod(i8* %as, i8** null)
  %sc.bv = call double @strtod(i8* %bs, i8** null)
  %sc.lt = fcmp olt double %sc.av, %sc.bv
  br i1 %sc.lt, label %sc.neg, label %sc.numge

sc.numge:
  %sc.gt = fcmp ogt double %sc.av, %sc.bv
  br i1 %sc.gt, label %sc.pos, label %sc.zero

sc.lexical:
  %sc.rc = call i32 @strcmp(i8* %as, i8* %bs)
  %sc.slt = icmp slt i32 %sc.rc, 0
  br i1 %sc.slt, label %sc.neg, label %sc.lexge

sc.lexge:
  %sc.sgt = icmp sgt i32 %sc.rc, 0
  br i1 %sc.sgt, label %sc.pos, label %sc.zero

sc.neg:
  ret i32 -1

sc.pos:
  ret i32 1

sc.zero:
  ret i32 0
}

define i1 @wam_awk_numeric_start(i8* %s) {
entry:
  br label %as.skip

as.skip:
  %as.p = phi i8* [ %s, %entry ], [ %as.pn, %as.blank ]
  %as.c = load i8, i8* %as.p
  %as.sp = icmp eq i8 %as.c, 32
  %as.tab = icmp eq i8 %as.c, 9
  %as.nl = icmp eq i8 %as.c, 10
  %as.b1 = or i1 %as.sp, %as.tab
  %as.isblank = or i1 %as.b1, %as.nl
  br i1 %as.isblank, label %as.blank, label %as.sign

as.blank:
  %as.pn = getelementptr i8, i8* %as.p, i64 1
  br label %as.skip

as.sign:
  %as.plus = icmp eq i8 %as.c, 43
  %as.minus = icmp eq i8 %as.c, 45
  %as.signed = or i1 %as.plus, %as.minus
  %as.p1 = getelementptr i8, i8* %as.p, i64 1
  %as.q = select i1 %as.signed, i8* %as.p1, i8* %as.p
  %as.d = load i8, i8* %as.q
  %as.ge0 = icmp uge i8 %as.d, 48
  %as.le9 = icmp ule i8 %as.d, 57
  %as.digit = and i1 %as.ge0, %as.le9
  %as.dot = icmp eq i8 %as.d, 46
  %as.lead = or i1 %as.digit, %as.dot
  br i1 %as.lead, label %as.hexcheck, label %as.no

as.hexcheck:
  %as.zero_digit = icmp eq i8 %as.d, 48
  %as.q1 = getelementptr i8, i8* %as.q, i64 1
  %as.x = load i8, i8* %as.q1
  %as.lx = icmp eq i8 %as.x, 120
  %as.ux = icmp eq i8 %as.x, 88
  %as.isx = or i1 %as.lx, %as.ux
  %as.hex = and i1 %as.zero_digit, %as.isx
  %as.ok = xor i1 %as.hex, true
  ret i1 %as.ok

as.no:
  ret i1 false
}

define double @wam_awk_strtod(i8* %s) {
entry:
  %aw.ok = call i1 @wam_awk_numeric_start(i8* %s)
  br i1 %aw.ok, label %aw.parse, label %aw.zero

aw.parse:
  %aw.v = call double @strtod(i8* %s, i8** null)
  ret double %aw.v

aw.zero:
  ret double 0.0
}

