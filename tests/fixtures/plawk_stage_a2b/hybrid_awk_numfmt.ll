; Hybrid reference extract for PLAWK Stage A2b (commit 1454df8cd25a0325be3cf6f8ad300a2e89c652d4)
; Source: templates/targets/llvm_wam/runtime/strnum.ll.mustache
; Symbols: wam_awk_num_is_integral, wam_awk_num_fmt, wam_print_awk_number,
;          wam_awk_num_text (+ @.wam_awk_int_fmt / @.wam_awk_ofmt)
; Deferred from hybrid: wam_awk_i64_text / @.wam_awk_i64_fmt (%ld + i64 ABI)
; Standalone host decls for smoke linking:
declare i32 @printf(i8*, ...)
declare i32 @snprintf(i8*, i64, i8*, ...)

; awk renders a number as TEXT (print, and CONVFMT for a string comparison) by
; one rule: an INTEGRAL value prints as an integer, every other value through
; "%.6g" (OFMT / CONVFMT). Raw "%g" printed 1250000 as 1.25e+06. Integral means:
; inside +-2^63 the value survives an i64 round trip; beyond it every finite double
; is integral; NaN and the infinities are not (they print through %.6g).
@.wam_awk_int_fmt = private constant [5 x i8] c"%.0f\00"
@.wam_awk_ofmt = private constant [5 x i8] c"%.6g\00"

define i1 @wam_awk_num_is_integral(double %v) {
entry:
  %ai.lo = fcmp oge double %v, 0xC3E0000000000000
  %ai.hi = fcmp olt double %v, 0x43E0000000000000
  %ai.in = and i1 %ai.lo, %ai.hi
  br i1 %ai.in, label %ai.round, label %ai.far

ai.round:
  %ai.t = fptosi double %v to i64
  %ai.b = sitofp i64 %ai.t to double
  %ai.eq = fcmp oeq double %ai.b, %v
  ret i1 %ai.eq

ai.far:
  %ai.inf = fcmp oeq double %v, 0x7FF0000000000000
  %ai.ninf = fcmp oeq double %v, 0xFFF0000000000000
  %ai.isinf = or i1 %ai.inf, %ai.ninf
  %ai.ord = fcmp ord double %v, %v
  %ai.notinf = xor i1 %ai.isinf, true
  %ai.res = and i1 %ai.ord, %ai.notinf
  ret i1 %ai.res
}

define i8* @wam_awk_num_fmt(double %v) {
entry:
  %af.int = call i1 @wam_awk_num_is_integral(double %v)
  %af.i = getelementptr [5 x i8], [5 x i8]* @.wam_awk_int_fmt, i64 0, i64 0
  %af.g = getelementptr [5 x i8], [5 x i8]* @.wam_awk_ofmt, i64 0, i64 0
  %af.f = select i1 %af.int, i8* %af.i, i8* %af.g
  ret i8* %af.f
}

; `print` of a double. Takes the caller format so the unset-aware render keeps
; working: an EMPTY format (an unset scalar) prints nothing.
define i32 @wam_print_awk_number(i8* %fmt, double %v) {
entry:
  %pn.c = load i8, i8* %fmt
  %pn.empty = icmp eq i8 %pn.c, 0
  br i1 %pn.empty, label %pn.none, label %pn.print

pn.none:
  ret i32 0

pn.print:
  ; + 0.0 turns -0.0 into +0.0: awk prints an integral zero as 0, never -0.
  %pn.v = fadd double %v, 0.0
  %pn.f = call i8* @wam_awk_num_fmt(double %pn.v)
  %pn.r = call i32 (i8*, ...) @printf(i8* %pn.f, double %pn.v)
  ret i32 %pn.r
}

; A number as awk TEXT for a string concatenation (`s = "n=" n`): the same rule as
; print -- integral as an integer, otherwise "%.6g" (CONVFMT) -- written into the
; caller's buffer, which is returned. The buffer is WAM_AWK_NUM_TEXT_CAP (400)
; bytes: the longest "%.0f" of a finite double is 309 digits plus a sign.
; + 0.0 turns -0.0 into +0.0, as print does.
define i8* @wam_awk_num_text(double %v, i8* %buf) {
entry:
  %at.v = fadd double %v, 0.0
  %at.f = call i8* @wam_awk_num_fmt(double %at.v)
  %at.n = call i32 (i8*, i64, i8*, ...) @snprintf(i8* %buf, i64 400, i8* %at.f, double %at.v)
  ret i8* %buf
}
