target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"
declare i64 @write(i32, i8*, i64)
declare void @exit(i32)
declare i32 @fflush(i8*)


; awk `$(expr)` with a NEGATIVE index is a fatal error (gawk: "attempt to access
; field -1", exit 2), not an empty field. A computed field index -- `$(NF-1)` on an
; empty record -- is passed through here: returned unchanged when >= 0, otherwise
; the program stops with exit status 2. exit() flushes stdout, so every line printed
; before the bad access still appears, as in gawk. A call rather than an inline
; branch, so the caller stays one straight-line block and no phi predecessor moves.
@.wam_awk_negative_field_error = private constant [50 x i8] c"plawk: fatal: attempt to access a negative field\0A\00"

define i64 @wam_awk_field_index_checked(i64 %index) {
entry:
  %afic.neg = icmp slt i64 %index, 0
  br i1 %afic.neg, label %afic.fatal, label %afic.ok

afic.ok:
  ret i64 %index

afic.fatal:
  %afic.msg = getelementptr [50 x i8], [50 x i8]* @.wam_awk_negative_field_error, i64 0, i64 0
  %afic.written = call i64 @write(i32 2, i8* %afic.msg, i64 49)
  call void @exit(i32 2)
  unreachable
}
; awk `x / 0` and `x % 0` are fatal (gawk: "division by zero attempted", exit 2),
; not inf, nan or 0. Every division and `%` whose divisor is runtime data passes the
; divisor through here: returned unchanged when nonzero (-0.0 is zero), otherwise
; the program stops with exit status 2. Output is flushed before the message, so
; every line printed before the division appears, and ahead of the message, as in
; gawk. A call rather than an inline branch, like @wam_awk_field_index_checked, so
; the caller stays one block.
@.wam_awk_div_zero_error = private constant [42 x i8] c"plawk: fatal: division by zero attempted\0A\00"

define double @wam_awk_divisor_checked(double %den) {
entry:
  %adc.zero = fcmp oeq double %den, 0.0
  br i1 %adc.zero, label %adc.fatal, label %adc.ok

adc.ok:
  ret double %den

adc.fatal:
  call void @wam_awk_div_zero_fatal()
  unreachable
}

define i64 @wam_awk_divisor_checked_i64(i64 %den) {
entry:
  %adci.zero = icmp eq i64 %den, 0
  br i1 %adci.zero, label %adci.fatal, label %adci.ok

adci.ok:
  ret i64 %den

adci.fatal:
  call void @wam_awk_div_zero_fatal()
  unreachable
}

define void @wam_awk_div_zero_fatal() {
entry:
  %adz.fl = call i32 @fflush(i8* null)
  %adz.msg = getelementptr [42 x i8], [42 x i8]* @.wam_awk_div_zero_error, i64 0, i64 0
  %adz.written = call i64 @write(i32 2, i8* %adz.msg, i64 41)
  call void @exit(i32 2)
  unreachable
}
