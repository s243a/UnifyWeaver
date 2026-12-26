; Prints every answer of one-argument predicates: a line "<key> <A1> <A1> ...".
; After an answer the driver backtracks into the machine, so no aggregate takes
; part. Prints `more` after 20 answers. The test appends this to the generated module
; and adds the keys, the PCs and @main.
declare i32 @fflush(i8*)
@ans.int = private constant [6 x i8] c" %lld\00"
@ans.other = private constant [7 x i8] c" tag%d\00"
@ans.more = private constant [6 x i8] c" more\00"
@ans.newline = private constant [2 x i8] c"\0A\00"

define void @ans.print(i8* %key, i32 %pc) {
entry:
  %code = load %Instruction*, %Instruction** @ans.code
  %code_len = load i32, i32* @ans.code_len
  %labels = load i32*, i32** @ans.labels
  %label_len = load i32, i32* @ans.label_len
  %vm = call %WamState* @wam_state_new(%Instruction* %code, i32 %code_len, i32* %labels, i32 %label_len)
  %unb = call %Value @value_unbound(i8* null)
  %addr = call i32 @wam_heap_push(%WamState* %vm, %Value %unb)
  %a1 = call %Value @value_ref(i32 %addr)
  call void @wam_set_pc(%WamState* %vm, i32 %pc)
  call void @wam_set_reg(%WamState* %vm, i32 0, %Value %a1)
  call i32 (i8*, ...) @printf(i8* %key)
  %first = call i1 @run_loop(%WamState* %vm)
  br i1 %first, label %answer, label %done

answer:
  %n = phi i32 [ 0, %entry ], [ %n1, %next ]
  %full = icmp eq i32 %n, 20
  br i1 %full, label %limit, label %show

limit:
  call i32 (i8*, ...) @printf(i8* getelementptr ([6 x i8], [6 x i8]* @ans.more, i32 0, i32 0))
  br label %done

show:
  %v = call %Value @wam_deref_value(%WamState* %vm, %Value %a1)
  %tag = extractvalue %Value %v, 0
  %payload = extractvalue %Value %v, 1
  %is_int = icmp eq i32 %tag, 1
  br i1 %is_int, label %int, label %other

int:
  call i32 (i8*, ...) @printf(i8* getelementptr ([6 x i8], [6 x i8]* @ans.int, i32 0, i32 0), i64 %payload)
  br label %more

other:
  call i32 (i8*, ...) @printf(i8* getelementptr ([7 x i8], [7 x i8]* @ans.other, i32 0, i32 0), i32 %tag)
  br label %more

more:
  %n1 = add i32 %n, 1
  br label %redo

redo:
  %has = call i1 @backtrack(%WamState* %vm)
  br i1 %has, label %next, label %done

next:
  call void @wam_set_halted(%WamState* %vm, i1 false)
  %ok = call i1 @run_loop(%WamState* %vm)
  br i1 %ok, label %answer, label %done

done:
  call i32 (i8*, ...) @printf(i8* getelementptr ([2 x i8], [2 x i8]* @ans.newline, i32 0, i32 0))
  call i32 @fflush(i8* null)
  call void @wam_state_free(%WamState* %vm)
  ret void
}
