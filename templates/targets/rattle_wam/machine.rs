// ---------------------------------------------------------------------------
// Rattle baseline WAM runtime (stage 5, slices W1 to W3).
// docs/proposals/RATTLE_STAGE5_WAM_PLAN.md. A fixed template: the generator
// appends the program, its name tables and a driver main. Rust dialect only.
// No unsafe, no printing: every stop is a value that main reports.
// ---------------------------------------------------------------------------

/// A heap or register cell. Ref(a) with heap[a] == Ref(a) is unbound.
/// Str(a) points at a Fun header; Lis(a) at a head and a tail.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cell {
    Ref(u32),
    Atom(u32),
    Int(i64),
    Str(u32),
    Lis(u32),
    Fun(u32, u8),
}

/// A register: argument, temporary, or permanent (a slot of the current
/// environment). Indexes are zero-based.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reg {
    A(u32),
    X(u32),
    Y(u32),
}

/// An indexing target: the next instruction, failure, or a clause entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Next,
    Fail,
    Pc(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Builtin {
    Is,
    Lt,
    Gt,
    Le,
    Ge,
    ArEq,
    ArNe,
    Unify,
    /// true/0 and fail/0 (false/0 too): no arguments read.
    True,
    Fail,
}

/// The W1 and W2 instruction set. Functors are (functor id, arity); labels
/// are resolved to program counters at generation.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Instr {
    GetVariable(Reg, Reg),
    GetValue(Reg, Reg),
    GetConstant(Cell, Reg),
    GetList(Reg),
    GetStructure(u32, u8, Reg),
    UnifyVariable(Reg),
    UnifyValue(Reg),
    UnifyConstant(Cell),
    PutVariable(Reg, Reg),
    PutValue(Reg, Reg),
    PutConstant(Cell, Reg),
    PutList(Reg),
    /// put_structure '[|]'/2 and put_structure F: the flag is the generator's
    /// bind-through decision (the register holds a placeholder to bind).
    PutCons(Reg, bool),
    PutStructure(u32, u8, Reg, bool),
    SetVariable(Reg),
    SetValue(Reg),
    SetConstant(Cell),
    Allocate(u32),
    Deallocate,
    Call(u32),
    Execute(u32),
    Proceed,
    /// Alternative, predicate arity, and whether the choice point also saves
    /// the temporaries: true for a choice inside a clause body (if-then-else,
    /// disjunction, negation), whose alternative may read a temporary set
    /// before it; false at a clause boundary.
    TryMeElse(u32, u32, bool),
    RetryMeElse(u32),
    TrustMe,
    /// A dispatch chain for one key that several clauses match (W2): try
    /// pushes a choice point whose alternative is the next instruction and
    /// jumps to a clause body; retry moves the alternative on; trust pops it.
    Try(u32, u32),
    Retry(u32),
    Trust(u32),
    Jump(u32),
    /// get_level Yn: the choice-point count, kept in a permanent register.
    GetLevel(Reg),
    /// cut Yn: drop every choice point above the level kept in Yn (the
    /// if-then-else condition's cut, and \+ as (G -> fail ; true)).
    CutTo(Reg),
    /// builtin_call !/0, the clause's cut: drop every choice point made since
    /// the predicate was called. The flag is the generator's decision: true
    /// reads the level the clause's environment saved at allocate, false the
    /// cut register (a clause with no environment has made no call yet).
    Cut(bool),
    /// Register, predicate arity, constants, functors, list target. A missing
    /// constant or functor fails; an unbound register falls through.
    SwitchOnTerm(Reg, u32, Vec<(Cell, Target)>, Vec<(u32, Target)>, Target),
    /// Register, predicate arity, constants, target on a miss.
    SwitchOnConstant(Reg, u32, Vec<(Cell, Target)>, Target),
    Builtin(Builtin),
}

/// Why a run stopped without an answer. main maps each to an exit status.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Stop {
    /// An i64 overflow (exit 3).
    Overflow(String),
    /// An arithmetic instantiation, type or evaluable error (exit 4).
    Arith(String),
    /// Step fuel or the heap limit used up (exit 5). Heap cells are capped;
    /// frames, choice points, the trail and the work stacks of unification,
    /// arithmetic and printing are bounded through fuel (each push costs a
    /// step, or a step per functor's arguments).
    Resource(String),
    /// An answer this slice can't print as SWI does (exit 6).
    Unprintable(String),
    /// A broken machine invariant (exit 7).
    Machine(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Idle,
    Read,
    Write,
}

/// A term of the arithmetic walk: a value to evaluate, or an operation to
/// apply to the two values on top.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Eval {
    Term(Cell),
    Add,
    Sub,
    Mul,
}

/// A step of the printing walk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Show {
    Term(Cell),
    Tail(Cell),
    Text(&'static str),
    Unmark(u32),
}

/// The functor ids the generator always gives the evaluable operations, and
/// the atom id of [].
const FUN_ADD: u32 = 0;
const FUN_SUB: u32 = 1;
const FUN_MUL: u32 = 2;
const ATOM_NIL: u32 = 0;

/// No environment; the continuation of the query.
const NONE: u32 = u32::MAX;
const HALT: u32 = u32::MAX;
/// The address an unset register points at: never a heap address.
const UNSET: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct Frame {
    prev: u32,
    cont: u32,
    /// The cut level of the clause that allocated this frame.
    b0: u32,
    y: Vec<Cell>,
}

/// A choice point saves the argument registers (the predicate's arity) and
/// the machine's tops. Temporaries (X) are volatile: the shared compiler never
/// reads one across a clause boundary, and backtrack clears them. Frames stay
/// in place: no frame at or below a choice point's frame count is popped while
/// it exists, and backtrack truncates the frame stack to that count.
#[derive(Clone, Debug)]
struct Choice {
    alt: u32,
    e: u32,
    cont: u32,
    trail: usize,
    heap: usize,
    frames: usize,
    ytrail: usize,
    b0: u32,
    args: Vec<Cell>,
    /// The temporaries, saved only for a choice inside a clause body.
    temps: Option<Vec<Cell>>,
}

/// One functor: its name's atom id, its arity, and whether SWI prints it as
/// an operator or other special form (refused at print time in W1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FunctorInfo {
    name: u32,
    arity: u8,
    special: bool,
}

struct Machine {
    heap: Vec<Cell>,
    a: Vec<Cell>,
    x: Vec<Cell>,
    frames: Vec<Frame>,
    e: u32,
    choices: Vec<Choice>,
    /// The cut register: the choice-point count when the running predicate
    /// was called.
    b0: u32,
    trail: Vec<u32>,
    /// Permanent-register writes to a frame older than the newest choice
    /// point: (frame, slot, old value), undone on backtracking (W2: the
    /// generator moves a temporary live across a call into a permanent
    /// register, which a clause may write again after a choice point).
    ytrail: Vec<(u32, u32, Cell)>,
    pc: u32,
    cont: u32,
    s: u32,
    s_end: u32,
    mode: Mode,
    ctx: Vec<(u32, u32, Mode)>,
    fuel: u64,
    heap_limit: usize,
    atoms: Vec<&'static str>,
    functors: Vec<FunctorInfo>,
    /// Printing's marks: the addresses on the path from the root of the term
    /// being printed. Kept between answers (all false then) and only ever
    /// grown to the heap's length, a step of fuel per cell: over a run,
    /// printing costs what it prints plus one pass over the largest heap.
    marks: Vec<bool>,
}

impl Machine {
    fn new(a_regs: usize, x_regs: usize, fuel: u64, heap_limit: usize,
           atoms: Vec<&'static str>, functors: Vec<FunctorInfo>) -> Machine {
        // heap_limit stays below UNSET, so every heap address fits a u32.
        let limit = if heap_limit < (u32::MAX - 1) as usize { heap_limit } else { (u32::MAX - 1) as usize };
        Machine {
            heap: Vec::new(),
            a: vec![Cell::Ref(UNSET); a_regs],
            x: vec![Cell::Ref(UNSET); x_regs],
            frames: Vec::new(),
            e: NONE,
            choices: Vec::new(),
            b0: 0,
            trail: Vec::new(),
            ytrail: Vec::new(),
            pc: 0,
            cont: HALT,
            s: 0,
            s_end: 0,
            mode: Mode::Idle,
            ctx: Vec::new(),
            fuel,
            heap_limit: limit,
            atoms,
            functors,
            marks: Vec::new(),
        }
    }

    fn tick(&mut self) -> Result<(), Stop> {
        if self.fuel == 0 {
            return Err(Stop::Resource(String::from("step fuel exhausted")));
        }
        self.fuel -= 1;
        Ok(())
    }

    fn broken(what: &str) -> Stop {
        Stop::Machine(String::from(what))
    }

    // --- heap ---

    fn at(&self, addr: u32) -> Result<Cell, Stop> {
        match self.heap.get(addr as usize) {
            Some(c) => Ok(*c),
            None => Err(Machine::broken("heap address out of range")),
        }
    }

    fn put(&mut self, addr: u32, c: Cell) -> Result<(), Stop> {
        match self.heap.get_mut(addr as usize) {
            Some(slot) => {
                *slot = c;
                Ok(())
            }
            None => Err(Machine::broken("heap address out of range")),
        }
    }

    /// The next heap address, checked against the heap limit.
    fn top(&self) -> Result<u32, Stop> {
        let len = self.heap.len();
        if len >= self.heap_limit {
            return Err(Stop::Resource(String::from("heap limit reached")));
        }
        Ok(len as u32)
    }

    fn new_var(&mut self) -> Result<Cell, Stop> {
        let a = self.top()?;
        self.heap.push(Cell::Ref(a));
        Ok(Cell::Ref(a))
    }

    /// Allocates n unbound cells and returns the first address.
    fn new_vars(&mut self, n: u32) -> Result<u32, Stop> {
        let first = self.top()?;
        let mut i = 0;
        while i < n {
            self.new_var()?;
            i += 1;
        }
        Ok(first)
    }

    /// A header and its unbound arguments; returns the header's address.
    fn new_struct(&mut self, f: u32, n: u8) -> Result<u32, Stop> {
        let h = self.top()?;
        self.heap.push(Cell::Fun(f, n));
        self.new_vars(n as u32)?;
        Ok(h)
    }

    fn deref(&mut self, c0: Cell) -> Result<Cell, Stop> {
        let mut c = c0;
        loop {
            match c {
                Cell::Ref(a) => {
                    if a == UNSET {
                        return Err(Machine::broken("read of an unset register"));
                    }
                    let v = self.at(a)?;
                    if v == Cell::Ref(a) {
                        return Ok(c);
                    }
                    self.tick()?;
                    c = v;
                }
                _ => return Ok(c),
            }
        }
    }

    fn bind(&mut self, addr: u32, c: Cell) -> Result<(), Stop> {
        self.put(addr, c)?;
        self.trail.push(addr);
        Ok(())
    }

    /// Unification without occurs check, as in SWI. Each pair is a step.
    fn unify(&mut self, x0: Cell, y0: Cell) -> Result<bool, Stop> {
        let mut todo: Vec<(Cell, Cell)> = vec![(x0, y0)];
        while let Some((p, q)) = todo.pop() {
            self.tick()?;
            let x = self.deref(p)?;
            let y = self.deref(q)?;
            if x == y {
                continue;
            }
            match (x, y) {
                (Cell::Ref(ax), Cell::Ref(ay)) => {
                    // The younger variable points at the older one.
                    if ax < ay {
                        self.bind(ay, x)?;
                    } else {
                        self.bind(ax, y)?;
                    }
                }
                (Cell::Ref(ax), _) => self.bind(ax, y)?,
                (_, Cell::Ref(ay)) => self.bind(ay, x)?,
                (Cell::Lis(px), Cell::Lis(py)) => {
                    let (hx, hy) = (self.at(px)?, self.at(py)?);
                    let (tx, ty) = (self.at(px + 1)?, self.at(py + 1)?);
                    todo.push((tx, ty));
                    todo.push((hx, hy));
                }
                (Cell::Str(px), Cell::Str(py)) => {
                    let fx = self.at(px)?;
                    if fx != self.at(py)? {
                        return Ok(false);
                    }
                    let n = match fx {
                        Cell::Fun(_, n) => n as u32,
                        _ => return Err(Machine::broken("structure without a header")),
                    };
                    let mut i = n;
                    while i >= 1 {
                        let (ax, ay) = (self.at(px + i)?, self.at(py + i)?);
                        todo.push((ax, ay));
                        i -= 1;
                    }
                }
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    // --- registers ---

    fn reg(&self, r: Reg) -> Result<Cell, Stop> {
        let c = self.peek(r)?;
        if c == Cell::Ref(UNSET) {
            return Err(Machine::broken("read of an unset register"));
        }
        Ok(c)
    }

    /// A register's raw content, unset included.
    fn peek(&self, r: Reg) -> Result<Cell, Stop> {
        let got = match r {
            Reg::A(i) => self.a.get(i as usize).copied(),
            Reg::X(i) => self.x.get(i as usize).copied(),
            Reg::Y(i) => match self.frames.get(self.e as usize) {
                Some(f) => f.y.get(i as usize).copied(),
                None => None,
            },
        };
        match got {
            Some(c) => Ok(c),
            None => Err(Machine::broken("register out of range")),
        }
    }

    fn set(&mut self, r: Reg, c: Cell) -> Result<(), Stop> {
        if let Reg::Y(i) = r {
            let protected = match self.choices.last() {
                Some(b) => (self.e as usize) < b.frames,
                None => false,
            };
            if protected {
                let old = self.peek(r)?;
                self.tick()?;
                self.ytrail.push((self.e, i, old));
            }
        }
        let slot = match r {
            Reg::A(i) => self.a.get_mut(i as usize),
            Reg::X(i) => self.x.get_mut(i as usize),
            Reg::Y(i) => match self.frames.get_mut(self.e as usize) {
                Some(f) => f.y.get_mut(i as usize),
                None => None,
            },
        };
        match slot {
            Some(s) => {
                *s = c;
                Ok(())
            }
            None => Err(Machine::broken("register out of range")),
        }
    }

    // --- structure contexts (read and write mode) ---

    /// A new context; an unfinished one is suspended until this one ends.
    fn begin(&mut self, s: u32, end: u32, mode: Mode) {
        if self.mode != Mode::Idle && self.s < self.s_end {
            self.ctx.push((self.s, self.s_end, self.mode));
        }
        self.s = s;
        self.s_end = end;
        self.mode = mode;
    }

    fn advance(&mut self) {
        self.s += 1;
        if self.s >= self.s_end {
            match self.ctx.pop() {
                Some((s, e, m)) => {
                    self.s = s;
                    self.s_end = e;
                    self.mode = m;
                }
                None => self.mode = Mode::Idle,
            }
        }
    }

    /// The current argument slot, in the given modes.
    fn slot(&self, write_only: bool) -> Result<u32, Stop> {
        let ok = match self.mode {
            Mode::Write => true,
            Mode::Read => !write_only,
            Mode::Idle => false,
        };
        if !ok || self.s >= self.s_end {
            return Err(Machine::broken("argument instruction outside a structure"));
        }
        Ok(self.s)
    }

    /// Calls, returns and builtins need every structure finished.
    fn settled(&mut self) -> Result<(), Stop> {
        if self.mode != Mode::Idle || !self.ctx.is_empty() {
            return Err(Machine::broken("unfinished structure at a call or return"));
        }
        Ok(())
    }

    // --- choice points ---

    /// The choice-point count as a level.
    fn level(&self) -> Result<u32, Stop> {
        let n = self.choices.len();
        if n >= u32::MAX as usize {
            return Err(Stop::Resource(String::from("choice point limit reached")));
        }
        Ok(n as u32)
    }

    fn push_choice(&mut self, alt: u32, arity: u32, save_temps: bool) -> Result<(), Stop> {
        let n = arity as usize;
        if n > self.a.len() {
            return Err(Machine::broken("arity above the argument registers"));
        }
        let mut args: Vec<Cell> = Vec::new();
        let mut i = 0;
        while i < n {
            args.push(self.a[i]);
            i += 1;
        }
        let temps = if save_temps { Some(self.x.clone()) } else { None };
        self.choices.push(Choice {
            alt,
            e: self.e,
            cont: self.cont,
            trail: self.trail.len(),
            heap: self.heap.len(),
            frames: self.frames.len(),
            ytrail: self.ytrail.len(),
            b0: self.b0,
            args,
            temps,
        });
        Ok(())
    }

    /// Drops every choice point above the level, then every frame that
    /// neither a remaining choice point nor the current environment chain
    /// can return to (a frame's prev is always below it).
    fn cut_to(&mut self, level: u32) -> Result<(), Stop> {
        self.settled()?;
        let lv = level as usize;
        // A level comes from a count taken before every choice point above
        // it, which backtracking can't drop below while the cut is reachable.
        if lv > self.choices.len() {
            return Err(Machine::broken("cut level above the choice points"));
        }
        self.choices.truncate(lv);
        let mut keep = match self.choices.last() {
            Some(b) => b.frames,
            None => 0,
        };
        if self.e != NONE && (self.e as usize) + 1 > keep {
            keep = (self.e as usize) + 1;
        }
        if self.frames.len() > keep {
            self.frames.truncate(keep);
        }
        Ok(())
    }

    /// Restores the newest choice point; false when there is none.
    fn backtrack(&mut self) -> Result<bool, Stop> {
        let b = match self.choices.last() {
            Some(b) => b.clone(),
            None => return Ok(false),
        };
        while self.trail.len() > b.trail {
            if let Some(addr) = self.trail.pop() {
                if (addr as usize) < self.heap.len() {
                    self.put(addr, Cell::Ref(addr))?;
                }
            }
        }
        self.heap.truncate(b.heap);
        self.frames.truncate(b.frames);
        while self.ytrail.len() > b.ytrail {
            if let Some((f, i, old)) = self.ytrail.pop() {
                if let Some(frame) = self.frames.get_mut(f as usize) {
                    match frame.y.get_mut(i as usize) {
                        Some(slot) => *slot = old,
                        None => return Err(Machine::broken("permanent trail slot out of range")),
                    }
                }
            }
        }
        self.e = b.e;
        self.cont = b.cont;
        self.b0 = b.b0;
        let mut i = 0;
        while i < b.args.len() {
            self.a[i] = b.args[i];
            i += 1;
        }
        self.pc = b.alt;
        self.mode = Mode::Idle;
        self.ctx.clear();
        // Temporaries are not live across a clause boundary, so a clause's
        // choice point doesn't save them; they are cleared, so a stale address
        // into the truncated heap can't be read (a read is exit 7). A choice
        // inside a clause body saved them (they hold addresses below its heap
        // top), and they are restored.
        match b.temps {
            Some(xs) => {
                if xs.len() != self.x.len() {
                    return Err(Machine::broken("saved temporaries of another size"));
                }
                self.x = xs;
            }
            None => {
                let mut j = 0;
                while j < self.x.len() {
                    self.x[j] = Cell::Ref(UNSET);
                    j += 1;
                }
            }
        }
        Ok(true)
    }

    /// Enters an indexed clause: a retry_me_else entry gets a choice point for
    /// the clauses after it, a trust_me entry none.
    fn enter(&mut self, prog: &[Instr], t: Target, arity: u32) -> Result<bool, Stop> {
        match t {
            Target::Next => {
                self.pc += 1;
                Ok(true)
            }
            Target::Fail => Ok(false),
            Target::Pc(p) => {
                match prog.get(p as usize) {
                    Some(Instr::RetryMeElse(alt)) => {
                        self.push_choice(*alt, arity, false)?;
                        self.pc = p + 1;
                    }
                    Some(Instr::TrustMe) => self.pc = p + 1,
                    Some(_) => self.pc = p,
                    None => return Err(Machine::broken("indexing target out of range")),
                }
                Ok(true)
            }
        }
    }

    fn const_target(table: &[(Cell, Target)], key: Cell) -> Option<Target> {
        for (k, t) in table {
            if *k == key {
                return Some(*t);
            }
        }
        None
    }

    // --- arithmetic ---

    fn eval(&mut self, c: Cell) -> Result<i64, Stop> {
        let mut todo: Vec<Eval> = vec![Eval::Term(c)];
        let mut vals: Vec<i64> = Vec::new();
        while let Some(step) = todo.pop() {
            self.tick()?;
            match step {
                Eval::Term(t) => match self.deref(t)? {
                    Cell::Int(n) => vals.push(n),
                    Cell::Ref(_) => {
                        return Err(Stop::Arith(String::from("arguments are not sufficiently instantiated")));
                    }
                    Cell::Str(p) => {
                        let (f, n) = match self.at(p)? {
                            Cell::Fun(f, n) => (f, n),
                            _ => return Err(Machine::broken("structure without a header")),
                        };
                        let op = if n == 2 && f == FUN_ADD {
                            Eval::Add
                        } else if n == 2 && f == FUN_SUB {
                            Eval::Sub
                        } else if n == 2 && f == FUN_MUL {
                            Eval::Mul
                        } else {
                            let mut msg = String::from("not an evaluable this slice supports: ");
                            msg.push_str(self.functor_name(f));
                            msg.push('/');
                            msg.push_str(&n.to_string());
                            return Err(Stop::Arith(msg));
                        };
                        let (l, r) = (self.at(p + 1)?, self.at(p + 2)?);
                        todo.push(op);
                        todo.push(Eval::Term(r));
                        todo.push(Eval::Term(l));
                    }
                    Cell::Atom(id) => {
                        let mut msg = String::from("type_error(evaluable, ");
                        msg.push_str(self.atom_name(id));
                        msg.push_str("/0)");
                        return Err(Stop::Arith(msg));
                    }
                    Cell::Lis(_) => {
                        return Err(Stop::Arith(String::from("type_error(evaluable, '[|]'/2)")));
                    }
                    Cell::Fun(_, _) => return Err(Machine::broken("header as a term")),
                },
                _ => {
                    let r = vals.pop();
                    let l = vals.pop();
                    let (l, r) = match (l, r) {
                        (Some(l), Some(r)) => (l, r),
                        _ => return Err(Machine::broken("arithmetic stack underflow")),
                    };
                    let v = match step {
                        Eval::Add => l.checked_add(r),
                        Eval::Sub => l.checked_sub(r),
                        _ => l.checked_mul(r),
                    };
                    match v {
                        Some(v) => vals.push(v),
                        None => {
                            return Err(Stop::Overflow(String::from("integer overflow: the value leaves the i64 range")));
                        }
                    }
                }
            }
        }
        match (vals.pop(), vals.is_empty()) {
            (Some(v), true) => Ok(v),
            _ => Err(Machine::broken("arithmetic stack not balanced")),
        }
    }

    fn builtin(&mut self, b: Builtin) -> Result<bool, Stop> {
        match b {
            Builtin::True => return Ok(true),
            Builtin::Fail => return Ok(false),
            _ => {}
        }
        let x = self.reg(Reg::A(0))?;
        let y = self.reg(Reg::A(1))?;
        match b {
            Builtin::Unify => self.unify(x, y),
            Builtin::Is => {
                let v = self.eval(y)?;
                self.unify(x, Cell::Int(v))
            }
            _ => {
                let l = self.eval(x)?;
                let r = self.eval(y)?;
                Ok(match b {
                    Builtin::Lt => l < r,
                    Builtin::Gt => l > r,
                    Builtin::Le => l <= r,
                    Builtin::Ge => l >= r,
                    Builtin::ArEq => l == r,
                    _ => l != r,
                })
            }
        }
    }

    // --- one instruction ---

    /// Runs the instruction at pc. Ok(false) means the instruction failed.
    fn step(&mut self, prog: &[Instr]) -> Result<bool, Stop> {
        let pc = self.pc;
        let instr = match prog.get(pc as usize) {
            Some(i) => i,
            None => return Err(Machine::broken("program counter out of range")),
        };
        match instr {
            Instr::GetVariable(r, ai) => {
                let v = self.reg(*ai)?;
                self.set(*r, v)?;
            }
            Instr::GetValue(r, ai) => {
                let (x, y) = (self.reg(*r)?, self.reg(*ai)?);
                if !self.unify(x, y)? {
                    return Ok(false);
                }
            }
            Instr::GetConstant(c, ai) => {
                let v = self.reg(*ai)?;
                if !self.unify(v, *c)? {
                    return Ok(false);
                }
            }
            Instr::GetList(r) => {
                let v = self.reg(*r)?;
                match self.deref(v)? {
                    Cell::Ref(a) => {
                        let h = self.new_vars(2)?;
                        self.bind(a, Cell::Lis(h))?;
                        self.set(*r, Cell::Lis(h))?;
                        self.begin(h, h + 2, Mode::Write);
                    }
                    Cell::Lis(p) => self.begin(p, p + 2, Mode::Read),
                    _ => return Ok(false),
                }
            }
            Instr::GetStructure(f, n, r) => {
                let v = self.reg(*r)?;
                match self.deref(v)? {
                    Cell::Ref(a) => {
                        let h = self.new_struct(*f, *n)?;
                        self.bind(a, Cell::Str(h))?;
                        self.set(*r, Cell::Str(h))?;
                        self.begin(h + 1, h + 1 + *n as u32, Mode::Write);
                    }
                    Cell::Str(p) => {
                        if self.at(p)? != Cell::Fun(*f, *n) {
                            return Ok(false);
                        }
                        self.begin(p + 1, p + 1 + *n as u32, Mode::Read);
                    }
                    _ => return Ok(false),
                }
            }
            Instr::UnifyVariable(r) => {
                let s = self.slot(false)?;
                let c = if self.mode == Mode::Read { self.at(s)? } else { Cell::Ref(s) };
                self.set(*r, c)?;
                self.advance();
            }
            Instr::UnifyValue(r) => {
                let s = self.slot(false)?;
                let v = self.reg(*r)?;
                if self.mode == Mode::Read {
                    let here = self.at(s)?;
                    if !self.unify(here, v)? {
                        return Ok(false);
                    }
                } else {
                    self.put(s, v)?;
                }
                self.advance();
            }
            Instr::UnifyConstant(c) => {
                let s = self.slot(false)?;
                if self.mode == Mode::Read {
                    let here = self.at(s)?;
                    if !self.unify(here, *c)? {
                        return Ok(false);
                    }
                } else {
                    self.put(s, *c)?;
                }
                self.advance();
            }
            Instr::PutVariable(r, dest) => {
                let v = self.new_var()?;
                self.set(*r, v)?;
                // Yn, Yn initialises one slot. Trail that write only once.
                if dest != r {
                    self.set(*dest, v)?;
                }
            }
            Instr::PutValue(r, ai) => {
                let v = self.reg(*r)?;
                self.set(*ai, v)?;
            }
            Instr::PutConstant(c, ai) => self.set(*ai, *c)?,
            Instr::PutList(r) => {
                let h = self.new_vars(2)?;
                self.set(*r, Cell::Lis(h))?;
                self.begin(h, h + 2, Mode::Write);
            }
            Instr::PutCons(r, through) => {
                let h = self.new_vars(2)?;
                self.bind_through(*r, Cell::Lis(h), *through)?;
                self.begin(h, h + 2, Mode::Write);
            }
            Instr::PutStructure(f, n, r, through) => {
                let h = self.new_struct(*f, *n)?;
                self.bind_through(*r, Cell::Str(h), *through)?;
                self.begin(h + 1, h + 1 + *n as u32, Mode::Write);
            }
            Instr::SetVariable(r) => {
                let s = self.slot(true)?;
                self.set(*r, Cell::Ref(s))?;
                self.advance();
            }
            Instr::SetValue(r) => {
                let s = self.slot(true)?;
                let v = self.reg(*r)?;
                self.put(s, v)?;
                self.advance();
            }
            Instr::SetConstant(c) => {
                let s = self.slot(true)?;
                self.put(s, *c)?;
                self.advance();
            }
            Instr::Allocate(n) => {
                self.settled()?;
                if self.frames.len() >= (u32::MAX - 1) as usize {
                    return Err(Stop::Resource(String::from("environment limit reached")));
                }
                let frame = Frame { prev: self.e, cont: self.cont, b0: self.b0, y: vec![Cell::Ref(UNSET); *n as usize] };
                self.e = self.frames.len() as u32;
                self.frames.push(frame);
            }
            Instr::Deallocate => {
                self.settled()?;
                let (prev, cont) = match self.frames.get(self.e as usize) {
                    Some(f) => (f.prev, f.cont),
                    None => return Err(Machine::broken("deallocate without an environment")),
                };
                let old = self.e as usize;
                self.cont = cont;
                self.e = prev;
                // The top frame goes when no choice point can return to it.
                let kept = match self.choices.last() {
                    Some(b) => b.frames,
                    None => 0,
                };
                if old + 1 == self.frames.len() && old >= kept {
                    self.frames.pop();
                }
            }
            Instr::Call(p) => {
                self.settled()?;
                self.b0 = self.level()?;
                self.cont = pc + 1;
                self.pc = *p;
                return Ok(true);
            }
            Instr::Execute(p) => {
                self.settled()?;
                self.b0 = self.level()?;
                self.pc = *p;
                return Ok(true);
            }
            Instr::Proceed => {
                self.settled()?;
                self.pc = self.cont;
                return Ok(true);
            }
            Instr::TryMeElse(alt, arity, temps) => self.push_choice(*alt, *arity, *temps)?,
            Instr::RetryMeElse(alt) => match self.choices.last_mut() {
                Some(b) => b.alt = *alt,
                None => return Err(Machine::broken("retry_me_else without a choice point")),
            },
            Instr::TrustMe => {
                if self.choices.pop().is_none() {
                    return Err(Machine::broken("trust_me without a choice point"));
                }
            }
            Instr::Try(t, arity) => {
                self.push_choice(pc + 1, *arity, false)?;
                self.pc = *t;
                return Ok(true);
            }
            Instr::Retry(t) => {
                match self.choices.last_mut() {
                    Some(b) => b.alt = pc + 1,
                    None => return Err(Machine::broken("retry without a choice point")),
                }
                self.pc = *t;
                return Ok(true);
            }
            Instr::Trust(t) => {
                if self.choices.pop().is_none() {
                    return Err(Machine::broken("trust without a choice point"));
                }
                self.pc = *t;
                return Ok(true);
            }
            Instr::Jump(t) => {
                self.settled()?;
                self.pc = *t;
                return Ok(true);
            }
            Instr::GetLevel(r) => {
                let lv = self.level()?;
                self.set(*r, Cell::Int(lv as i64))?;
            }
            Instr::CutTo(r) => {
                let lv = match self.reg(*r)? {
                    Cell::Int(n) if n >= 0 && n < u32::MAX as i64 => n as u32,
                    _ => return Err(Machine::broken("cut register holds no level")),
                };
                self.cut_to(lv)?;
            }
            Instr::Cut(from_frame) => {
                let lv = if *from_frame {
                    match self.frames.get(self.e as usize) {
                        Some(f) => f.b0,
                        None => return Err(Machine::broken("clause cut without an environment")),
                    }
                } else {
                    self.b0
                };
                self.cut_to(lv)?;
            }
            Instr::SwitchOnTerm(r, arity, consts, funs, list) => {
                let v = self.reg(*r)?;
                let t = match self.deref(v)? {
                    Cell::Ref(_) => Target::Next,
                    Cell::Lis(_) => *list,
                    Cell::Str(p) => {
                        let f = match self.at(p)? {
                            Cell::Fun(f, _) => f,
                            _ => return Err(Machine::broken("structure without a header")),
                        };
                        let mut found = Target::Fail;
                        for (k, t) in funs {
                            if *k == f {
                                found = *t;
                                break;
                            }
                        }
                        found
                    }
                    key => match Machine::const_target(consts, key) {
                        Some(t) => t,
                        None => Target::Fail,
                    },
                };
                return self.enter(prog, t, *arity);
            }
            Instr::SwitchOnConstant(r, arity, consts, miss) => {
                let v = self.reg(*r)?;
                let t = match self.deref(v)? {
                    Cell::Ref(_) => Target::Next,
                    key => match Machine::const_target(consts, key) {
                        Some(t) => t,
                        None => *miss,
                    },
                };
                return self.enter(prog, t, *arity);
            }
            Instr::Builtin(b) => {
                self.settled()?;
                if !self.builtin(*b)? {
                    return Ok(false);
                }
            }
        }
        self.pc = pc + 1;
        Ok(true)
    }

    /// put_structure into a register the generator marked as holding a
    /// placeholder (the shared compiler builds nested arguments top down):
    /// the placeholder, which must still be unbound, is bound to the new
    /// structure. Otherwise the register is just set.
    fn bind_through(&mut self, r: Reg, c: Cell, through: bool) -> Result<(), Stop> {
        if through {
            let cur = self.reg(r)?;
            match self.deref(cur)? {
                Cell::Ref(a) => self.bind(a, c)?,
                _ => return Err(Machine::broken("put_structure placeholder already bound")),
            }
        }
        self.set(r, c)
    }

    /// Runs the query at entry with the given arguments to its first answer:
    /// Ok(true) on success, Ok(false) on failure.
    fn run(&mut self, prog: &[Instr], entry: u32, args: &[Cell]) -> Result<bool, Stop> {
        if args.len() > self.a.len() {
            return Err(Machine::broken("query arity above the argument registers"));
        }
        let mut i = 0;
        while i < args.len() {
            self.a[i] = args[i];
            i += 1;
        }
        self.pc = entry;
        self.cont = HALT;
        self.e = NONE;
        self.b0 = self.level()?;
        self.resume(prog)
    }

    /// The next answer after one (W3): backtracks into the newest choice
    /// point the last answer left, as a fail right after the query would, and
    /// runs on. Ok(false) when none is left, then and on every later call.
    fn redo(&mut self, prog: &[Instr]) -> Result<bool, Stop> {
        if !self.backtrack()? {
            return Ok(false);
        }
        self.resume(prog)
    }

    /// Runs from pc to the next answer (true) or to final failure (false).
    fn resume(&mut self, prog: &[Instr]) -> Result<bool, Stop> {
        loop {
            if self.pc == HALT {
                return Ok(true);
            }
            self.tick()?;
            if !self.step(prog)? && !self.backtrack()? {
                return Ok(false);
            }
        }
    }

    // --- input and output ---

    fn int_list(&mut self, items: &[i64]) -> Result<Cell, Stop> {
        let mut list = Cell::Atom(ATOM_NIL);
        let mut i = items.len();
        while i > 0 {
            i -= 1;
            let h = self.top()?;
            self.heap.push(Cell::Int(items[i]));
            self.top()?;
            self.heap.push(list);
            list = Cell::Lis(h);
        }
        Ok(list)
    }

    fn atom_name(&self, id: u32) -> &'static str {
        match self.atoms.get(id as usize) {
            Some(t) => t,
            None => "<unknown atom>",
        }
    }

    fn functor_name(&self, f: u32) -> &'static str {
        match self.functors.get(f as usize) {
            Some(info) => self.atom_name(info.name),
            None => "<unknown functor>",
        }
    }

    /// The term as SWI's print/1 writes it, for the terms this slice prints.
    /// A cyclic term or an operator term is refused (Stop::Unprintable).
    fn render(&mut self, c: Cell) -> Result<String, Stop> {
        while self.marks.len() < self.heap.len() {
            self.tick()?;
            self.marks.push(false);
        }
        let shown = self.show(c);
        if shown.is_err() {
            // A stopped walk leaves its path marked: start afresh next time.
            self.marks.clear();
        }
        shown
    }

    fn show(&mut self, c: Cell) -> Result<String, Stop> {
        let mut out = String::new();
        let mut todo: Vec<Show> = vec![Show::Term(c)];
        while let Some(step) = todo.pop() {
            self.tick()?;
            match step {
                Show::Text(t) => out.push_str(t),
                Show::Unmark(p) => self.marks[p as usize] = false,
                Show::Term(t) => match self.deref(t)? {
                    Cell::Ref(a) => {
                        out.push('_');
                        out.push_str(&a.to_string());
                    }
                    Cell::Int(n) => out.push_str(&n.to_string()),
                    Cell::Atom(id) => out.push_str(self.atom_name(id)),
                    Cell::Lis(p) => {
                        self.mark(p)?;
                        let (h, tl) = (self.at(p)?, self.at(p + 1)?);
                        todo.push(Show::Unmark(p));
                        todo.push(Show::Tail(tl));
                        todo.push(Show::Term(h));
                        todo.push(Show::Text("["));
                    }
                    Cell::Str(p) => {
                        let (f, n) = match self.at(p)? {
                            Cell::Fun(f, n) => (f, n),
                            _ => return Err(Machine::broken("structure without a header")),
                        };
                        let info = match self.functors.get(f as usize) {
                            Some(i) => *i,
                            None => return Err(Machine::broken("unknown functor")),
                        };
                        if info.special {
                            let mut msg = String::from("printing an operator or special term is not in this slice: ");
                            msg.push_str(self.atom_name(info.name));
                            msg.push('/');
                            msg.push_str(&n.to_string());
                            return Err(Stop::Unprintable(msg));
                        }
                        self.mark(p)?;
                        todo.push(Show::Unmark(p));
                        todo.push(Show::Text(")"));
                        let mut i = n as u32;
                        while i >= 1 {
                            todo.push(Show::Term(self.at(p + i)?));
                            if i > 1 {
                                todo.push(Show::Text(","));
                            }
                            i -= 1;
                        }
                        todo.push(Show::Text("("));
                        todo.push(Show::Text(self.atom_name(info.name)));
                    }
                    Cell::Fun(_, _) => return Err(Machine::broken("header as a term")),
                },
                Show::Tail(t) => match self.deref(t)? {
                    Cell::Atom(ATOM_NIL) => out.push(']'),
                    Cell::Lis(q) => {
                        self.mark(q)?;
                        let (h, tl) = (self.at(q)?, self.at(q + 1)?);
                        todo.push(Show::Unmark(q));
                        todo.push(Show::Tail(tl));
                        todo.push(Show::Term(h));
                        todo.push(Show::Text(","));
                    }
                    other => {
                        todo.push(Show::Text("]"));
                        todo.push(Show::Term(other));
                        todo.push(Show::Text("|"));
                    }
                },
            }
        }
        Ok(out)
    }

    fn mark(&mut self, p: u32) -> Result<(), Stop> {
        match self.marks.get_mut(p as usize) {
            Some(seen) => {
                if *seen {
                    return Err(Stop::Unprintable(String::from("cyclic term")));
                }
                *seen = true;
                Ok(())
            }
            None => Err(Machine::broken("heap address out of range")),
        }
    }
}

/// The exit status and message main reports for a stop.
fn stop_report(stop: &Stop) -> (i32, String) {
    match stop {
        Stop::Overflow(m) => (3, m.clone()),
        Stop::Arith(m) => (4, m.clone()),
        Stop::Resource(m) => (5, m.clone()),
        Stop::Unprintable(m) => (6, m.clone()),
        Stop::Machine(m) => (7, m.clone()),
    }
}

/// Parses one driver argument as an i64.
fn parse_i64(text: &str) -> Option<i64> {
    match text.trim().parse::<i64>() {
        Ok(v) => Some(v),
        Err(_) => None,
    }
}

/// Parses a comma-separated list of i64 (the empty string is []).
fn parse_i64_list(text: &str) -> Option<Vec<i64>> {
    let mut items: Vec<i64> = Vec::new();
    if text.is_empty() {
        return Some(items);
    }
    for part in text.split(',') {
        match parse_i64(part) {
            Some(v) => items.push(v),
            None => return None,
        }
    }
    Some(items)
}
// --- end of the fixed runtime ---
