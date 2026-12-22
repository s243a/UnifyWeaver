// SPDX-License-Identifier: MIT OR Apache-2.0
// Enumerate every answer of a compiled Rust WAM predicate.
// Usage: runner <pred/arity> [arg ...]
// Unbound outputs are passed as `_`. Printed answers are the dereferenced
// output variables, because A registers can be overwritten before halt.
// Atom args use Value::Atom((&str).into()) so the interned Sym path compiles.

use std::env;
use uw_parity::state::WamState;
use uw_parity::value::Value;
use uw_parity::{shared_wam_program, setup_foreign_predicates};

fn parse_arg(text: &str) -> Value {
    if text == "_" {
        return Value::Unbound("_".into());
    }
    if let Ok(n) = text.parse::<i64>() {
        return Value::Integer(n);
    }
    if text.starts_with('[') && text.ends_with(']') {
        let inner = &text[1..text.len() - 1];
        if inner.is_empty() {
            return Value::list(vec![]);
        }
        let items: Vec<Value> = inner.split(',').map(|s| parse_arg(s.trim())).collect();
        return Value::list(items);
    }
    Value::Atom(text.into())
}

fn main() {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: runner <pred/arity> [arg ...]");
        std::process::exit(2);
    }
    let key = args.remove(0);
    let arity: usize = key
        .rsplit_once('/')
        .and_then(|(_, a)| a.parse().ok())
        .unwrap_or(args.len());
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels.clone());
    setup_foreign_predicates(&mut vm);
    vm.step_limit = 5_000_000;
    let pc = match labels.get(&key) {
        Some(&pc) => pc,
        None => {
            eprintln!("unsupported_or_unknown {}", key);
            std::process::exit(3);
        }
    };
    let mut outputs: Vec<Value> = Vec::new();
    for i in 0..arity {
        let text = args.get(i).map(|s| s.as_str()).unwrap_or("_");
        let reg = format!("A{}", i + 1);
        if text == "_" {
            let v = Value::Unbound(format!("V{}", i + 1).into());
            vm.put_reg(&reg, v.clone());
            outputs.push(v);
        } else {
            vm.put_reg(&reg, parse_arg(text));
        }
    }
    vm.pc = pc;
    let mut first = true;
    loop {
        let ok = if first {
            first = false;
            vm.run()
        } else {
            vm.backtrack() && vm.run()
        };
        if !ok {
            break;
        }
        let vals: Vec<String> = outputs
            .iter()
            .map(|v| format!("{}", vm.deref_var(v)))
            .collect();
        println!("{}", vals.join(" "));
        if vm.step_limit > 0 && vm.step_count >= vm.step_limit {
            eprintln!("step_limit");
            std::process::exit(4);
        }
    }
}
