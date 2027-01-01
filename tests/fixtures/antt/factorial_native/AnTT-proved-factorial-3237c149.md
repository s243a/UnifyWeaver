# Native proved-kernel replay of unary factorial

Passed. Fresh strict source check accepted Model 3/3, Consumer 2/2 and Lib 0/0 with seven dependencies elaborated. The separate proved kernel checked 1,172 items across 10 modules. Five fully qualified names matched the explicit expected types. The three Model names are public. The two Consumer checks are local definitions visible to the core checker. Both consumer statements match their exported lemmas, including the order of multiplication. The function is unary natural factorial, not the signed Rattle implementation. Source fixtures come from UnifyWeaver 84a61d23917affd0afb9849ec99524a82b0a030d and the hash-pinned opacity variant.

All three original source negatives were rejected as expected. The false base theorem expected 1 = 0. The changed initializer expected 2 = 1. In both cases base_again was then skipped. The opacity control failed on direct reflexivity across modules, leaving a true statement without the required proof. A missing or partial cache carries no verdict.

Separate core controls start with unmodified antt print --no-cache output for the Model and Consumer. Both printed modules passed with exact dependencies. Distinct copies change the base claim to zero, the factorial zero branch to two, or the consumer body to direct reflexivity. The proved kernel returned TypeMismatch at factorial_base.@unfolding twice and base_again.@unfolding once. The core refusal checks these specific proof terms, not a general privacy guarantee.

Prior private input ZIP SHA-256 9f78d35ad59b6326107e875844aa10c6013c3f54bb785a58f295b5987a6fcdde.

## Exact statements and assumptions

~~~text
"uwfactorial.Model.factorial" : "std.Nat.ℕ" → "std.Nat.ℕ"
-- it rests on 6 other items; items that took an answer from native code: 0; axioms: none
"uwfactorial.Model.factorial_base" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("uwfactorial.Model.factorial" "std.Nat.zero") ("std.Nat.suc" "std.Nat.zero")
-- it rests on 11 other items; items that took an answer from native code: 0; axioms: none
"uwfactorial.Model.factorial_suc" : (n : "std.Nat.ℕ") → "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("uwfactorial.Model.factorial" ("std.Nat.suc" n)) ("std.Nat.◌*◌" ("std.Nat.suc" n) ("uwfactorial.Model.factorial" n))
-- it rests on 11 other items; items that took an answer from native code: 0; axioms: none
"uwfactorial.Consumer.base_again" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("uwfactorial.Model.factorial" "std.Nat.zero") ("std.Nat.suc" "std.Nat.zero")
-- it rests on 14 other items; items that took an answer from native code: 0; axioms: none
"uwfactorial.Consumer.suc_again" : (n : "std.Nat.ℕ") → "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("uwfactorial.Model.factorial" ("std.Nat.suc" n)) ("std.Nat.◌*◌" ("std.Nat.suc" n) ("uwfactorial.Model.factorial" n))
-- it rests on 14 other items; items that took an answer from native code: 0; axioms: none
~~~

| Invocation | Exit | Wall seconds | Peak sampled RSS bytes |
|---|---:|---:|---:|
| factorial | 0 | 1.374 | 75538432 |
| factorial_proved | 0 | 0.282 | 13864960 |
| false_theorem | 1 | 2.052 | 75677696 |
| wrong_base | 1 | 0.988 | 73183232 |
| opaque | 1 | 1.822 | 72544256 |
| model_exact | 0 | 0.251 | 14204928 |
| consumer_exact | 0 | 0.127 | 7249920 |
| model_false | 1 | 0.251 | 15548416 |
| model_wrong | 1 | 0.383 | 17690624 |
| consumer_opaque | 1 | 0.245 | 17186816 |

## Build and scope

Official anthropics/rattle 3237c1496bb7566637d2bacf51c67d8c984d4e56, AnTT tree 622e065c08bc3f4300aabff45c91902fb0d28b38. Verified all 24,030 source blobs including symlink contents. Standard library tree 82058a7546e6ff7d96b794b39bd4cdc6d8d00dff. Each inputs manifest pins 86 dereferenced std files plus the exact package. The prior source checker SHA-256 stayed 43574067398d49679caac2ad64629b1a34314703875b0dcf2f8b8b1b966accf0.

Official 2026-08-15 Rust nightly x86_64-unknown-linux-gnu. Verified 148 compiler payloads and 21 locked vendored crate archives. Unchanged lock SHA-256 c8c347f6a3fadb2ff47ae90d5407c86db8d345a13157a2f02df9d7765ea49447. Warm Cargo target in private cloud scratch. One job, upstream dev optimization level 1, debug assertions on, debug info stripped, no explicit LTO. No Rattle or Bazel bootstrap.

    CARGO_PROFILE_DEV_OVERFLOW_CHECKS=true CARGO_NET_OFFLINE=true cargo build --locked --offline --jobs 1 -p antt-core -vv

The build reused 18 packages and compiled five. Exit 0 in 62.147 s, sampled aggregate RSS peak 329,363,456 bytes, whole cgroup high sample 3,894,906,880 bytes. Binary SHA-256 4679bb51b4cc2634af585425f5f1025cded5b42e233c57dd6390f48515ff19ea. ELF build ID 413a94114a863a0f60f90fb90157afcd7db10c9c. Exact flags, command arrays, environment, times, RSS, cgroup usage, disk and combined raw stdout/stderr are in records/.

Dedicated session watchdog sampled about every 120 ms. Aggregate RSS cap 7.5 GiB, host and cgroup reserves 3 GiB each, disk reserve 4 GiB, build deadline 3600 s, per-check deadline 120 s. No guard stop, OOM event, swap or limit change. Sampling can miss brief peaks, double-count shared pages or miss detached sessions. This was not a dedicated hard quota.

The fast source checker elaborated from fresh bytes with no pre-existing cache. The Linux proved kernel then read complete .oantt files, skipping the source checker's record packs by design. It checked the submitted core items and reported their types and assumptions. It does not establish fidelity to the source or enforcement of module privacy. The two kernels share provenance, the toolchain and parts of the input, term and printing infrastructure. The upstream account of its Lean proof concerns a translated kernel and says the proof is unpublished. No independent proof, production trust admission, executable behavior, machine arithmetic or resource guarantee follows. No holes, axiom allowances, native extensions or interfaces were enabled. See antt/docs/core-checker.md and antt/docs/kernel/proved.md at the pinned revision.

## Replay

The package includes the whole positive .oantt modules consumed, the specific core texts and complete dependency modules for controls, package sources, std digest lists and raw receipts. It omits the toolchain, binaries, std sources, caches of rejected source runs and per-declaration record packs. The saved logs retain the original private scratch paths. The original scripts under scripts/ use that layout. To check the archive offline run sha256sum -c SHA256SUMS and python3 verify.py at its root. The latter verifies recorded outcomes and exact statements without running a kernel.

To reproduce from source place a fresh copy of the pinned antt/lib/antt-project.json and dereferenced antt/lib/src next to each package under its sibling std/ directory. From each package, set ANTT_CACHE_DIR to its own empty absolute directory and run the following command.

    antt check -j 1 --arena-nodes 500000 --process-memory 1536MiB src

Supply the newly populated positive cache to antt-core in place of the archive's cache directory below. To replay the archived files directly run these commands from the extracted archive root with the pinned binary on PATH. The last controls intentionally exit 1.

~~~sh
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Model.factorial --show uwfactorial.Model.factorial_base --show uwfactorial.Model.factorial_suc --show uwfactorial.Consumer.base_again --show uwfactorial.Consumer.suc_again cache/factorial
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Model.factorial_base controls/std controls/model_exact.core.antt
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Consumer.base_again controls/std_model controls/consumer_exact.core.antt
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Model.factorial_base controls/std controls/model_false.core.antt
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Model.factorial_base controls/std controls/model_wrong.core.antt
antt-core --kernel proved -j 1 --process-memory 6GiB --show uwfactorial.Consumer.base_again controls/std_model controls/consumer_opaque.core.antt
~~~

Archive AnTT-proved-factorial-3237c149.zip contains 109 hashed payloads. ZIP SHA-256 9bd7e0dcb4565a743237e78d48a110fb35ffab5b3ac963df8e4a353791b02473.
