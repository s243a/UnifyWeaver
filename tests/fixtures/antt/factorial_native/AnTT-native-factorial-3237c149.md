# Standalone native AnTT factorial receipt

The official upstream dev build succeeded. The strict, cache-free native checker accepted all five declarations of the positive fixture and rejected the three controls at their intended obligations. Each case elaborated all seven dependency modules afresh. No holes, axioms, extensions, interface imports or trust-setting changes were used. This checks unary natural factorial with its exported base and successor lemmas and a separate consumer. It does not verify executable Rattle, ABI, WAM, machine arithmetic, code generation, or a resource guarantee. This is fast-kernel evidence only. No antt-core replay, independent compiler reproduction or detached signature audit is claimed.

## Exact inputs

- Official anthropics/rattle commit 3237c1496bb7566637d2bacf51c67d8c984d4e56, antt tree 622e065c08bc3f4300aabff45c91902fb0d28b38. Git archive in scratch, all 24,030 blob/symlink contents compared before and after build. The lib subtree is 82058a7546e6ff7d96b794b39bd4cdc6d8d00dff. All 71 library symlinks resolve inside the pinned AnTT tree. The 86 dereferenced std payloads for each isolated mount are indexed in stdlib.json, SHA-256 85532c5f2683cc382ffaf94a1c88899b36836bd8f7bf5ea9d93b3b7646e6a2ec.
- UnifyWeaver 84a61d23917affd0afb9849ec99524a82b0a030d, tests/antt_sidecar/golden and controls. Browser reference 9a0d2c510503117e3e9dce2bcc8d9d0a99c1594b. The earlier ZIP was inaccessible. I recovered the opacity variant from the browser receipt's two edits to Consumer.antt (opaque.diff). All 16 files match the independently supplied handoff pins. See members.json SHA-256 f3990b7ea34a0afab93fdf4cb861b9a072958db7893a340cae9d5f60f94bf395. Prior handoff and previous failure receipt are historical inputs only.
- Exact 2026-08-15 x86_64-unknown-linux-gnu Rust nightly. Official manifest SHA-256 0eee8c54cacbb2a6d8867a9dc9e9cafe936dd45bb6e2f36c8aa3e25b4ddafc38. Extracted rustc, cargo and rust-std directly into a private scratch prefix and compared all 148 payloads with the verified archives. rustc d453bdd8f092d099bc336f0bda4163f809ad18e0, LLVM 23.1.0, Cargo eb98b54bc9f3c74519f43d066cb3fd02ebc88df0. All 21 Cargo.lock crates vendored by checksum, 15 active. Cargo.lock SHA-256 c8c347f6a3fadb2ff47ae90d5407c86db8d345a13157a2f02df9d7765ea49447.
- No system install, warm Rattle cache use, Bazel bootstrap or public changes. Only the private build used network-staged inputs. Cargo was offline.

## Build

    CARGO_PROFILE_DEV_OVERFLOW_CHECKS=true CARGO_NET_OFFLINE=true cargo build --locked --offline --jobs 1 -p antt -vv

Upstream dev opt-level 1, debug information disabled, default incremental setting, no explicit LTO. Debug assertions came from the dev default and the actual AnTT rustc invocations show -C debug-assertions=on. No ambient Rust flags. See build.json for the complete isolated environment, build.log for the raw combined output including dependency warnings and flags.json for 40 audited invocations. The separate u64 overflow canary using the observed optimization and debug assertion settings panicked as expected (exit 101). It probes compiler flags, not all binary behavior.

- Executable SHA-256 43574067398d49679caac2ad64629b1a34314703875b0dcf2f8b8b1b966accf0, 94,764,888 bytes. ELF build ID 5d872f816cf9f3b35f7936c3714250b0b13289f1. AnTT source stamp 6ebff031bde53fc2903366608d7341d9f7c33fcd4d99503b5c03abdcf0232631. The executable remains in cloud scratch.
- Build exit 0 in 2140.648 s. Peak aggregate RSS 5,098,655,744 bytes. Whole cgroup high sample 8,871,006,208 of 17,179,869,184 bytes. Minimum host available 13,104,087,040 bytes. Minimum disk free 12,301,119,488 bytes. No swap, OOM events or guard stops. The high-memory phase was antt-elab after antt-judge had produced its library.
- Guard sampled a dedicated process session about every 120 ms, with 7.5 GiB summed RSS, 3 GiB minimum host and cgroup headroom, 4 GiB free disk floor and 3600 s build deadline. Source tests had 120 s each. JSON extrema include all samples while the CSV is approximately 1 Hz. RSS may double-count shared pages, miss brief peaks or miss a detached session. A read-only cgroup mount prevented a nested hard quota. No guard was widened.

## Source checks

    antt check --no-cache -j 1 --arena-nodes 500000 --process-memory 1536MiB src

Each invocation used a separate empty cache that stayed empty, read-only source files and its own standard library copy. The time includes the outer watcher. The .log and .json files retain complete diagnostics, commands, hashes, elapsed times and limits.

| Case | Exit | Seconds | Sampled RSS bytes | Finding |
|---|---:|---:|---:|---|
| positive | 0 | 1.121 | 69996544 | Model 3/3, Consumer 2/2, Lib 0/0 |
| false_theorem | 1 | 0.983 | 69963776 | factorial_base expected Path ℕ 1 0, found Path ℕ 1 1 |
| wrong_base | 1 | 1.026 | 69591040 | factorial_base expected Path ℕ 2 1, found Path ℕ 2 2 |
| opaque | 1 | 0.984 | 69070848 | Model 3/3, Consumer 1/2. base_again cannot unfold factorial across modules. Unused lemma import warning expected. |

For both false statements the checker skipped the dependent base_again. That is not a second independent theorem rejection. In the opacity case the statement remains true and direct refl fails. The positive consumer uses the exported lemma successfully.

## Reproduction

Check the unpacked receipt from its root via sha256sum -c SHA256SUMS and python3 evidence/validate.py. The raw scripts record the cloud layout. For a fresh rerun supply the two Git checkouts at the paths in verify.py and fixtures.py. Stage the official antt subtree via git archive of the commit above into src/, with upstream root two levels above the scratch directory at ../../upstream. Create fresh downloads, rust, vendor, ch, home and tmp directories. See stage.py for checksum-verified vendoring, guard.py for the build, and check.sh for the strict commands. Use a separate empty evidence output directory populated with the scripts, handoff.md, opaque-input.antt and matching binary.txt, regenerating binary.txt for a new binary. Recheck the build identity and adapt absolute paths to the new scratch only. The archive carries the fixtures, fingerprints and logs, not the full compiler, toolchain, build cache or standard library.

Archive SHA-256 9f78d35ad59b6326107e875844aa10c6013c3f54bb785a58f295b5987a6fcdde covering 71 payloads.
