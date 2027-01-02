// SPDX-License-Identifier: MIT OR Apache-2.0
// Opt-in RESEARCH receipt only: locally replay fixed AnTT factorial fixtures
// using the unofficial rattle-tab browser-port WASM and its in-memory WASI host.
// No download, native checker, proof admission, compiler or machine claim.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
import { spawnSync } from 'node:child_process';

const here = path.dirname(fileURLToPath(import.meta.url));
const cases = ['positive', 'false_theorem', 'wrong_base', 'opaque_consumer'];
const flags = [
  '--max-old-space-size=256',
  '--wasm-max-mem-pages=12288', // 768 MiB linear memory (not process RSS)
  '--wasm-max-code-space-size-mb=256',
  '--wasm-num-compilation-tasks=1',
];
const digests = {
  'antt.wasm.gz': '8bd3cb8e4133746feab5ceb6a7e0ee82a448dbc28088c30ffe48f3071b779f88',
  'antt.wasm': 'c5625f0f9fa450c1910dc11796171b05f846fbec2e23ddf738ab0dbcf53d3f12',
  'files.json': '24efee2b8f2c1b9a1b4978da27bce0911b4ebfe5345296a69862785670932fdf',
  'wasi.js': 'e14bc4e9ecb8442e8afd44628778628ba61ae6cf1f5a9020668bd3e2a4d9b578',
};
const sha = data => createHash('sha256').update(data).digest('hex');
function insist(condition, reason) {
  if (!condition) throw new Error(reason);
}
function pinned(assets, name, maxBytes) {
  const file = path.join(assets, name);
  insist(fs.statSync(file).isFile() && fs.statSync(file).size <= maxBytes, 'asset size/type: ' + name);
  const bytes = fs.readFileSync(file);
  insist(bytes.length <= maxBytes && sha(bytes) === digests[name], 'asset digest: ' + name);
  return bytes;
}
function replaceOnce(text, before, after) {
  const i = text.indexOf(before);
  insist(i >= 0 && text.indexOf(before, i + before.length) < 0, 'expected one mutation point');
  return text.slice(0, i) + after + text.slice(i + before.length);
}

async function one(assets, variant) {
  insist(JSON.stringify(process.execArgv) === JSON.stringify(flags),
    'worker resource flags do not match; use the bounded driver');
  insist(cases.includes(variant), 'unknown fixture');
  // Verify all bytes before executing the JS host or instantiating WASM.
  const gz = pinned(assets, 'antt.wasm.gz', 18 * 1024 * 1024);
  const wasm = gunzipSync(gz, {maxOutputLength: 64 * 1024 * 1024});
  insist(sha(wasm) === digests['antt.wasm'], 'uncompressed wasm digest');
  const packed = JSON.parse(pinned(assets, 'files.json', 3 * 1024 * 1024).toString('utf8'));
  const host = pinned(assets, 'wasi.js', 20 * 1024);
  const {Files, run} = await import('data:text/javascript;base64,' + host.toString('base64'));
  const files = {};
  // Browser port resolves symlinks in its published virtual filesystem.
  // Preserve those exact bytes; rename only the library root to the sibling
  // directory expected by the generated package manifest.
  for (const [name, contents] of Object.entries(packed)) {
    if (name.startsWith('lib/')) files['std/' + name.slice(4)] = contents;
  }
  const members = ['antt-project.json', 'src/Lib.antt', 'src/Model.antt', 'src/Consumer.antt'];
  for (const rel of members) files['package/' + rel] = fs.readFileSync(path.join(here, 'golden', rel), 'utf8');
  const model = files['package/src/Model.antt'];
  if (variant === 'false_theorem' || variant === 'wrong_base') {
    files['package/src/Model.antt'] =
      fs.readFileSync(path.join(here, 'controls', variant + '.antt'), 'utf8');
    const expected = variant === 'false_theorem' ?
      replaceOnce(model, 'pub factorial_base : factorial zero ≡ suc zero', 'pub factorial_base : factorial zero ≡ zero') :
      replaceOnce(model, 'factorial zero = suc zero\n', 'factorial zero = suc (suc zero)\n');
    insist(files['package/src/Model.antt'] === expected, 'control is not the exact mutation');
  } else if (variant === 'opaque_consumer') {
    // Model unchanged. Try to reprove its exported base equation by refl
    // without opening the definition; comparing the positive consumer
    // demonstrates the effect of using the public lemma instead.
    let consumer = replaceOnce(files['package/src/Consumer.antt'],
      'from std.Path use ◌≡◌', 'from std.Path use refl, ◌≡◌');
    consumer = replaceOnce(consumer, 'base_again = factorial_base', 'base_again = refl');
    files['package/src/Consumer.antt'] = consumer;
  }
  const args = ['antt', 'check', '--no-cache', '-j', '1', '--arena-nodes', '500000', 'package/src'];
  const start = performance.now();
  const module = await WebAssembly.compile(wasm);
  const receipt = run(module, {args, env:{TERM:'dumb'}, files:new Files(files)});
  const memberSha256 = Object.fromEntries(members.map(rel => [rel, sha(files['package/'+rel])]));
  console.log(JSON.stringify({
    variant, node: process.version, assetSha256: digests, memberSha256,
    args, elapsedMs: Math.round(performance.now() - start), ...receipt,
  }));
}

function main(assets) {
  for (const variant of cases) {
    // Fresh V8 process, virtual file system and checker for each case.
    // Bound the run's wall clock; an engine trap, timeout or missing resource
    // is inconclusive, not a theorem rejection.
    const child = spawnSync(process.execPath, [...flags, fileURLToPath(import.meta.url), '--case', assets, variant], {
      encoding: 'utf8', timeout: 45_000, killSignal: 'SIGKILL', maxBuffer: 2 * 1024 * 1024,
      env: {PATH:process.env.PATH || '', LANG:'C.UTF-8'},
    });
    insist(!child.error && child.status === 0, 'worker failure for ' + variant + ': ' + (child.error || child.stderr || child.signal));
    const receipt = JSON.parse(child.stdout);
    console.log(JSON.stringify(receipt));
    insist(receipt.variant === variant, 'receipt variant');
    insist(receipt.memoryBytes <= 768 * 1024 * 1024, 'linear memory cap');
    // Assertions below are intentionally tailored to these exact controls.
    const out = receipt.output;
    if (variant === 'positive') {
      insist(receipt.code === 0 &&
        out.includes('package/src/Model.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes') &&
        out.includes('package/src/Consumer.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes') &&
        out.includes('package/src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes') &&
        out.includes('3 module(s), 5 declaration(s) admitted, 0 not'), 'positive package did not check completely');
    } else {
      // An exit code alone, or a failure to load/check imports, is not a
      // theorem verdict. Match the actual path mismatch on the mutated term.
      insist(receipt.code === 1 &&
        out.includes('package/src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes') &&
        out.includes('package/src/Consumer.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes'),
        'negative case lacks complete unaffected declarations: ' + variant);
      if (variant === 'opaque_consumer') {
        insist(out.includes('package/src/Model.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes') &&
          /package\/src\/Consumer\.antt:\d+:\d+: TypeMismatch: in `base_again`/.test(out) &&
          out.includes('`factorial` (of `uwfactorial.Model`) does not unfold here') &&
          out.includes('4 declaration(s) admitted, 1 not'),
          'consumer did not specifically fail to unfold factorial');
      } else {
        insist(out.includes('package/src/Model.antt: 2 declaration(s) admitted, 1 rejected, 0 with holes') &&
          /package\/src\/Model\.antt:\d+:\d+: TypeMismatch: in `factorial_base`/.test(out) &&
          out.includes('DependsOnUnadmitted: 1 declaration that depends on `factorial_base`') &&
          out.includes(variant === 'false_theorem' ? 'Path ℕ 1 0' : 'Path ℕ 2 1') &&
          out.includes('3 declaration(s) admitted, 2 not'),
          'model did not specifically reject false factorial_base: ' + variant);
      }
    }
  }
  console.log('Unofficial WASM replay complete; no native or trust-admission claim.');
}

try {
  const args = process.argv.slice(2);
  if (args.length === 1) main(path.resolve(args[0]));
  else if (args.length === 3 && args[0] === '--case') await one(path.resolve(args[1]), args[2]);
  else throw new Error('usage: node tests/antt_sidecar/browser_wasm_check.mjs <local-assets-dir>');
} catch (error) {
  console.error(String(error));
  process.exitCode = 1;
}
