# A trained student, for the checks that need one

`h64_k12_m10kl_sel10_lam1.0_s1.npz` is one student from the sweeps: 64
heads, k = 12, margin + KL loss, key penalty 1.0, seed 1, trained on the
fresh split of the public WordNet fixture. 199 KB.

The fixture itself (43 MB) is not in the repository. Rebuild it with
`build_data.py` (see Reproduce in the prototype README).
`fixture_fingerprint.json` holds its text hash, sizes, and 32 sampled
vector values, so a rebuilt fixture can be compared with the one the
student was trained on: `prolog/run_gpu_fp16.sh` does that first.
