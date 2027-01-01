# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pieces that wait on #4474 or #4478, or are deferred. Each raises.

Kept in one place so the list is easy to review. Every entry names the
PR section it waits on.
"""

PENDING = {
    "jax_loop_parity": "#4474 RESIDENT_TRAINING_LOOP_PROPOSAL.md, 'The device step' and "
                       "'Checks' 1-2: the JAX scan loop is not built; runner parity is "
                       "checked against qes.reference (a minimal NumPy reference) instead",
    "jax_threefry_sampler": "#4474 'The device step', step 1: the JAX draw is not specified",
    "swi_replay": "#4478 'What SWI can still check' (replay) and step A lowering "
                  "('Order of work' 1-2): SWI's frozen_vector/2 reader and the lowered "
                  "gather/cosine do not exist; SWI is not on Colab either",
    "slot_layer": "#4478 'Options for the mixing layer': step B / slot layer not chosen "
                  "('None is chosen yet'); proposal phase 3 runs it only if chosen for MiniLM",
    "step_b_node_vec": "#4478 'B. Frozen vectors plus learned per-node vectors' needs "
                       "shape/2, axis/2 and tensor fitted/3 (#4478 'Order of work' 3)",
    "fitted_tensor_facts": "#4478 'Tensor parameters': fitted/3 with tensor(File, [...]) "
                           "is not read by any SWI module yet; the runner writes the "
                           "tensors and the reference terms as JSON only",
    "spec_hash": "#4474/#4478: dm_spec_hash/2 does not cover encoder/2, tune/2, "
                 "quantize/2, optimizer/2 yet; the record hashes the phase config instead",
    "shared_tower": "proposal 'Query side only, and the candidate side': roles other "
                    "than [query] are gated on the query-side results",
    "full_finetune": "proposal phase 6: deferred (needs dot's agreement); not implemented",
}


def pending(name):
    raise NotImplementedError(f"{name}: waits on {PENDING[name]}")


def slot_layer(*_a, **_k):
    pending("slot_layer")


def step_b_node_vec(*_a, **_k):
    pending("step_b_node_vec")


def swi_replay(*_a, **_k):
    pending("swi_replay")


def jax_loop_parity(*_a, **_k):
    pending("jax_loop_parity")
