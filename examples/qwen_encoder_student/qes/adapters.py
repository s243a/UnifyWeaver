# SPDX-License-Identifier: MIT OR Apache-2.0
"""LoRA adapters on the query encoder (proposal, "The four modes").

`tune(qwen, lora([rank(R), alpha(A), dropout(0.0), targets(T), roles([query])]))`
maps onto a PEFT LoraConfig. Target names are the decoder's projection
names; for the BERT baseline only q_proj/v_proj are mapped (to `query`
and `value`), which is the proposal's "same tuning" across
architectures. LoRA's second matrix B starts at zero and A is random,
so step 0 is the frozen configuration.

Only `roles: [query]` is implemented. Any other role is the shared
tower, gated on the query-side results (stubs.PENDING['shared_tower']).
"""

SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BERT_MAP = {"q_proj": "query", "v_proj": "value"}


def lora_spec_from_config(cfg):
    rank = int(cfg.get("rank", 8))
    if "alpha_over_rank" in cfg:          # hold alpha / r fixed across ranks
        if "alpha" in cfg:
            raise ValueError("give alpha or alpha_over_rank, not both")
        alpha = float(cfg["alpha_over_rank"]) * rank
    else:
        alpha = float(cfg.get("alpha", 16))
    spec = {"rank": rank, "alpha": alpha, "alpha_over_rank": alpha / rank,
            "held_fixed": "alpha_over_rank" if "alpha_over_rank" in cfg else "alpha",
            "dropout": float(cfg.get("dropout", 0.0)),
            "targets": list(cfg.get("targets", ["q_proj", "v_proj"])),
            "roles": list(cfg.get("roles", ["query"]))}
    if spec["targets"] == ["all7"]:
        spec["targets"] = list(SEVEN)
    if spec["roles"] != ["query"]:
        from .stubs import pending
        pending("shared_tower")
    if spec["dropout"] != 0.0:
        raise ValueError("dropout must be 0.0 so #4474's CPU baseline applies (#4478 step D)")
    bad = [t for t in spec["targets"] if t not in SEVEN]
    if bad:
        raise ValueError(f"unknown LoRA targets {bad}")
    return spec


def target_modules(model, targets):
    family = getattr(model.config, "model_type", "")
    if family == "bert":
        missing = [t for t in targets if t not in BERT_MAP]
        if missing:
            raise ValueError(f"BERT baseline maps only q_proj/v_proj, not {missing}")
        return [BERT_MAP[t] for t in targets]
    return list(targets)


def attach_lora(model, spec, gradient_checkpointing=False, input_requires_grad=True,
                use_reentrant=True, layer_k=None):
    """Wrap a frozen base with LoRA. Returns the PEFT model.

    gradient_checkpointing: per-block checkpointing. With a frozen base,
    a (reentrant) checkpointed segment produces no gradients unless one
    of its inputs requires a gradient; `input_requires_grad` installs
    PEFT/transformers' input-gradient hook. The adapter-gradient check
    (lora_checks.py) fails if it is missing.
    """
    # No prepare_model_for_kbit_training: the base is already frozen by
    # load_model, and that helper upcasts the non-quantized parameters
    # (norms, embedding) to fp32 AFTER the NF4 tables were built, which
    # breaks "step 0 equals frozen NF4" and adds a second change (an fp32
    # residual path) to the LoRA-vs-QLoRA comparison.
    from peft import LoraConfig, get_peft_model
    from .contract import blocks_of
    n_blocks = len(blocks_of(model))
    kw = {}
    if layer_k is not None and layer_k < n_blocks:
        # Blocks above the pooled layer get no gradient: adapt only 1..k.
        kw["layers_to_transform"] = list(range(layer_k))
        kw["layers_pattern"] = "layer" if getattr(model.config, "model_type", "") == "bert" else "layers"
    cfg = LoraConfig(r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=spec["dropout"],
                     target_modules=target_modules(model, spec["targets"]), bias="none",
                     init_lora_weights=True, **kw)
    peft_model = get_peft_model(model, cfg)
    if gradient_checkpointing:
        base = peft_model.base_model.model
        kwargs = {"use_reentrant": use_reentrant}
        if hasattr(base, "activation_checkpointing_enable"):
            base.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
        else:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        # Recent transformers install the input-gradient hook themselves when
        # checkpointing is enabled. Make the declared choice explicit either way,
        # so the negative control (hook removed) really runs without it.
        if input_requires_grad:
            base.enable_input_require_grads()
        else:
            base.disable_input_require_grads()
    return peft_model


def lora_params(peft_model):
    """{'A': {name: param}, 'B': {name: param}} for every adapter matrix."""
    out = {"A": {}, "B": {}}
    for name, p in peft_model.named_parameters():
        if ".lora_A." in name:
            out["A"][name] = p
        elif ".lora_B." in name:
            out["B"][name] = p
    if not out["A"] or len(out["A"]) != len(out["B"]):
        raise RuntimeError("expected paired LoRA A and B matrices")
    return out


def trainable_count(peft_model):
    return sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
