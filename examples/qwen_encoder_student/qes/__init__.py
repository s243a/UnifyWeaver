# SPDX-License-Identifier: MIT OR Apache-2.0
"""Harness for the step D encoder student (QWEN_CODER_ENCODER_STUDENT_PROPOSAL.md).

Modules:
  common      hashing, sticky error flag, device selection, config loading
  data        fixtures (synthetic or public JSON), tree distances, teacher
  privacy     refuses private data on Colab
  contract    the encoder contract: tokenize, hook layers, pool, centre, L2
  models      model sources: checkpoint path or a tiny random model (tests)
  quantize    fp16 / NF4 (bitsandbytes) / stand-in NF4 fake quantization
  health      fp16 health check (overflow, cosine, non-finite)
  tables      frozen-vector tables and their manifests
  student     the step A student above the encoder, KL, metrics
  stats       paired bootstrap, non-inferiority and win rules
  sampler     the sampler-only export ([steps, B] int32, hashed)
  reference   a MINIMAL NumPy reference of #4474's SGD step (parity only)
  runner      the PyTorch runner (frozen, LoRA, QLoRA; query side only)
  lora_checks adapter-gradient order and checkpointing checks
  record      the run record
  stubs       pieces that wait on #4474 / #4478 (raise NotImplementedError)
"""
