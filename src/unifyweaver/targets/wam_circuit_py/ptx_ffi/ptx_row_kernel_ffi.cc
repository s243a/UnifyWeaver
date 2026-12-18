// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// XLA FFI custom call that launches a UnifyWeaver PTX row kernel on the
// stream XLA gives the call, so the kernel runs inside a jitted JAX program
// with no host round trip.
//
// The PTX text is registered once from Python (ptx_ffi_register, through
// ctypes) and the custom call names it by handle, so the HLO stays small.
// The module is loaded lazily, per CUDA context, on the first launch in
// that context. The kernel signature is the one emit_row_ptx writes:
//   (u64 in, u64 out, u64 status, u64 viol, u64 bad, u64 tables, u32 batch)
// one thread per row.

#include <cuda.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct Source {
  std::string ptx;
  std::string kernel;
};

std::mutex g_mu;
std::vector<Source> g_sources;                                // handle -> source
std::map<std::pair<int64_t, CUcontext>, CUfunction> g_loaded;  // (handle, ctx) -> fn

ffi::Error CuError(CUresult r, const char* what) {
  const char* name = nullptr;
  const char* text = nullptr;
  cuGetErrorName(r, &name);
  cuGetErrorString(r, &text);
  return ffi::Error(ffi::ErrorCode::kInternal,
                    std::string("ptx_row_kernel: ") + what + " failed: " +
                        (name ? name : "?") + " (" + (text ? text : "?") + ")");
}

// The function for `handle` in the stream's context, loading it if needed.
ffi::Error Function(int64_t handle, CUstream stream, CUfunction* fn) {
  CUcontext ctx = nullptr;
  CUresult r = cuStreamGetCtx(stream, &ctx);
  if (r != CUDA_SUCCESS) return CuError(r, "cuStreamGetCtx");
  std::lock_guard<std::mutex> lock(g_mu);
  if (handle < 0 || handle >= static_cast<int64_t>(g_sources.size())) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                      "ptx_row_kernel: unknown kernel handle " + std::to_string(handle));
  }
  auto key = std::make_pair(handle, ctx);
  auto it = g_loaded.find(key);
  if (it != g_loaded.end()) {
    *fn = it->second;
    return ffi::Error::Success();
  }
  r = cuCtxPushCurrent(ctx);
  if (r != CUDA_SUCCESS) return CuError(r, "cuCtxPushCurrent");
  CUmodule module = nullptr;
  const Source& src = g_sources[handle];
  r = cuModuleLoadData(&module, src.ptx.c_str());
  CUfunction f = nullptr;
  if (r == CUDA_SUCCESS) r = cuModuleGetFunction(&f, module, src.kernel.c_str());
  CUcontext popped = nullptr;
  cuCtxPopCurrent(&popped);
  if (r != CUDA_SUCCESS) return CuError(r, "loading the PTX module");
  g_loaded.emplace(key, f);
  *fn = f;
  return ffi::Error::Success();
}

ffi::Error RowKernel(CUstream stream, ffi::Buffer<ffi::F32> in, ffi::Buffer<ffi::F32> tables,
                     ffi::ResultBuffer<ffi::F32> out, ffi::ResultBuffer<ffi::S32> status,
                     ffi::ResultBuffer<ffi::S32> viol, ffi::ResultBuffer<ffi::S32> bad,
                     int64_t handle, int64_t block) {
  auto dims = in.dimensions();
  if (dims.size() != 2 || dims[1] != 2) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                      "ptx_row_kernel: input must be [batch, 2] float32");
  }
  const int64_t batch = dims[0];
  if (batch == 0) return ffi::Error::Success();
  if (batch > static_cast<int64_t>(UINT32_MAX)) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "ptx_row_kernel: batch too large");
  }
  if (block <= 0 || block > 1024) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "ptx_row_kernel: bad block size");
  }
  CUfunction fn = nullptr;
  ffi::Error e = Function(handle, stream, &fn);
  if (e.failure()) return e;

  // `bad` is the kernel's per-row float64; it is carried as two int32 per
  // row so the call does not depend on jax_enable_x64.
  CUdeviceptr p_in = reinterpret_cast<CUdeviceptr>(in.typed_data());
  CUdeviceptr p_out = reinterpret_cast<CUdeviceptr>(out->typed_data());
  CUdeviceptr p_status = reinterpret_cast<CUdeviceptr>(status->typed_data());
  CUdeviceptr p_viol = reinterpret_cast<CUdeviceptr>(viol->typed_data());
  CUdeviceptr p_bad = reinterpret_cast<CUdeviceptr>(bad->typed_data());
  CUdeviceptr p_tables = reinterpret_cast<CUdeviceptr>(tables.typed_data());
  uint32_t n = static_cast<uint32_t>(batch);
  void* args[] = {&p_in, &p_out, &p_status, &p_viol, &p_bad, &p_tables, &n};
  const unsigned threads = static_cast<unsigned>(block);
  const unsigned grid = static_cast<unsigned>((batch + block - 1) / block);
  CUresult r = cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, 0, stream, args, nullptr);
  if (r != CUDA_SUCCESS) return CuError(r, "cuLaunchKernel");
  return ffi::Error::Success();
}

}  // namespace

extern "C" {

// Register PTX text and its kernel name; returns the handle the custom call
// passes as its `handle` attribute. No CUDA call is made here.
int64_t ptx_ffi_register(const char* ptx, const char* kernel) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_sources.push_back(Source{ptx, kernel});
  return static_cast<int64_t>(g_sources.size()) - 1;
}

}  // extern "C"

XLA_FFI_DEFINE_HANDLER_SYMBOL(PtxRowKernel, RowKernel,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<ffi::Buffer<ffi::F32>>()   // in [batch, 2]
                                  .Arg<ffi::Buffer<ffi::F32>>()   // tables [T]
                                  .Ret<ffi::Buffer<ffi::F32>>()   // out [batch, 2]
                                  .Ret<ffi::Buffer<ffi::S32>>()   // status [batch]
                                  .Ret<ffi::Buffer<ffi::S32>>()   // viol [batch]
                                  .Ret<ffi::Buffer<ffi::S32>>()   // bad [batch, 2] (f64 bits)
                                  .Attr<int64_t>("handle")
                                  .Attr<int64_t>("block"));
