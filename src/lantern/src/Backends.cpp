#include <iostream>

#define LANTERN_BUILD

#include <torch/torch.h>
#include <torch/xpu.h>
#include <ATen/detail/XPUHooksInterface.h>

#ifdef TORCH_XPU_BUILD
namespace c10::xpu::XPUCachingAllocator {
void emptyCache();
}
#endif

#include "lantern/lantern.h"
#include "utils.hpp"

bool _lantern_backend_has_mkl() { return at::hasMKL(); }

bool _lantern_backend_has_mkldnn() { return at::hasMKLDNN(); }

bool _lantern_backend_has_openmp() { return at::hasOpenMP(); }

bool _lantern_backend_has_lapack() { return at::hasLAPACK(); }

bool _lantern_backend_has_mps() { return at::hasMPS(); }

void _lantern_mps_synchronize() {
  LANTERN_FUNCTION_START
  at::detail::getMPSHooks().deviceSynchronize();
  LANTERN_FUNCTION_END_VOID
}

bool _lantern_backend_has_xpu() {
  return at::detail::getXPUHooks().hasXPU();
}

bool _lantern_xpu_is_available() {
  LANTERN_FUNCTION_START
  return torch::xpu::is_available();
  LANTERN_FUNCTION_END_RET(false)
}

int64_t _lantern_xpu_device_count() {
  LANTERN_FUNCTION_START
  return static_cast<int64_t>(torch::xpu::device_count());
  LANTERN_FUNCTION_END_RET(0)
}

int64_t _lantern_xpu_current_device() {
  LANTERN_FUNCTION_START
  return static_cast<int64_t>(at::detail::getXPUHooks().current_device());
  LANTERN_FUNCTION_END_RET(0)
}

void _lantern_xpu_synchronize(int64_t device_index) {
  LANTERN_FUNCTION_START
  torch::xpu::synchronize(device_index);
  LANTERN_FUNCTION_END_VOID
}

const char* _lantern_xpu_get_device_name(int64_t device_index) {
  LANTERN_FUNCTION_START
  (void)device_index;
  std::string name = at::detail::getXPUHooks().hasXPU()
      ? at::detail::getXPUHooks().showConfig()
      : std::string("xpu");
  char* cstr = new char[name.length() + 1];
  strcpy(cstr, name.c_str());
  return cstr;
  LANTERN_FUNCTION_END_RET(nullptr)
}

void _lantern_xpu_empty_cache() {
  LANTERN_FUNCTION_START
#ifdef TORCH_XPU_BUILD
  c10::xpu::XPUCachingAllocator::emptyCache();
#endif
  LANTERN_FUNCTION_END_VOID
}