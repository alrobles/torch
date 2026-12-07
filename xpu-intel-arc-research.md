# Intel Arc XPU (`device = "xpu"`) Native Backend in `alrobles/torch`

> Verified on `Intel Core Ultra 9 288V` + `Intel Arc Graphics 140V` (`Xe2` Battlemage, `28.15 GB` unified GPU memory, `/dev/dri/renderD128`) with C++ `LibTorch 2.8.0+xpu` and zero Python at runtime (`2026-12-06`).

---

## 1. Root Cause in Upstream `mlverse/torch` (`0.17.0`)

1. **`src/lantern/src/Device.cpp`:** Upstream mapped `"cuda"`, `"mps"`, `"meta"`, `"hip"`, `"opencl"`, etc., **but omitted `"xpu"` (`torch::DeviceType::XPU`)**, causing `torch_device("xpu")` to silently construct a `CPU` device (`torch::DeviceType::CPU`) and `_lantern_Device_type()` to return `"unknown"`.
2. **`dlopen` `RTLD_DEEPBIND` vs. SYCL Unified Runtime (`src/lantern/include/lantern/lantern.h`):** Upstream loads `liblantern.so` on Linux with `RTLD_NOW | RTLD_DEEPBIND`. On Intel XPU builds, SYCL's Unified Runtime (`libur_loader.so.0` -> `libur_adapter_level_zero.so.0` -> `/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1`) dynamically opens Level Zero adapter plugins that share C++ RTTI/state across shared objects; loading with `RTLD_NOW | RTLD_GLOBAL` when `libtorch_xpu.so` is present enables clean Level Zero device discovery.
3. **`--as-needed` Linker Stripping (`src/lantern/CMakeLists.txt`):** `ATen`'s `DispatchKey::XPU` kernels are registered by static constructors inside `libtorch_xpu.so` and `libc10_xpu.so`. Passing `LINKER:--no-as-needed` with `libtorch_xpu.so` + `libc10_xpu.so` (and providing the `torch::xpurt` / `torch::sycl` interface target so `xpu.cmake` does not demand the offline `icx` SYCL compiler when building host-only `lantern.so` with `g++`) links cleanly in `< 2` minutes.

---

## 2. Exported C++ Lantern & R Symbols Added on `feat/xpu-intel-arc`

| R Function | C++ Lantern Entrypoint | Underlying LibTorch API |
|---|---|---|
| `torch_device("xpu")` / `is_xpu_device()` | `_lantern_Device("xpu", ...)` | `torch::DeviceType::XPU` |
| `backends_xpu_is_available()` | `_lantern_backend_has_xpu()` | `at::detail::getXPUHooks().hasXPU()` |
| `xpu_is_available()` | `_lantern_xpu_is_available()` | `torch::xpu::is_available()` |
| `xpu_device_count()` | `_lantern_xpu_device_count()` | `torch::xpu::device_count()` |
| `xpu_current_device()` | `_lantern_xpu_current_device()` | `at::detail::getXPUHooks().current_device()` |
| `xpu_synchronize(device = 0L)` | `_lantern_xpu_synchronize()` | `torch::xpu::synchronize(device)` |
| `xpu_show_config(device = 0L)` | `_lantern_xpu_get_device_name()` | `at::detail::getXPUHooks().showConfig()` |
| `xpu_empty_cache(gc = TRUE)` | `_lantern_xpu_empty_cache()` | `gc(); gc(); xpu_synchronize(); XPUCachingAllocator::emptyCache()` |

### Unified-Memory GC Bridge (`LanternXPUAllocator` in `src/lantern/src/Allocator.cpp`)

On unified-memory Intel Arc iGPUs (e.g., Lunar Lake Arc 140V where Level Zero shares host DRAM via `xe` unreclaimable pages), R's garbage collector has no visibility into C++ `at::Tensor` allocations and PyTorch 2.8's `XPUCachingAllocator` does not invoke `FreeMemoryCallbacksRegistry`. `LanternXPUAllocator` wraps `XPUCachingAllocator::get()` via `c10::SetAllocator(DeviceType::XPU, ..., priority = 10)` to:
1. Trigger two-pass R GC (`(*call_r_gc)(...)`) every `R_TORCH_XPU_GC_STEP_MB` (default `1536` MiB) on the main R thread so multi-level R6 `nn_module` / `nn_parameter` graphs finalize cleanly.
2. Enforce a soft cached-pool ceiling `R_TORCH_XPU_MAX_RESERVED_MB` (default `6144` MiB), synchronizing and calling `XPUCachingAllocator::emptyCache()` before unified DRAM can be exhausted.
3. Recover from allocation failures by running full R GC + `emptyCache()` and retrying once.

Because `torch/xpu.h` and `ATen/detail/XPUHooksInterface.h` live in core `libtorch_cpu.so`, **the exact same C++ source compiles cleanly on CPU-only, CUDA, MPS, and Intel XPU builds**.

---

## 3. Standalone Zero-Python Runtime Layout

All shared libraries reside under a single `TORCH_HOME` directory (`/home/alrobles/.local/share/libtorch-2.8.0-xpu` with `RUNPATH=$ORIGIN`):
- `lib/liblantern.so`
- `lib/libtorch.so`, `lib/libtorch_cpu.so`, `lib/libtorch_xpu.so`, `lib/libc10.so`, `lib/libc10_xpu.so`
- `lib/libsycl.so.8`, `lib/libur_loader.so.0`, `lib/libur_adapter_level_zero.so.0`, `lib/libmkl_sycl_*.so.5`
- Host driver: `/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1` (`/dev/dri/renderD128`)

Usage from any R session:

```bash
TORCH_HOME="$HOME/.local/share/libtorch-2.8.0-xpu" \
R_LIBS_USER="$HOME/.local/share/R-xpu-lib" \
Rscript -e 'library(torch); print(xpu_is_available()); print(torch_randn(c(4,4), device="xpu"))'
```
