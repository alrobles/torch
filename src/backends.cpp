#define TORCH_TYPES_
#include <torch.h>

// [[Rcpp::export]]
bool cpp_backends_mkldnn_is_available() { return lantern_backend_has_mkldnn(); }

// [[Rcpp::export]]
bool cpp_backends_mkl_is_available() { return lantern_backend_has_mkl(); }

// [[Rcpp::export]]
bool cpp_backends_openmp_is_available() { return lantern_backend_has_openmp(); }

// [[Rcpp::export]]
bool cpp_backends_mps_is_available() { return lantern_backend_has_mps(); }

// [[Rcpp::export]]
void cpp_mps_synchronize() { lantern_mps_synchronize(); }

// [[Rcpp::export]]
bool cpp_backends_xpu_is_available() { return lantern_backend_has_xpu(); }

// [[Rcpp::export]]
bool cpp_xpu_is_available() { return lantern_xpu_is_available(); }

// [[Rcpp::export]]
int64_t cpp_xpu_device_count() { return lantern_xpu_device_count(); }

// [[Rcpp::export]]
int64_t cpp_xpu_current_device() { return lantern_xpu_current_device(); }

// [[Rcpp::export]]
void cpp_xpu_synchronize(int64_t device_index) { lantern_xpu_synchronize(device_index); }

// [[Rcpp::export]]
std::string cpp_xpu_get_device_name(int64_t device_index) {
  const char* s = lantern_xpu_get_device_name(device_index);
  if (s == nullptr) return std::string("");
  std::string out(s);
  lantern_const_char_delete(s);
  return out;
}

// [[Rcpp::export]]
void cpp_xpu_empty_cache() { lantern_xpu_empty_cache(); }
