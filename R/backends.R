
#' CuDNN is available
#'
#' @export
backends_cudnn_is_available <- function() {
  cpp_cudnn_is_available()
}

backends_cudnn_enabled <- backends_cudnn_is_available

#' CuDNN version
#'
#' @export
backends_cudnn_version <- function() {
  if (!backends_cudnn_is_available()) {
    runtime_error("CuDNN is not available.")
  }

  v <- cpp_cudnn_runtime_version()
  major <- trunc(v / 1000)
  minor <- trunc((v - major * 1000) / 100)
  patch <- v - major * 1000 - minor * 100
  numeric_version(paste(major, minor, patch, sep = "."))
}

#' MKLDNN is available
#' @return Returns whether LibTorch is built with MKL-DNN support.
#' @export
backends_mkldnn_is_available <- function() {
  cpp_backends_mkldnn_is_available()
}

#' MKL is available
#' @return Returns whether LibTorch is built with MKL support.
#' @export
backends_mkl_is_available <- function() {
  cpp_backends_mkl_is_available()
}

#' OpenMP is available
#' @return Returns whether LibTorch is built with OpenMP support.
#' @export
backends_openmp_is_available <- function() {
  cpp_backends_openmp_is_available()
}

#' MPS is available
#' @return Returns whether LibTorch is built with MPS support.
#' @export
backends_mps_is_available <- function() {
  cpp_backends_mps_is_available()
}

#' XPU backend is available
#' @return Returns whether LibTorch is built with Intel XPU support.
#' @export
backends_xpu_is_available <- function() {
  cpp_backends_xpu_is_available()
}

#' Intel XPU runtime is available
#' @return Logical scalar indicating whether at least one Intel XPU device is usable.
#' @export
xpu_is_available <- function() {
  if (!torch_is_installed()) return(FALSE)
  cpp_xpu_is_available()
}

#' Number of Intel XPU devices
#' @return Integer count of detected Intel XPU devices.
#' @export
xpu_device_count <- function() {
  as.integer(cpp_xpu_device_count())
}

#' Current Intel XPU device index
#' @return 0-based integer device index.
#' @export
xpu_current_device <- function() {
  as.integer(cpp_xpu_current_device())
}

#' Synchronize an Intel XPU device
#' @param device 0-based integer device index (default `0L`).
#' @export
xpu_synchronize <- function(device = 0L) {
  cpp_xpu_synchronize(as.integer(device))
  invisible(NULL)
}

#' Intel XPU configuration / version string
#' @param device 0-based integer device index (default `0L`).
#' @export
xpu_show_config <- function(device = 0L) {
  cpp_xpu_get_device_name(as.integer(device))
}

#' Empty the Intel XPU caching allocator
#' @param gc Logical scalar; if `TRUE` (default), runs two R garbage-collection
#'   passes and synchronizes XPU streams before releasing cached segments back
#'   to the Level Zero driver.
#' @export
xpu_empty_cache <- function(gc = TRUE) {
  if (isTRUE(gc)) {
    base::gc(verbose = FALSE)
    base::gc(verbose = FALSE)
  }
  if (xpu_is_available()) {
    xpu_synchronize()
  }
  cpp_xpu_empty_cache()
  invisible(NULL)
}
