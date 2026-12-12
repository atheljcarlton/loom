"""Direct ctypes interface to NVIDIA CUDA Driver API (nvcuda) and NVRTC.

Requires zero external GPU packages: allocates device memory, compiles
generated CUDA C to PTX in-process via NVRTC, loads modules into the primary
CUDA context, launches kernels, and measures exact GPU time via CUDA Events.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

# CUDA device attribute IDs (from cuda.h)
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36
_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API or NVRTC call fails."""


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    compute_major: int
    compute_minor: int
    total_mem_bytes: int
    sm_count: int
    peak_bandwidth_gbs: float

    @property
    def arch(self) -> str:
        return f"compute_{self.compute_major}{self.compute_minor}"

    @property
    def sm(self) -> str:
        return f"sm_{self.compute_major}{self.compute_minor}"


def _load_cuda_driver() -> ctypes.CDLL:
    candidates = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise CudaError("Could not load NVIDIA CUDA driver library (nvcuda / libcuda).")


def _load_nvrtc() -> ctypes.CDLL:
    candidates: list[str] = []
    if sys.platform == "win32":
        cuda_path = os.environ.get("CUDA_PATH", "")
        if cuda_path:
            candidates.extend(glob.glob(os.path.join(cuda_path, "bin", "nvrtc64_*.dll")))
            candidates.extend(glob.glob(os.path.join(cuda_path, "bin", "x64", "nvrtc64_*.dll")))
        candidates.extend(
            glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\nvrtc64_*.dll")
        )
        candidates.extend(
            glob.glob(
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\x64\nvrtc64_*.dll"
            )
        )
        candidates.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"])
    else:
        candidates.extend(
            [
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "/usr/local/cuda/lib64/libnvrtc.so",
            ]
        )

    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    raise CudaError("Could not locate NVIDIA NVRTC library (nvrtc64_*.dll / libnvrtc.so).")


class DeviceBuffer:
    """Owns a contiguous GPU allocation (`CUdeviceptr`) of `nbytes` bytes."""

    def __init__(self, runtime: CudaRuntime, ptr: int, nbytes: int) -> None:
        self._rt = runtime
        self.ptr = ptr
        self.nbytes = nbytes

    def copy_from_numpy(self, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        if c_arr.nbytes > self.nbytes:
            raise ValueError(f"Array ({c_arr.nbytes} B) exceeds DeviceBuffer ({self.nbytes} B).")
        self._rt.memcpy_htod(self.ptr, c_arr.ctypes.data, c_arr.nbytes)

    def to_numpy(self, shape: tuple[int, ...], dtype: Any = np.float32) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self._rt.memcpy_dtoh(out.ctypes.data, self.ptr, out.nbytes)
        return out

    def free(self) -> None:
        if self.ptr != 0:
            self._rt.free_ptr(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        self.free()


class CudaRuntime:
    """Minimal CUDA Driver + NVRTC runtime sharing the device primary context."""

    def __init__(self, device_id: int = 0) -> None:
        self._cu = _load_cuda_driver()
        self._nvrtc = _load_nvrtc()
        self._setup_signatures()

        self._check_cu(self._cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._check_cu(self._cu.cuDeviceGet(ctypes.byref(dev), device_id), "cuDeviceGet")
        self.device = dev.value

        ctx = ctypes.c_void_p()
        self._check_cu(
            self._cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), self.device),
            "cuDevicePrimaryCtxRetain",
        )
        self.ctx = ctx
        self._check_cu(self._cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        self.info = self._query_device_info()
        self._kernel_cache: dict[tuple[str, str], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

    def _setup_signatures(self) -> None:
        cu = self._cu
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_size = ctypes.c_size_t
        c_u64 = ctypes.c_uint64
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p

        cu.cuInit.argtypes = [c_uint]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
        cu.cuDeviceGetName.argtypes = [c_cp, c_int, c_int]
        cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(c_size), c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_vp), c_int]
        cu.cuCtxSetCurrent.argtypes = [c_vp]
        cu.cuCtxSynchronize.argtypes = []
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), c_size]
        cu.cuMemFree_v2.argtypes = [c_u64]
        cu.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, c_size]
        cu.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, c_size]
        cu.cuMemcpyDtoD_v2.argtypes = [c_u64, c_u64, c_size]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_vp]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_cp]
        cu.cuLaunchKernel.argtypes = [
            c_vp,
            c_uint, c_uint, c_uint,  # gridDim
            c_uint, c_uint, c_uint,  # blockDim
            c_uint,                  # sharedMemBytes
            c_vp,                    # hStream
            ctypes.POINTER(c_vp),    # kernelParams
            ctypes.POINTER(c_vp),    # extra
        ]
        cu.cuEventCreate.argtypes = [ctypes.POINTER(c_vp), c_uint]
        cu.cuEventDestroy_v2.argtypes = [c_vp]
        cu.cuEventRecord.argtypes = [c_vp, c_vp]
        cu.cuEventSynchronize.argtypes = [c_vp]
        cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_vp, c_vp]
        cu.cuGetErrorString.argtypes = [c_int, ctypes.POINTER(c_cp)]

        nv = self._nvrtc
        nv.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp), c_cp, c_cp, c_int, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)
        ]
        nv.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        nv.nvrtcCompileProgram.argtypes = [c_vp, c_int, ctypes.POINTER(c_cp)]
        nv.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_size)]
        nv.nvrtcGetPTX.argtypes = [c_vp, c_cp]
        nv.nvrtcGetCUBINSize.argtypes = [c_vp, ctypes.POINTER(c_size)]
        nv.nvrtcGetCUBIN.argtypes = [c_vp, c_cp]
        nv.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_size)]
        nv.nvrtcGetProgramLog.argtypes = [c_vp, c_cp]
        nv.nvrtcGetErrorString.argtypes = [c_int]
        nv.nvrtcGetErrorString.restype = c_cp

    def _check_cu(self, code: int, fn: str) -> None:
        if code != 0:
            err_ptr = ctypes.c_char_p()
            self._cu.cuGetErrorString(code, ctypes.byref(err_ptr))
            msg = err_ptr.value.decode("utf-8", errors="replace") if err_ptr.value else f"code {code}"
            raise CudaError(f"{fn} failed: {msg}")

    def _query_device_info(self) -> DeviceInfo:
        name_buf = ctypes.create_string_buffer(256)
        self._check_cu(self._cu.cuDeviceGetName(name_buf, 256, self.device), "cuDeviceGetName")
        total = ctypes.c_size_t(0)
        self._check_cu(
            self._cu.cuDeviceTotalMem_v2(ctypes.byref(total), self.device), "cuDeviceTotalMem"
        )

        def _attr(attr_id: int) -> int:
            val = ctypes.c_int(0)
            self._check_cu(
                self._cu.cuDeviceGetAttribute(ctypes.byref(val), attr_id, self.device),
                f"cuDeviceGetAttribute({attr_id})",
            )
            return int(val.value)

        major = _attr(_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        minor = _attr(_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        sms = _attr(_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        mem_clk_khz = _attr(_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
        bus_bits = _attr(_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
        # DDR / GDDR effective transfer rate: 2 * clock * (bus_width / 8)
        peak_gbs = 2.0 * (mem_clk_khz * 1e3) * (bus_bits / 8.0) / 1e9

        return DeviceInfo(
            name=name_buf.value.decode("utf-8", errors="replace"),
            compute_major=major,
            compute_minor=minor,
            total_mem_bytes=int(total.value),
            sm_count=sms,
            peak_bandwidth_gbs=peak_gbs,
        )

    def ensure_context(self) -> None:
        self._check_cu(self._cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def alloc(self, nbytes: int) -> DeviceBuffer:
        self.ensure_context()
        size = max(4, int(nbytes))
        ptr = ctypes.c_uint64(0)
        self._check_cu(self._cu.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc")
        return DeviceBuffer(self, int(ptr.value), size)

    def free_ptr(self, ptr: int) -> None:
        if ptr:
            self.ensure_context()
            self._cu.cuMemFree_v2(ctypes.c_uint64(ptr))

    def memcpy_htod(self, dst_ptr: int, src_host_ptr: int, nbytes: int) -> None:
        self.ensure_context()
        self._check_cu(
            self._cu.cuMemcpyHtoD_v2(ctypes.c_uint64(dst_ptr), ctypes.c_void_p(src_host_ptr), nbytes),
            "cuMemcpyHtoD",
        )

    def memcpy_dtoh(self, dst_host_ptr: int, src_ptr: int, nbytes: int) -> None:
        self.ensure_context()
        self._check_cu(
            self._cu.cuMemcpyDtoH_v2(ctypes.c_void_p(dst_host_ptr), ctypes.c_uint64(src_ptr), nbytes),
            "cuMemcpyDtoH",
        )

    def memcpy_dtod(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        self.ensure_context()
        self._check_cu(
            self._cu.cuMemcpyDtoD_v2(ctypes.c_uint64(dst_ptr), ctypes.c_uint64(src_ptr), nbytes),
            "cuMemcpyDtoD",
        )

    def from_numpy(self, arr: np.ndarray) -> DeviceBuffer:
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        buf = self.alloc(c_arr.nbytes)
        buf.copy_from_numpy(c_arr)
        return buf

    def synchronize(self) -> None:
        self.ensure_context()
        self._check_cu(self._cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def compile_binary(self, cuda_src: str, *, fast_math: bool = True) -> bytes:
        """Compile CUDA C source directly to native SASS CUBIN (or PTX fallback) via NVRTC."""
        # Prefer native CUBIN (`sm_XX`): avoids PTX-ISA version skew between newer toolkits
        # and slightly older display drivers, and skips driver-side PTX->SASS JIT overhead.
        for use_cubin in (True, False):
            arch_flag = f"--gpu-architecture={self.info.sm if use_cubin else self.info.arch}"
            prog = ctypes.c_void_p()
            src_bytes = cuda_src.encode("utf-8")
            rc = self._nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src_bytes, b"loom_kernel.cu", 0, None, None
            )
            if rc != 0:
                raise CudaError(
                    f"nvrtcCreateProgram failed: {self._nvrtc.nvrtcGetErrorString(rc).decode()}"
                )
            try:
                opts = [arch_flag.encode("utf-8")]
                if fast_math:
                    opts.append(b"--use_fast_math")
                opts_arr = (ctypes.c_char_p * len(opts))(*opts)

                comp_rc = self._nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
                if comp_rc != 0:
                    log_size = ctypes.c_size_t(0)
                    self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                    log_buf = ctypes.create_string_buffer(max(1, log_size.value))
                    self._nvrtc.nvrtcGetProgramLog(prog, log_buf)
                    log_str = log_buf.value.decode("utf-8", errors="replace")
                    if use_cubin:
                        continue
                    raise CudaError(
                        f"NVRTC compilation failed:\n{log_str}\n--- Source ---\n{cuda_src}"
                    )

                if use_cubin:
                    cubin_size = ctypes.c_size_t(0)
                    if (
                        self._nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_size)) == 0
                        and cubin_size.value > 0
                    ):
                        buf = ctypes.create_string_buffer(cubin_size.value)
                        if self._nvrtc.nvrtcGetCUBIN(prog, buf) == 0:
                            return buf.raw
                    continue

                ptx_size = ctypes.c_size_t(0)
                self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
                ptx_buf = ctypes.create_string_buffer(ptx_size.value)
                self._nvrtc.nvrtcGetPTX(prog, ptx_buf)
                return ptx_buf.raw
            finally:
                self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        raise CudaError("NVRTC failed to emit CUBIN or PTX.")

    def get_kernel(self, cuda_src: str, fn_name: str, *, fast_math: bool = True) -> ctypes.c_void_p:
        """Compile (with caching) and return a `CUfunction` handle for `fn_name`."""
        key = (hashlib.sha256(cuda_src.encode("utf-8")).hexdigest(), fn_name)
        cached = self._kernel_cache.get(key)
        if cached is not None:
            return cached[1]

        self.ensure_context()
        binary = self.compile_binary(cuda_src, fast_math=fast_math)
        mod = ctypes.c_void_p()
        self._check_cu(self._cu.cuModuleLoadData(ctypes.byref(mod), binary), "cuModuleLoadData")
        func = ctypes.c_void_p()
        self._check_cu(
            self._cu.cuModuleGetFunction(ctypes.byref(func), mod, fn_name.encode("utf-8")),
            f"cuModuleGetFunction({fn_name})",
        )
        self._kernel_cache[key] = (mod, func)
        return func

    def launch(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        params: list[Any],
        shared_mem_bytes: int = 0,
    ) -> None:
        """Launch a compiled CUDA kernel with `ctypes` scalar/pointer arguments."""
        self.ensure_context()
        param_ptrs = (ctypes.c_void_p * len(params))(
            *[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params]
        )
        self._check_cu(
            self._cu.cuLaunchKernel(
                func,
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                int(shared_mem_bytes),
                None,
                param_ptrs,
                None,
            ),
            "cuLaunchKernel",
        )

    def time_ms(self, fn: Any, *, warmup: int = 5, iters: int = 30) -> float:
        """Measure median-clean average GPU execution time in milliseconds using CUDA Events."""
        self.ensure_context()
        for _ in range(warmup):
            fn()
        self.synchronize()

        ev_start = ctypes.c_void_p()
        ev_end = ctypes.c_void_p()
        self._check_cu(self._cu.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate")
        self._check_cu(self._cu.cuEventCreate(ctypes.byref(ev_end), 0), "cuEventCreate")
        try:
            self._check_cu(self._cu.cuEventRecord(ev_start, None), "cuEventRecord")
            for _ in range(iters):
                fn()
            self._check_cu(self._cu.cuEventRecord(ev_end, None), "cuEventRecord")
            self._check_cu(self._cu.cuEventSynchronize(ev_end), "cuEventSynchronize")
            elapsed = ctypes.c_float(0.0)
            self._check_cu(
                self._cu.cuEventElapsedTime(ctypes.byref(elapsed), ev_start, ev_end),
                "cuEventElapsedTime",
            )
            return float(elapsed.value) / float(iters)
        finally:
            self._cu.cuEventDestroy_v2(ev_start)
            self._cu.cuEventDestroy_v2(ev_end)


_GLOBAL_RT: CudaRuntime | None = None


def cuda_available() -> bool:
    try:
        get_cuda_runtime()
        return True
    except CudaError:
        return False


def get_cuda_runtime() -> CudaRuntime:
    global _GLOBAL_RT
    if _GLOBAL_RT is None:
        _GLOBAL_RT = CudaRuntime(0)
    return _GLOBAL_RT
