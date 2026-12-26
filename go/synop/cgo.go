// Package synop provides idiomatic Go bindings for SynOP (`libsynop_ffi`) over
// its pure ISO C99 ABI with PanicFirewall error propagation, GC-safe RAII
// tensor handles, compile-time-guided Finite/MaskSafe tensor safety types,
// Layer 1 quantized/FP8/fused decode, CuTe Swizzle, Composable EVT Matmul,
// SubCubic-LLM (arXiv:2612.40290) & multimodal frontier ops (Radial, SVG2,
// SageAttention, TDT, FAST DCT), Layer 3/5 RTC, looped-diffusion stitching,
// dyadic KV eviction, calibrated serving & escalation gates, Layer 6 RLCD, masked RL surrogates &
// physical AI training primitives (MeanFlow, Shortcut/SCFM, GRPO-Guard,
// Negative-WER, ReinFlow, FQL), and the SynOP Central Hub Transpiler.
package synop

/*
#cgo CFLAGS: -I${SRCDIR}/../../cpp/include -I${SRCDIR}/../../cpp/include/synop -I${SRCDIR}/../../generated/include
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -L${SRCDIR}/../../target/debug
#cgo linux LDFLAGS: -Wl,-rpath,${SRCDIR}/../../target/release -Wl,-rpath,${SRCDIR}/../../target/debug -lsynop_ffi -lm -ldl -lpthread
#cgo darwin LDFLAGS: -Wl,-rpath,${SRCDIR}/../../target/release -Wl,-rpath,${SRCDIR}/../../target/debug -lsynop_ffi -lm
#cgo windows LDFLAGS: -lsynop_ffi -lm
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"
)

// Version returns the NUL-terminated UTF-8 SynOP library version string.
func Version() string {
	ptr := C.synop_version_utf8()
	if ptr == nil {
		return ""
	}
	return C.GoString(ptr)
}

// ABIVersion returns the synop-opschema SSOT ABI version constant.
func ABIVersion() uint32 {
	return uint32(C.synop_abi_version())
}

// CoreOpCount returns the live pinned core operation count from synop-opschema.
func CoreOpCount() uint32 {
	return uint32(C.synop_core_op_count())
}

// TargetBackendsCount returns the number of hardware backends supported by SynOP.
func TargetBackendsCount() int {
	return int(C.synop_target_backends_count())
}

// TargetBackendAt returns the UTF-8 name of the target hardware backend at index.
func TargetBackendAt(index int) (string, error) {
	if index < 0 {
		return "", &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("backend index must be non-negative, got %d", index),
		}
	}
	buf := make([]byte, 128)
	var outLen C.size_t
	err := checkFFI(func() C.SynopStatus {
		return C.synop_target_backend_at(
			C.size_t(index),
			(*C.char)(unsafe.Pointer(&buf[0])),
			C.size_t(len(buf)),
			&outLen,
		)
	})
	if err != nil {
		if int(outLen) >= len(buf) {
			buf = make([]byte, int(outLen)+1)
			err = checkFFI(func() C.SynopStatus {
				return C.synop_target_backend_at(
					C.size_t(index),
					(*C.char)(unsafe.Pointer(&buf[0])),
					C.size_t(len(buf)),
					&outLen,
				)
			})
		}
		if err != nil {
			return "", err
		}
	}
	return string(buf[:int(outLen)]), nil
}

// TargetBackends returns all hardware backend names supported by SynOP.
func TargetBackends() ([]string, error) {
	n := TargetBackendsCount()
	out := make([]string, 0, n)
	for i := 0; i < n; i++ {
		name, err := TargetBackendAt(i)
		if err != nil {
			return nil, err
		}
		out = append(out, name)
	}
	return out, nil
}

func f32Ptr(s []float32) *C.float {
	if len(s) == 0 {
		return nil
	}
	return (*C.float)(unsafe.Pointer(&s[0]))
}

func f64Ptr(s []float64) *C.double {
	if len(s) == 0 {
		return nil
	}
	return (*C.double)(unsafe.Pointer(&s[0]))
}

func i64Ptr(s []int64) *C.int64_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.int64_t)(unsafe.Pointer(&s[0]))
}

func u64Ptr(s []uint64) *C.uint64_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.uint64_t)(unsafe.Pointer(&s[0]))
}

func i32Ptr(s []int32) *C.int32_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.int32_t)(unsafe.Pointer(&s[0]))
}

func u32Ptr(s []uint32) *C.uint32_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.uint32_t)(unsafe.Pointer(&s[0]))
}

func sizeTPtr(s []C.size_t) *C.size_t {
	if len(s) == 0 {
		return nil
	}
	return (*C.size_t)(unsafe.Pointer(&s[0]))
}

func intsToSizeT(values []int, field string) ([]C.size_t, error) {
	if len(values) == 0 {
		return nil, nil
	}
	out := make([]C.size_t, len(values))
	for i, v := range values {
		if v < 0 {
			return nil, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("%s[%d] must be non-negative, got %d", field, i, v),
			}
		}
		out[i] = C.size_t(v)
	}
	return out, nil
}

func intsToUint32(values []int, field string) ([]uint32, error) {
	if len(values) == 0 {
		return nil, nil
	}
	out := make([]uint32, len(values))
	for i, v := range values {
		if v < 0 || uint64(v) > math.MaxUint32 {
			return nil, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("%s[%d] must fit in uint32, got %d", field, i, v),
			}
		}
		out[i] = uint32(v)
	}
	return out, nil
}

func takeOwnedCString(ptr *C.char) string {
	if ptr == nil {
		return ""
	}
	defer C.synop_string_free(ptr)
	return C.GoString(ptr)
}
