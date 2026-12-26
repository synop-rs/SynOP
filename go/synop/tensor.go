package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"io"
	"runtime"
)

// Tensor is an owned, GC-safe RAII wrapper around a Rust `SynopTensorHandle`.
// Call Close when finished to release native memory deterministically; a runtime
// finalizer is also registered as a safety net.
type Tensor struct {
	ptr *C.SynopTensorHandle
}

var _ io.Closer = (*Tensor)(nil)

func wrapTensor(raw *C.SynopTensorHandle) *Tensor {
	if raw == nil {
		return nil
	}
	t := &Tensor{ptr: raw}
	runtime.SetFinalizer(t, (*Tensor).Close)
	return t
}

func (t *Tensor) handle() (*C.SynopTensorHandle, error) {
	if t == nil || t.ptr == nil {
		return nil, &Error{
			Status:  StatusNullPointer,
			Message: "tensor handle is nil or closed",
		}
	}
	return t.ptr, nil
}

func optionalTensorHandle(t *Tensor) (*C.SynopTensorHandle, error) {
	if t == nil {
		return nil, nil
	}
	if t.ptr == nil {
		return nil, &Error{
			Status:  StatusNullPointer,
			Message: "optional tensor handle is already closed",
		}
	}
	return t.ptr, nil
}

// Close releases the underlying native tensor handle. It is safe and idempotent
// to call Close multiple times or on a nil receiver.
func (t *Tensor) Close() error {
	if t == nil || t.ptr == nil {
		return nil
	}
	ptr := t.ptr
	t.ptr = nil
	runtime.SetFinalizer(t, nil)
	C.synop_tensor_free(ptr)
	return nil
}

// NewTensorFromFloat32 creates an unverified F32 tensor from host data and shape.
// Unverified ingress permits -Inf masks; use NewFiniteTensorFromFloat32 to reject NaN/±Inf.
func NewTensorFromFloat32(data []float32, shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_from_f32(
			f32Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// NewTensorFromFloat64 creates an F64 tensor from host data and shape.
func NewTensorFromFloat64(data []float64, shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_from_f64(
			f64Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// NewTensorFromInt64 creates an I64 tensor from host data and shape.
func NewTensorFromInt64(data []int64, shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_from_i64(
			i64Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// NewTensorFromInt32 creates an I32 tensor from host data and shape
// (e.g., FAST DCT quantized action tokens or MoE slot indices).
func NewTensorFromInt32(data []int32, shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_compute_tensor_from_i32(
			i32Ptr(data),
			C.size_t(len(data)),
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Zeros creates a zero-initialized F32 tensor with the given shape.
func Zeros(shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_zeros_f32(
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Ones creates a ones-initialized F32 tensor with the given shape.
func Ones(shape []int64) (*Tensor, error) {
	var raw *C.SynopTensorHandle
	err := checkFFI(func() C.SynopStatus {
		return C.synop_tensor_ones_f32(
			i64Ptr(shape),
			C.size_t(len(shape)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Clone returns an independent tensor handle sharing the underlying storage.
func (t *Tensor) Clone() (*Tensor, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_clone(h, &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Rank returns the number of dimensions of the tensor.
func (t *Tensor) Rank() (int, error) {
	h, err := t.handle()
	if err != nil {
		return 0, err
	}
	defer runtime.KeepAlive(t)

	var rank C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_rank(h, &rank)
	})
	if err != nil {
		return 0, err
	}
	return int(rank), nil
}

// Numel returns the total number of elements in the tensor.
func (t *Tensor) Numel() (int, error) {
	h, err := t.handle()
	if err != nil {
		return 0, err
	}
	defer runtime.KeepAlive(t)

	var n C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_numel(h, &n)
	})
	if err != nil {
		return 0, err
	}
	return int(n), nil
}

// Shape returns the dimension sizes of the tensor.
func (t *Tensor) Shape() ([]int64, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	rank, err := t.Rank()
	if err != nil {
		return nil, err
	}
	if rank == 0 {
		return []int64{}, nil
	}
	dims := make([]int64, rank)
	var outRank C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_shape(h, i64Ptr(dims), C.size_t(len(dims)), &outRank)
	})
	if err != nil {
		return nil, err
	}
	return dims[:int(outRank)], nil
}

// DTypeTag returns the SynOP ABI dtype tag for the tensor.
func (t *Tensor) DTypeTag() (uint32, error) {
	h, err := t.handle()
	if err != nil {
		return 0, err
	}
	defer runtime.KeepAlive(t)

	var tag C.uint32_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_dtype_tag(h, &tag)
	})
	if err != nil {
		return 0, err
	}
	return uint32(tag), nil
}

// ToFloat32 copies the tensor contents into a new Go float32 slice.
func (t *Tensor) ToFloat32() ([]float32, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	n, err := t.Numel()
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return []float32{}, nil
	}
	out := make([]float32, n)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_copy_f32(h, f32Ptr(out), C.size_t(len(out)))
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ToFloat64 copies the tensor contents into a new Go float64 slice.
func (t *Tensor) ToFloat64() ([]float64, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	n, err := t.Numel()
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return []float64{}, nil
	}
	out := make([]float64, n)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_copy_f64(h, f64Ptr(out), C.size_t(len(out)))
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ToInt64 copies the tensor contents into a new Go int64 slice.
func (t *Tensor) ToInt64() ([]int64, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	n, err := t.Numel()
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return []int64{}, nil
	}
	out := make([]int64, n)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_copy_i64(h, i64Ptr(out), C.size_t(len(out)))
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// ToInt32 copies an I32 tensor's contents into a new Go int32 slice.
func (t *Tensor) ToInt32() ([]int32, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	n, err := t.Numel()
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return []int32{}, nil
	}
	out := make([]int32, n)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_tensor_copy_i32(h, i32Ptr(out), C.size_t(len(out)))
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// Add performs elementwise addition `t + other`.
func (t *Tensor) Add(other *Tensor) (*Tensor, error) {
	ha, err := t.handle()
	if err != nil {
		return nil, err
	}
	hb, err := other.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)
	defer runtime.KeepAlive(other)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_add(ha, hb, &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Sub performs elementwise subtraction `t - other`.
func (t *Tensor) Sub(other *Tensor) (*Tensor, error) {
	ha, err := t.handle()
	if err != nil {
		return nil, err
	}
	hb, err := other.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)
	defer runtime.KeepAlive(other)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_sub(ha, hb, &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Mul performs elementwise multiplication `t * other`.
func (t *Tensor) Mul(other *Tensor) (*Tensor, error) {
	ha, err := t.handle()
	if err != nil {
		return nil, err
	}
	hb, err := other.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)
	defer runtime.KeepAlive(other)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_mul(ha, hb, &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Matmul computes matrix multiplication `t @ other` (or `t @ other^T` when transposeB is true).
func (t *Tensor) Matmul(other *Tensor, transposeB bool) (*Tensor, error) {
	ha, err := t.handle()
	if err != nil {
		return nil, err
	}
	hb, err := other.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)
	defer runtime.KeepAlive(other)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_matmul(ha, hb, C.bool(transposeB), &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}

// Softmax computes numerically stable softmax along the last dimension.
func (t *Tensor) Softmax() (*Tensor, error) {
	h, err := t.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(t)

	var raw *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tensor_softmax(h, &raw)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(raw), nil
}
