"""SynOP 입문 예제 01: 손글씨 숫자(MNIST 형식) 2층 MLP 학습 · 평가 · 저장.

- 로컬에 MNIST IDX 파일(`data/MNIST/raw/train-images-idx3-ubyte` 등)이 있으면 그대로 읽습니다.
- 파일이 없는 오프라인 환경에서는 동일한 784차원(28x28) 합성 숫자 패턴으로 대체 실행해
  인터넷 연결 없이도 전체 학습 파이프라인을 바로 검증할 수 있습니다.

실행:
    CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/01_mnist_basics.py
"""

from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import synop
from synop import autograd, io, nn

INPUT_DIM = 28 * 28
HIDDEN_DIM = 64
NUM_CLASSES = 10


def _read_idx_images(path: Path, limit: int) -> list[list[float]]:
    data = path.read_bytes()
    magic, count, rows, cols = struct.unpack_from(">IIII", data, 0)
    if magic != 2051:
        raise ValueError(f"Invalid MNIST image magic: {magic}")
    n = min(count, limit)
    stride = rows * cols
    offset = 16
    return [
        [data[offset + i * stride + j] / 255.0 for j in range(stride)]
        for i in range(n)
    ]


def _read_idx_labels(path: Path, limit: int) -> list[int]:
    data = path.read_bytes()
    magic, count = struct.unpack_from(">II", data, 0)
    if magic != 2049:
        raise ValueError(f"Invalid MNIST label magic: {magic}")
    n = min(count, limit)
    return list(data[8 : 8 + n])


def make_synthetic_digits(count: int, seed: int = 42) -> tuple[list[list[float]], list[int]]:
    """오프라인 환경에서도 10개 숫자 클래스를 학습·검증할 수 있는 28x28 합성 데이터."""
    rng = synop.PhiloxRng(seed, synop.RngDomain.DATA_SHUFFLE)
    images: list[list[float]] = []
    labels: list[int] = []
    for i in range(count):
        label = i % NUM_CLASSES
        # 클래스마다 고유한 공간 대역(28x28)과 약한 노이즈를 부여합니다.
        band_row = (label * 2) % 24
        band_col = ((label * 5) % 20)
        pixels = [0.0] * INPUT_DIM
        for r in range(28):
            for c in range(28):
                val = 0.0
                if band_row <= r < band_row + 4 and band_col <= c < band_col + 8:
                    val = 0.9
                elif r == (label * 2 + c) % 28:
                    val = 0.35
                noise = (rng.next_unit_f32() - 0.5) * 0.1
                pixels[r * 28 + c] = max(0.0, min(1.0, val + noise))
        images.append(pixels)
        labels.append(label)
    return images, labels


def load_mnist_or_synthetic(
    data_dir: Path,
    train_limit: int = 600,
    eval_limit: int = 200,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int], str]:
    train_img = data_dir / "train-images-idx3-ubyte"
    train_lbl = data_dir / "train-labels-idx1-ubyte"
    test_img = data_dir / "t10k-images-idx3-ubyte"
    test_lbl = data_dir / "t10k-labels-idx1-ubyte"
    if all(p.exists() for p in (train_img, train_lbl, test_img, test_lbl)):
        return (
            _read_idx_images(train_img, train_limit),
            _read_idx_labels(train_lbl, train_limit),
            _read_idx_images(test_img, eval_limit),
            _read_idx_labels(test_lbl, eval_limit),
            "mnist-idx",
        )
    tr_x, tr_y = make_synthetic_digits(train_limit, seed=42)
    ev_x, ev_y = make_synthetic_digits(eval_limit, seed=1024)
    return tr_x, tr_y, ev_x, ev_y, "synthetic-28x28"


def flatten_batch(samples: list[list[float]]) -> synop.Tensor:
    flat: list[float] = []
    for row in samples:
        flat.extend(row)
    return synop.Tensor.from_list(flat, [len(samples), INPUT_DIM])


def evaluate(
    fc1: nn.Linear,
    fc2: nn.Linear,
    images: list[list[float]],
    labels: list[int],
    batch_size: int = 50,
) -> float:
    correct = 0
    for start in range(0, len(images), batch_size):
        xb = flatten_batch(images[start : start + batch_size])
        yb = labels[start : start + batch_size]
        # 추론 경로: Tape를 만들지 않고 순전파만 수행합니다.
        h_relu = synop.compute.activation(fc1.forward(xb), "relu")
        logits = fc2.forward(h_relu).tolist()
        bs = len(yb)
        for row_idx in range(bs):
            row = logits[row_idx * NUM_CLASSES : (row_idx + 1) * NUM_CLASSES]
            pred = max(range(NUM_CLASSES), key=lambda k: row[k])
            if pred == yb[row_idx]:
                correct += 1
    return correct / max(1, len(images))


def main() -> None:
    data_dir = Path("data/MNIST/raw")
    train_x, train_y, eval_x, eval_y, source = load_mnist_or_synthetic(
        data_dir, train_limit=400, eval_limit=100
    )
    print(f"[dataset] source={source}, train={len(train_x)}, eval={len(eval_x)}")

    # 1. 2층 MLP 모델 초기화 (Philox 결정론적 시드)
    fc1 = nn.Linear(INPUT_DIM, HIDDEN_DIM, bias=True, seed=7)
    fc2 = nn.Linear(HIDDEN_DIM, NUM_CLASSES, bias=True, seed=13)
    w1, b1 = fc1.weight, fc1.bias
    w2, b2 = fc2.weight, fc2.bias
    assert b1 is not None and b2 is not None

    # 2. 옵티마이저 & 코사인 워밍업 학습률 스케줄러
    epochs = 6
    batch_size = 40
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    total_steps = epochs * steps_per_epoch
    optimizer = autograd.AdamW([w1, b1, w2, b2], lr=0.01, weight_decay=0.0)
    scheduler = autograd.CosineWarmupScheduler(
        base_lr=0.01, min_lr=0.001, warmup_steps=5, total_steps=total_steps
    )

    # 3. 학습 루프
    global_step = 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        indices = io.build_sample_indices(len(train_x), shuffle=True, seed=100 + epoch)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            xb = flatten_batch([train_x[i] for i in batch_ids])
            yb = synop.Tensor.from_u32_list(
                [train_y[i] for i in batch_ids], [len(batch_ids)]
            )

            optimizer.set_lr(scheduler.lr_at(global_step))
            fc1.set_weight(w1)
            fc1.set_bias(b1)
            fc2.set_weight(w2)
            fc2.set_bias(b2)

            tape = autograd.Tape()
            tx = tape.leaf(xb, requires_grad=False)
            h, leaves1 = fc1.forward_train(tape, tx)
            h_relu = tape.relu(h)
            logits, leaves2 = fc2.forward_train(tape, h_relu)
            loss, loss_id = tape.cross_entropy_loss(logits, yb)
            grads = tape.backward_from_loss(loss_id)

            raw_grads = [
                grads.get(leaves1[0]),
                grads.get(leaves1[1]),
                grads.get(leaves2[0]),
                grads.get(leaves2[1]),
            ]
            if any(g is None for g in raw_grads):
                raise RuntimeError("Missing gradient on one or more parameters")
            _, clipped = autograd.clip_grad_norm(raw_grads, max_norm=5.0)
            w1, b1, w2, b2 = optimizer.step([w1, b1, w2, b2], clipped)

            epoch_loss += loss
            n_batches += 1
            global_step += 1

        fc1.set_weight(w1)
        fc1.set_bias(b1)
        fc2.set_weight(w2)
        fc2.set_bias(b2)
        acc = evaluate(fc1, fc2, eval_x, eval_y)
        print(
            f"[epoch {epoch}/{epochs}] loss={epoch_loss / n_batches:.4f} "
            f"eval_acc={acc * 100:.1f}% lr={scheduler.lr_at(global_step - 1):.5f}"
        )

    elapsed = time.perf_counter() - t0
    print(f"[done] elapsed={elapsed:.2f}s, steps={optimizer.step_count}")

    # 4. Safetensors 포맷으로 안전하게 가중치 저장 & 복원 검증 (무피클)
    ckpt_path = Path("examples/python/_mnist_mlp_demo.safetensors")
    io.save_safetensors(
        str(ckpt_path),
        {
            "fc1.weight": w1,
            "fc1.bias": b1,
            "fc2.weight": w2,
            "fc2.bias": b2,
        },
    )
    loaded = io.load_safetensors(str(ckpt_path))
    print(f"[checkpoint] saved={ckpt_path}, loaded_keys={sorted(loaded.keys())}")
    ckpt_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
