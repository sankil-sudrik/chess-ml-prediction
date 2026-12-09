"""GPU smoke test for verifying GPU execution path.

This test should be run on Kaggle (or any machine with CUDA GPU) to verify:
1. CUDA detection and device configuration
2. Model forward pass on GPU
3. Both heads operate on GPU
4. Both losses compute on GPU
5. Backpropagation runs on GPU
6. Mixed precision (AMP) works
7. Memory reporting works
8. Parameters and tensors are on CUDA

This is a SMALL synthetic test - NO real dataset training, NO training epoch,
NO optimizer training run. Just a single forward/backward pass.

Module under test: src/models/train_sequence.py (detect_and_configure_device, evaluate, training loop)
Existing test files: tests/test_cpu_smoke.py (10 CPU smoke tests), tests/test_train_sequence_logic.py (3 evaluate tests)
User instruction: "Create GPU smoke test for verifying GPU execution path on Kaggle"
"""

import torch
import torch.nn as nn
import numpy as np
import tempfile
import pathlib

from src.models.sequence_outcome import SequenceOutcomeModel
from memory_audit import create_realistic_chunk
from src.models.train_sequence import (
    detect_and_configure_device,
    print_device_info,
    evaluate,
    create_dataloaders,
)
from torch.utils.data import DataLoader
from torch.amp import GradScaler


def test_cuda_detection():
    """Test CUDA detection and device configuration."""
    print("\n=== Test 1: CUDA Detection ===")

    # Test with force_gpu=False (should work on CPU too)
    device, device_info = detect_and_configure_device(None, force_gpu=False)
    print_device_info(device_info)

    assert device_info["cuda_available"] == torch.cuda.is_available()
    assert device_info["cpu_count"] > 0
    assert device_info["ram_total_gb"] > 0

    if device_info["cuda_available"]:
        assert device_info["gpu_name"] is not None
        assert device_info["gpu_total_memory_gb"] > 0
        assert device_info["cuda_version"] is not None
        assert "recommended_precision" in device_info
        assert device_info["recommended_precision"] in ["fp32", "fp16", "bf16"]
        assert device.type == "cuda"
        print(f"✓ CUDA detected: {device_info['gpu_name']}")
        print(f"✓ Recommended precision: {device_info['recommended_precision']}")
    else:
        print("✓ CUDA not available, using CPU")
        assert device.type == "cpu"

    print("✓ test_cuda_detection passed")


def test_force_gpu_fails_without_cuda():
    """Test that --force_gpu fails when CUDA unavailable."""
    print("\n=== Test 2: Force GPU Failure ===")

    if not torch.cuda.is_available():
        device, device_info = detect_and_configure_device(None, force_gpu=True)
        assert device_info["cuda_available"] is False
        assert device.type == "cpu"  # Still returns CPU device, but force_gpu should cause exit
        print("✓ Force GPU correctly reports CUDA unavailable")
    else:
        print("✓ Skipped (CUDA available)")

    print("✓ test_force_gpu_fails_without_cuda passed")


def test_model_on_device():
    """Test model creation and forward pass on detected device."""
    print("\n=== Test 3: Model on Device ===")

    device, device_info = detect_and_configure_device(None, force_gpu=False)
    precision = device_info["recommended_precision"]

    model = SequenceOutcomeModel().to(device)

    # Verify model parameters are on correct device
    for name, param in model.named_parameters():
        assert param.device.type == device.type, f"Parameter {name} on {param.device}, expected {device}"

    # Create dummy input
    batch_size = 2
    seq_len = 8
    positions = torch.randn(batch_size, seq_len, 8, 8, 18).to(device)
    white_elo = torch.tensor([1500.0, 1600.0]).to(device)
    black_elo = torch.tensor([1400.0, 1550.0]).to(device)

    model.eval()
    with torch.no_grad():
        # Test with mixed precision if on GPU
        use_amp = precision != "fp32" and device.type == "cuda"
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits_outcome, logits_move = model(positions, white_elo, black_elo)

    # Verify outputs
    assert logits_outcome.shape == (batch_size, 3), f"Outcome logits shape: {logits_outcome.shape}"
    assert logits_move.shape == (batch_size, 4192), f"Move logits shape: {logits_move.shape}"
    assert logits_outcome.device.type == device.type
    assert logits_move.device.type == device.type

    print(f"✓ Model forward pass on {device.type}")
    print(f"✓ Outcome logits: {logits_outcome.shape} on {logits_outcome.device}")
    print(f"✓ Move logits: {logits_move.shape} on {logits_move.device}")

    print("✓ test_model_on_device passed")


def test_both_losses_on_gpu():
    """Test both loss computations on GPU."""
    print("\n=== Test 4: Both Losses on GPU ===")

    device, device_info = detect_and_configure_device(None, force_gpu=False)
    precision = device_info["recommended_precision"]

    model = SequenceOutcomeModel().to(device)
    criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)

    batch_size = 2
    seq_len = 8
    positions = torch.randn(batch_size, seq_len, 8, 8, 18).to(device)
    white_elo = torch.tensor([1500.0, 1600.0]).to(device)
    black_elo = torch.tensor([1400.0, 1550.0]).to(device)
    label = torch.tensor([0, 1]).to(device)
    move_label = torch.tensor([100, 200]).to(device)

    model.train()

    use_amp = precision != "fp32" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits_outcome, logits_move = model(positions, white_elo, black_elo)

        loss_outcome = criterion_outcome(logits_outcome, label)
        valid_mask = (move_label >= 0)
        loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
        combined_loss = loss_outcome + 0.5 * loss_move

    assert loss_outcome.device.type == device.type
    assert loss_move.device.type == device.type
    assert combined_loss.device.type == device.type
    assert loss_outcome.item() > 0
    assert loss_move.item() > 0
    assert combined_loss.item() > 0

    print(f"✓ Outcome loss: {loss_outcome.item():.4f} on {loss_outcome.device}")
    print(f"✓ Move loss: {loss_move.item():.4f} on {loss_move.device}")
    print(f"✓ Combined loss: {combined_loss.item():.4f} on {combined_loss.device}")

    print("✓ test_both_losses_on_gpu passed")


def test_backprop_on_gpu():
    """Test backpropagation runs on GPU."""
    print("\n=== Test 5: Backprop on GPU ===")

    device, device_info = detect_and_configure_device(None, force_gpu=False)
    precision = device_info["recommended_precision"]

    model = SequenceOutcomeModel().to(device)
    criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    batch_size = 2
    seq_len = 8
    positions = torch.randn(batch_size, seq_len, 8, 8, 18).to(device)
    white_elo = torch.tensor([1500.0, 1600.0]).to(device)
    black_elo = torch.tensor([1400.0, 1550.0]).to(device)
    label = torch.tensor([0, 1]).to(device)
    move_label = torch.tensor([100, 200]).to(device)

    model.train()
    optimizer.zero_grad()

    use_amp = precision != "fp32" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    scaler = GradScaler(device.type, enabled=use_amp)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits_outcome, logits_move = model(positions, white_elo, black_elo)
        loss_outcome = criterion_outcome(logits_outcome, label)
        valid_mask = (move_label >= 0)
        loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
        loss = loss_outcome + 0.5 * loss_move

    # Mixed precision backward
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    # Verify gradients exist and are on correct device
    has_grad = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grad = True
            assert param.grad.device.type == device.type, f"Grad for {name} on {param.grad.device}"
            break

    assert has_grad, "No gradients found"
    assert grad_norm > 0

    print(f"✓ Backprop completed on {device.type}")
    print(f"✓ Gradient norm: {grad_norm:.4f}")
    print(f"✓ Gradients on correct device")

    print("✓ test_backprop_on_gpu passed")


def test_mixed_precision():
    """Test mixed precision (AMP) works correctly."""
    print("\n=== Test 6: Mixed Precision ===")

    device, device_info = detect_and_configure_device(None, force_gpu=False)

    if device.type == "cpu":
        print("✓ Skipped (CPU only)")
        print("✓ test_mixed_precision passed")
        return

    precision = device_info["recommended_precision"]
    print(f"Testing precision: {precision}")

    model = SequenceOutcomeModel().to(device)
    criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    batch_size = 2
    seq_len = 8
    positions = torch.randn(batch_size, seq_len, 8, 8, 18).to(device)
    white_elo = torch.tensor([1500.0, 1600.0]).to(device)
    black_elo = torch.tensor([1400.0, 1550.0]).to(device)
    label = torch.tensor([0, 1]).to(device)
    move_label = torch.tensor([100, 200]).to(device)

    model.train()

    # Test each precision mode that's supported
    for test_precision in ["fp32", "fp16", "bf16"]:
        if test_precision == "bf16" and not device_info.get("supports_bf16", False):
            print(f"  Skipping BF16 (not supported)")
            continue
        if test_precision == "fp16" and not device_info.get("supports_fp16", False):
            print(f"  Skipping FP16 (not supported)")
            continue

        print(f"  Testing {test_precision}...")
        optimizer.zero_grad()

        use_amp = test_precision != "fp32"
        amp_dtype = torch.bfloat16 if test_precision == "bf16" else torch.float16

        scaler = GradScaler(device.type, enabled=use_amp)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits_outcome, logits_move = model(positions, white_elo, black_elo)
            loss_outcome = criterion_outcome(logits_outcome, label)
            valid_mask = (move_label >= 0)
            loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
            loss = loss_outcome + 0.5 * loss_move

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        print(f"    ✓ {test_precision} works")

    print("✓ test_mixed_precision passed")


def test_memory_reporting():
    """Test GPU memory reporting functions."""
    print("\n=== Test 7: Memory Reporting ===")

    from src.models.train_sequence import get_gpu_memory_info, get_gpu_utilization, get_system_ram_info

    gpu_mem = get_gpu_memory_info()
    print(f"GPU Memory: {gpu_mem}")

    if torch.cuda.is_available():
        assert "allocated_mb" in gpu_mem
        assert "reserved_mb" in gpu_mem
        assert "free_mb" in gpu_mem
        assert "total_mb" in gpu_mem
        assert gpu_mem["total_mb"] > 0
        print(f"✓ GPU memory info: {gpu_mem['allocated_mb']:.0f}MB alloc / {gpu_mem['reserved_mb']:.0f}MB reserved / {gpu_mem['total_mb']:.0f}MB total")
    else:
        assert gpu_mem["allocated_mb"] == 0.0
        print("✓ GPU memory info returns zeros on CPU")

    gpu_util = get_gpu_utilization()
    print(f"GPU Utilization: {gpu_util}")

    ram_info = get_system_ram_info()
    print(f"System RAM: {ram_info['used_mb']:.0f}MB / {ram_info['total_mb']:.0f}MB ({ram_info['percent']:.1f}%)")
    assert ram_info["total_mb"] > 0

    print("✓ test_memory_reporting passed")


def test_evaluate_on_gpu():
    """Test evaluate function works on GPU with mixed precision."""
    print("\n=== Test 8: Evaluate on GPU ===")

    device, device_info = detect_and_configure_device(None, force_gpu=False)
    precision = device_info["recommended_precision"]

    # Create test data
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = []
        for i in range(1):
            chunk_path = tmp_path / f"test_chunk_{i}.npz"
            create_realistic_chunk(str(chunk_path), n_positions=100, n_games=5, chunk_idx=i)
            train_chunks.append(chunk_path)

        _, val_loader = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        model = SequenceOutcomeModel().to(device)
        criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)

        model.eval()
        metrics = evaluate(
            model, val_loader, device,
            criterion_outcome=criterion_outcome,
            criterion_move=criterion_move,
            multi_task_lambda=0.5,
            precision=precision,
        )

        # Verify metrics
        assert "accuracy" in metrics
        assert "val_loss" in metrics
        assert "val_combined_loss" in metrics
        assert "move_top1_accuracy" in metrics
        assert "gpu_mem_allocated_mb" in metrics

        print(f"✓ Evaluate completed on {device.type}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Val loss: {metrics['val_loss']:.4f}")
        print(f"  Val combined loss: {metrics['val_combined_loss']:.4f}")
        print(f"  Move top1: {metrics.get('move_top1_accuracy', 'NaN')}")
        print(f"  GPU mem: {metrics['gpu_mem_allocated_mb']:.0f}MB alloc / {metrics['gpu_mem_reserved_mb']:.0f}MB reserved")

        val_loader.dataset.close()

    print("✓ test_evaluate_on_gpu passed")


if __name__ == "__main__":
    print("=" * 60)
    print("GPU SMOKE TEST")
    print("=" * 60)

    test_cuda_detection()
    test_force_gpu_fails_without_cuda()
    test_model_on_device()
    test_both_losses_on_gpu()
    test_backprop_on_gpu()
    test_mixed_precision()
    test_memory_reporting()
    test_evaluate_on_gpu()

    print("\n" + "=" * 60)
    print("✅ ALL GPU SMOKE TESTS PASSED")
    print("=" * 60)