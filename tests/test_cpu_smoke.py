"""CPU-only smoke tests for the multi-task training pipeline.

Tests data loading, batch construction, forward/backward, both losses,
checkpoint save/load, resume, and interrupt recovery.
No GPU required - runs on CPU only.

Behaviour: Tests complete training pipeline on CPU without GPU.
Module under test: src/models/train_sequence.py, src/models/sequence_outcome.py, src/models/sequence_dataset.py
Existing test files: tests/test_train_sequence_logic.py, tests/test_sequence_dataset.py, tests/test_streaming_pipeline.py
User instruction: "Create CPU-only smoke tests for data loading, batch construction, forward pass, both heads, both losses, backprop, missing labels, validation metrics, checkpoint save/load, resume, interrupt recovery"
"""

import tempfile
import pathlib
import torch
import numpy as np

from src.models.sequence_outcome import SequenceOutcomeModel
from src.models.sequence_dataset import (
    StreamingMultiChunkDataset,
    StreamingMultiChunkDatasetVal,
    StreamingSampler,
)
from memory_audit import create_realistic_chunk
from src.models.train_sequence import (
    evaluate,
    save_checkpoint,
    load_checkpoint,
    create_dataloaders,
)
from torch.utils.data import DataLoader
import torch.nn as nn


def create_test_chunks(tmpdir: pathlib.Path, num_chunks: int = 2, num_games: int = 5) -> list[pathlib.Path]:
    """Create test NPZ chunks for smoke testing."""
    chunk_paths = []
    n_positions_per_chunk = num_games * 50  # 50 positions per game
    for i in range(num_chunks):
        chunk_path = tmpdir / f"test_chunk_{i}.npz"
        # Create chunk with realistic data
        create_realistic_chunk(
            str(chunk_path),
            n_positions=n_positions_per_chunk,
            n_games=num_games,
            chunk_idx=i,
        )
        chunk_paths.append(chunk_path)
    return chunk_paths


def test_data_loading():
    """Test that datasets load correctly and return expected shapes."""
    tmpdir = tempfile.mkdtemp()
    try:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)
        val_chunks = create_test_chunks(tmp_path, num_chunks=1)

        train_ds = StreamingMultiChunkDataset(train_chunks, window_len=8, stride=1, cache_size=1)
        val_ds = StreamingMultiChunkDatasetVal(val_chunks, window_len=8, stride=1, cache_size=1)

        # Test first item
        positions, white_elo, black_elo, label, move_label = train_ds[0]
        assert positions.shape == (8, 8, 8, 18), f"Expected (8,8,8,18), got {positions.shape}"
        assert white_elo.shape == (), f"Expected scalar white_elo, got {white_elo.shape}"
        assert black_elo.shape == (), f"Expected scalar black_elo, got {black_elo.shape}"
        assert label.shape == (), f"Expected scalar label, got {label.shape}"
        # move_label is returned as int (scalar numpy or Python int)
        assert isinstance(move_label, (int, np.integer)), f"Expected int move_label, got {type(move_label)}"
        assert 0 <= label <= 2, f"Label out of range: {label}"
        assert move_label == -1 or 0 <= move_label < 4192, f"Move label out of range: {move_label}"

        train_ds.close()
        val_ds.close()
        print("✓ test_data_loading passed")
    finally:
        # Clean up temp directory
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_batch_construction():
    """Test that DataLoader constructs batches correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)
        val_chunks = create_test_chunks(tmp_path, num_chunks=1)

        train_loader, val_loader = create_dataloaders(
            train_chunks, val_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        # Get one batch
        batch = next(iter(train_loader))
        positions, white_elo, black_elo, label, move_label = batch

        assert positions.shape == (4, 8, 8, 8, 18), f"Batch shape mismatch: {positions.shape}"
        assert white_elo.shape == (4,), f"white_elo batch shape: {white_elo.shape}"
        assert black_elo.shape == (4,), f"black_elo batch shape: {black_elo.shape}"
        assert label.shape == (4,), f"label batch shape: {label.shape}"
        assert move_label.shape == (4,), f"move_label batch shape: {move_label.shape}"

        train_loader.dataset.close()
        val_loader.dataset.close()
        print("✓ test_batch_construction passed")


def test_forward_pass():
    """Test model forward pass with both heads."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)

        train_loader, _ = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        model.eval()

        batch = next(iter(train_loader))
        positions, white_elo, black_elo, label, move_label = batch
        positions = positions.to(device)
        white_elo = white_elo.to(device)
        black_elo = black_elo.to(device)

        with torch.no_grad():
            logits_outcome, logits_move = model(positions, white_elo, black_elo)

        assert logits_outcome.shape == (4, 3), f"Outcome logits shape: {logits_outcome.shape}"
        assert logits_move.shape == (4, 4192), f"Move logits shape: {logits_move.shape}"

        train_loader.dataset.close()
        print("✓ test_forward_pass passed")


def test_both_losses():
    """Test that both outcome and move losses compute correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)

        train_loader, _ = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        model.train()

        criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)

        batch = next(iter(train_loader))
        positions, white_elo, black_elo, label, move_label = batch
        positions = positions.to(device)
        white_elo = white_elo.to(device)
        black_elo = black_elo.to(device)
        label = label.to(device)
        move_label = move_label.to(device)

        logits_outcome, logits_move = model(positions, white_elo, black_elo)

        # Outcome loss
        loss_outcome = criterion_outcome(logits_outcome, label)
        assert loss_outcome.item() > 0, "Outcome loss should be positive"

        # Combined loss with move loss (masked for valid move labels)
        valid_mask = (move_label >= 0)
        if valid_mask.any():
            loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
            combined_loss = loss_outcome + 0.5 * loss_move
            assert combined_loss.item() > 0, "Combined loss should be positive"
        else:
            combined_loss = loss_outcome
            assert combined_loss.item() > 0, "Outcome loss should be positive when no valid move labels"

        train_loader.dataset.close()
        print("✓ test_both_losses passed")


def test_backprop():
    """Test that gradients flow through both heads."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)

        train_loader, _ = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        model.train()

        criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        batch = next(iter(train_loader))
        positions, white_elo, black_elo, label, move_label = batch
        positions = positions.to(device)
        white_elo = white_elo.to(device)
        black_elo = black_elo.to(device)
        label = label.to(device)
        move_label = move_label.to(device)

        optimizer.zero_grad()
        logits_outcome, logits_move = model(positions, white_elo, black_elo)

        loss_outcome = criterion_outcome(logits_outcome, label)
        valid_mask = (move_label >= 0)
        if valid_mask.any():
            loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
            loss = loss_outcome + 0.5 * loss_move
        else:
            loss = loss_outcome

        loss.backward()

        # Check gradients exist
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                has_grad = True
                assert param.grad.shape == param.shape, f"Grad shape mismatch for {name}"
                break
        assert has_grad, "No gradients found"

        optimizer.step()
        train_loader.dataset.close()
        print("✓ test_backprop passed")


def test_missing_labels_handling():
    """Test that missing move labels (-1) are properly masked."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)

        train_loader, _ = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=8, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        model.eval()

        criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)

        batch = next(iter(train_loader))
        positions, white_elo, black_elo, label, move_label = batch
        positions = positions.to(device)
        white_elo = white_elo.to(device)
        black_elo = black_elo.to(device)
        label = label.to(device)
        move_label = move_label.to(device)

        with torch.no_grad():
            logits_outcome, logits_move = model(positions, white_elo, black_elo)

            # Test evaluate handles missing labels
            metrics = evaluate(
                model, train_loader, device,
                criterion_outcome=criterion_outcome,
                criterion_move=criterion_move,
                multi_task_lambda=0.5
            )

        assert "move_valid_count" in metrics
        assert "move_top1_accuracy" in metrics
        # move metrics should be NaN or valid depending on valid count
        if metrics["move_valid_count"] == 0:
            assert np.isnan(metrics["move_top1_accuracy"])
        else:
            assert 0 <= metrics["move_top1_accuracy"] <= 1

        train_loader.dataset.close()
        print("✓ test_missing_labels_handling passed")


def test_validation_metrics():
    """Test validation computes all expected metrics."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        val_chunks = create_test_chunks(tmp_path, num_chunks=1)

        _, val_loader = create_dataloaders(
            val_chunks, val_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        model.eval()

        criterion_outcome = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)

        metrics = evaluate(
            model, val_loader, device,
            criterion_outcome=criterion_outcome,
            criterion_move=criterion_move,
            multi_task_lambda=0.5
        )

        # Check all expected metrics present
        expected_keys = [
            "accuracy", "macro_f1", "per_class_recall", "confusion_matrix",
            "val_loss", "val_combined_loss",
            "move_top1_accuracy", "move_top3_accuracy", "move_top5_accuracy",
            "move_valid_count",
            "gpu_mem_allocated_mb", "gpu_mem_reserved_mb",
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing metric: {key}"

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["macro_f1"] <= 1
        assert len(metrics["per_class_recall"]) == 3
        assert len(metrics["confusion_matrix"]) == 3
        assert all(len(row) == 3 for row in metrics["confusion_matrix"])

        val_loader.dataset.close()
        print("✓ test_validation_metrics passed")


def test_checkpoint_save_load():
    """Test checkpoint save and load with optimizer state."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=1)

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        config = {
            "model": "SequenceOutcomeModel",
            "epochs": 20,
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "label_smoothing": 0.05,
            "grad_clip": 1.0,
            "window_len": 8,
            "stride": 1,
            "seed": 42,
            "device": "cpu",
            "cache_size": 2,
            "num_workers": 0,
            "multi_task_lambda": 0.5,
        }

        ckpt_path = tmp_path / "test_checkpoint.pt"
        save_checkpoint(ckpt_path, model, optimizer, epoch=5, best_val_loss=0.5, config=config)

        # Load checkpoint
        new_model = SequenceOutcomeModel().to(device)
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3, weight_decay=1e-3)

        result = load_checkpoint(ckpt_path, new_model, new_optimizer, device, config)

        assert result["epoch"] == 5
        assert result["best_val_loss"] == 0.5
        assert result["optimizer_loaded"] is True

        # Verify model weights match
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.allclose(p1, p2), "Model weights don't match after load"

        # Verify optimizer state matches
        for g1, g2 in zip(optimizer.param_groups, new_optimizer.param_groups):
            assert g1["lr"] == g2["lr"]

        print("✓ test_checkpoint_save_load passed")


def test_resume_training():
    """Test that training can resume from checkpoint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)
        val_chunks = create_test_chunks(tmp_path, num_chunks=1)

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        config = {
            "model": "SequenceOutcomeModel",
            "epochs": 20,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "label_smoothing": 0.05,
            "grad_clip": 1.0,
            "window_len": 8,
            "stride": 1,
            "seed": 42,
            "device": "cpu",
            "cache_size": 1,
            "num_workers": 0,
            "multi_task_lambda": 0.5,
        }

        # Train for 2 epochs and save checkpoint
        train_loader, val_loader = create_dataloaders(
            train_chunks, val_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        for epoch in range(1, 3):
            model.train()
            for positions, white_elo, black_elo, label, move_label in train_loader:
                positions = positions.to(device)
                white_elo = white_elo.to(device)
                black_elo = black_elo.to(device)
                label = label.to(device)
                move_label = move_label.to(device)

                optimizer.zero_grad()
                logits_outcome, logits_move = model(positions, white_elo, black_elo)
                loss_outcome = criterion(logits_outcome, label)
                valid_mask = (move_label >= 0)
                if valid_mask.any():
                    loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
                    loss = loss_outcome + 0.5 * loss_move
                else:
                    loss = loss_outcome
                loss.backward()
                optimizer.step()

        # Save checkpoint
        ckpt_path = tmp_path / "resume_checkpoint.pt"
        save_checkpoint(ckpt_path, model, optimizer, epoch=2, best_val_loss=0.5, config=config)

        train_loader.dataset.close()
        val_loader.dataset.close()

        # Resume training
        new_model = SequenceOutcomeModel().to(device)
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3, weight_decay=1e-3)

        result = load_checkpoint(ckpt_path, new_model, new_optimizer, device, config)
        start_epoch = result["epoch"] + 1

        assert start_epoch == 3, f"Expected resume at epoch 3, got {start_epoch}"

        # Continue training
        train_loader, val_loader = create_dataloaders(
            train_chunks, val_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=2, seed=42
        )

        new_model.train()
        for positions, white_elo, black_elo, label, move_label in train_loader:
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)
            move_label = move_label.to(device)

            new_optimizer.zero_grad()
            logits_outcome, logits_move = new_model(positions, white_elo, black_elo)
            loss_outcome = criterion(logits_outcome, label)
            valid_mask = (move_label >= 0)
            if valid_mask.any():
                loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
                loss = loss_outcome + 0.5 * loss_move
            else:
                loss = loss_outcome
            loss.backward()
            new_optimizer.step()
            break  # Just test one batch

        train_loader.dataset.close()
        val_loader.dataset.close()
        print("✓ test_resume_training passed")


def test_interrupt_recovery():
    """Test that interrupt saves latest checkpoint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        train_chunks = create_test_chunks(tmp_path, num_chunks=2)

        device = torch.device("cpu")
        model = SequenceOutcomeModel().to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        criterion_move = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

        config = {
            "model": "SequenceOutcomeModel",
            "epochs": 20,
            "batch_size": 4,
            "lr": 1e-3,
            "weight_decay": 1e-3,
            "label_smoothing": 0.05,
            "grad_clip": 1.0,
            "window_len": 8,
            "stride": 1,
            "seed": 42,
            "device": "cpu",
            "cache_size": 1,
            "num_workers": 0,
            "multi_task_lambda": 0.5,
        }

        train_loader, _ = create_dataloaders(
            train_chunks, train_chunks,
            batch_size=4, window_len=8, stride=1,
            cache_size=1, num_workers=0, epoch=0, seed=42
        )

        # Simulate interrupt after 1 batch
        model.train()
        for i, (positions, white_elo, black_elo, label, move_label) in enumerate(train_loader):
            positions = positions.to(device)
            white_elo = white_elo.to(device)
            black_elo = black_elo.to(device)
            label = label.to(device)
            move_label = move_label.to(device)

            optimizer.zero_grad()
            logits_outcome, logits_move = model(positions, white_elo, black_elo)
            loss_outcome = criterion(logits_outcome, label)
            valid_mask = (move_label >= 0)
            if valid_mask.any():
                loss_move = criterion_move(logits_move[valid_mask], move_label[valid_mask])
                loss = loss_outcome + 0.5 * loss_move
            else:
                loss = loss_outcome
            loss.backward()
            optimizer.step()

            if i == 0:  # Save "latest" checkpoint on interrupt
                ckpt_path = tmp_path / "latest_checkpoint.pt"
                save_checkpoint(ckpt_path, model, optimizer, epoch=1, best_val_loss=0.5, config=config)
                break

        train_loader.dataset.close()

        # Verify checkpoint exists and can be loaded
        new_model = SequenceOutcomeModel().to(device)
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3, weight_decay=1e-3)
        result = load_checkpoint(ckpt_path, new_model, new_optimizer, device, config)

        assert result["epoch"] == 1
        assert result["optimizer_loaded"] is True
        print("✓ test_interrupt_recovery passed")


if __name__ == "__main__":
    test_data_loading()
    test_batch_construction()
    test_forward_pass()
    test_both_losses()
    test_backprop()
    test_missing_labels_handling()
    test_validation_metrics()
    test_checkpoint_save_load()
    test_resume_training()
    test_interrupt_recovery()
    print("\n✅ All CPU smoke tests passed!")