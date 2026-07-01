import torch
import numpy as np
import random
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, TypeVar
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from data.dataloader import create_dataloader
from utils.Config import NetworkConfig, LossConfig
from utils.Loss import BaseLoss
from utils.Metrics import ClassificationMetrics, LossMetrics, format_metrics
from utils.TensorBoardLogger import TensorBoardLogger, MetricTracker
from utils.TensorUtils import process_batch
from torch.func import functional_call
from itertools import cycle

T = TypeVar("T", bound=torch.Tensor)
M = TypeVar("M", bound=torch.nn.Module)


def set_seed(seed: int, deterministic: bool = True, rank: int = 0):
    actual_seed = seed + rank
    random.seed(actual_seed)
    np.random.seed(actual_seed)
    torch.manual_seed(actual_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(actual_seed)
        torch.cuda.manual_seed_all(actual_seed)
    import os

    os.environ["PYTHONHASHSEED"] = str(actual_seed)
    if deterministic:
        if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError as e:
                print(f"Warning: Cannot enable full deterministic mode: {e}")
        except AttributeError:
            pass
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    if rank == 0:
        mode = "deterministic" if deterministic else "non-deterministic"
        print(f">>> Random seed set to {actual_seed} ({mode} mode)")
        if deterministic:
            print("    Note: Deterministic mode may reduce performance")
            print(
                "    Some operations (e.g., max_pool3d) may still be non-deterministic"
            )


def get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def is_main_process():
    return get_rank() == 0


def setup_training_environment(
    save_dir: Path,
    experiment_name: str,
    config: NetworkConfig,
    loss_cfg: LossConfig,
    training_params: Dict[str, Any],
    enable_tensorboard: bool = True,
    early_stopping_patience: int = 20,
    num_classes: int = 2,
    data_path: str = None,
) -> Tuple[
    Optional[TensorBoardLogger], Optional[MetricTracker], Optional[MetricTracker]
]:
    logger = None
    if enable_tensorboard:
        logger = TensorBoardLogger(
            log_dir=str(save_dir / "runs"),
            experiment_name=experiment_name,
            comment=f"lr_{training_params['learning_rate']}_batch_{training_params['batch_size']}",
        )
        logger.save_config(
            {
                "model_config": config.__dict__
                if hasattr(config, "__dict__")
                else str(config),
                "loss_config": loss_cfg.__dict__
                if hasattr(loss_cfg, "__dict__")
                else str(loss_cfg),
                "training_params": training_params,
            }
        )

    f1_tracker = MetricTracker(
        metric_name="f1_score", mode="max", patience=early_stopping_patience
    )

    auc_tracker = MetricTracker(
        metric_name="auc", mode="max", patience=early_stopping_patience
    )

    print(f">>> Tracking best models by: f1_score (max) and auc (max)")

    return logger, f1_tracker, auc_tracker


def log_epoch_metrics(
    epoch: int,
    epochs: int,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    current_lr: float,
    logger: Optional[TensorBoardLogger],
    model: M = None,
    num_classes: int = 2,
):
    print(f">>> Epoch [{epoch}/{epochs}]")
    print("    Training Metrics:")
    print(f"      {format_metrics(train_metrics)}")

    if val_metrics:
        print("    Validation Metrics:")
        print(f"      {format_metrics(val_metrics)}")

    print(f"    Learning Rate: {current_lr:.6f}")

    if logger:
        logger.log_epoch_summary(epoch, train_metrics, val_metrics)
        logger.log_learning_rate(current_lr, epoch)

        if epoch % 10 == 0 and model is not None:
            logger.log_model_weights(model, epoch)

        if "confusion_matrix" in train_metrics:
            logger.log_confusion_matrix(
                train_metrics["confusion_matrix"],
                class_names=[str(i) for i in range(num_classes)],
                step=epoch,
                phase="train",
            )


def save_checkpoint(
    save_dir: Path,
    model_name: str,
    epoch: int,
    model: M,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    config: NetworkConfig,
    is_best: bool = False,
    checkpoint_name: str = None,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "config": config,
    }

    if is_best:
        checkpoint_path = save_dir / model_name
        torch.save(checkpoint, checkpoint_path)
        print(f"    >>> Saved best model to {checkpoint_path}")
    elif checkpoint_name:
        checkpoint_path = save_dir / checkpoint_name
        torch.save(checkpoint, checkpoint_path)
        print(f"    >>> Saved checkpoint to {checkpoint_path}")


def finalize_training(
    best_metrics: Dict[str, Any],
    f1_tracker: MetricTracker,
    auc_tracker: MetricTracker,
    logger: Optional[TensorBoardLogger],
    training_params: Dict[str, Any],
):
    print("\n" + "=" * 80)
    print("Training Completed!")
    print("=" * 80)

    if best_metrics:
        print("\nBest Model Metrics:")
        print(format_metrics(best_metrics))

    best_f1, best_f1_epoch = f1_tracker.get_best()
    best_auc, best_auc_epoch = auc_tracker.get_best()
    print(f"\nBest F1 score: {best_f1:.4f} at epoch {best_f1_epoch}")
    print(f"Best AUC: {best_auc:.4f} at epoch {best_auc_epoch}")

    if logger:
        if best_metrics:
            logger.log_hparams(
                {
                    "lr": training_params.get("learning_rate"),
                    "batch_size": training_params.get("batch_size"),
                    "epochs": training_params.get("epochs"),
                    "num_classes": training_params.get("num_classes"),
                },
                {
                    "best_f1_score": best_metrics.get("f1_score", 0),
                    "best_auc": best_metrics.get("auc", 0),
                },
            )
        logger.close()


def create_dataloaders(
    data_path: str, batch_size: int, num_workers: int = 16, distributed: bool = False
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:

    if distributed:

        from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset

        train_dataset = HDF5MultiModalDataset(hdf5_file=data_path, split="train")
        val_dataset = HDF5MultiModalDataset(hdf5_file=data_path, split="val")

        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)

        train_loader = create_dataloader(
            hdf5_file=data_path,
            split="train",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
        )
        val_loader = create_dataloader(
            hdf5_file=data_path,
            split="val",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
            sampler=val_sampler,
        )
    else:

        train_loader = create_dataloader(
            hdf5_file=data_path,
            split="train",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=True,
        )
        val_loader = create_dataloader(
            hdf5_file=data_path,
            split="val",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
        )

    return train_loader, val_loader


def create_teacher_dataloaders(
    data_path: str, batch_size: int, num_workers: int = 16, distributed: bool = False
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:

    from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset
    from torch.utils.data import ConcatDataset

    if distributed:

        train_dataset_split = HDF5MultiModalDataset(hdf5_file=data_path, split="train")
        val_dataset_split = HDF5MultiModalDataset(hdf5_file=data_path, split="val")
        test_dataset = HDF5MultiModalDataset(hdf5_file=data_path, split="test")


        train_combined = ConcatDataset([train_dataset_split, val_dataset_split])

        train_sampler = DistributedSampler(train_combined, shuffle=True, drop_last=True)
        val_sampler = DistributedSampler(test_dataset, shuffle=False, drop_last=False)

        train_loader = DataLoader(
            train_combined,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
            sampler=train_sampler,
        )
        val_loader = create_dataloader(
            hdf5_file=data_path,
            split="test",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
            sampler=val_sampler,
        )
    else:

        train_dataset_split = HDF5MultiModalDataset(hdf5_file=data_path, split="train")
        val_dataset_split = HDF5MultiModalDataset(hdf5_file=data_path, split="val")


        train_combined = ConcatDataset([train_dataset_split, val_dataset_split])

        train_loader = DataLoader(
            train_combined,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=True,
        )
        val_loader = create_dataloader(
            hdf5_file=data_path,
            split="test",
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
        )

    return train_loader, val_loader


def save_dual_metric_models(
    model: M,
    save_dir: Path,
    epoch: int,
    current_f1: float,
    current_auc: float,
    is_best_f1: bool,
    is_best_auc: bool,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    config: NetworkConfig,
    save_best_only: bool,
    model_type: str = "teacher",
) -> Dict[str, Any]:

    best_metrics = {}


    if is_best_f1:
        best_metrics = {**train_metrics, **val_metrics}
        if save_best_only:
            for old_file in save_dir.glob(f"best_f1_score_*_{model_type}.pt"):
                old_file.unlink()
                print(f"    >>> Deleted old best F1 model: {old_file.name}")

            f1_value_str = f"{current_f1:.4f}"
            model_filename = f"best_f1_score_{f1_value_str}_{model_type}.pt"

            save_checkpoint(
                save_dir,
                model_filename,
                epoch,
                model,
                optimizer,
                scheduler,
                train_metrics,
                val_metrics,
                config,
                is_best=True,
            )
            print(
                f"    >>> Saved best F1 model: {model_filename} (f1={current_f1:.4f})"
            )


    if is_best_auc:
        best_metrics = {**train_metrics, **val_metrics}
        if save_best_only:
            for old_file in save_dir.glob(f"best_auc_*_{model_type}.pt"):
                old_file.unlink()
                print(f"    >>> Deleted old best AUC model: {old_file.name}")

            auc_value_str = f"{current_auc:.4f}"
            model_filename = f"best_auc_{auc_value_str}_{model_type}.pt"

            save_checkpoint(
                save_dir,
                model_filename,
                epoch,
                model,
                optimizer,
                scheduler,
                train_metrics,
                val_metrics,
                config,
                is_best=True,
            )
            print(
                f"    >>> Saved best AUC model: {model_filename} (auc={current_auc:.4f})"
            )

    return best_metrics


def extract_predictions(outputs: Dict[str, T]) -> Tuple[T, T, T]:

    logits = outputs.get("prediction")
    probabilities = F.softmax(logits, dim=1)
    predictions = torch.argmax(logits, dim=1)
    return logits, probabilities, predictions


def compute_epoch_metrics(
    classification_metrics: ClassificationMetrics,
    loss_metrics: LossMetrics,
    total_loss: float,
    num_batches: int,
) -> Dict[str, Any]:

    metrics = {"avg_loss": total_loss / num_batches if num_batches > 0 else 0.0}
    metrics.update(classification_metrics.compute())
    metrics.update(loss_metrics.compute())
    return metrics


def compute_loss(losses: Dict[str, T]) -> T:

    if isinstance(losses, dict):
        if "total_loss" in losses:
            return losses["total_loss"]
        else:
            return sum(losses.values())
    else:
        raise ValueError("Unsupported loss type returned by criterion")


@torch.no_grad()
def _validate_base(
    model: M,
    dataloader: torch.utils.data.DataLoader,
    criterion: BaseLoss,
    num_classes: int = 2,
    distributed: bool = False,
) -> Dict[str, Any]:

    import torch.distributed as dist

    model.eval()
    total_loss = 0.0
    num_batches = 0
    loss_metrics = LossMetrics()


    all_predictions = []
    all_labels = []
    all_probabilities = []

    for batch_data, batch_labels in dataloader:
        batch_data, batch_labels = process_batch(batch_data, batch_labels, model.device)

        outputs = model(batch_data)
        losses = criterion(outputs, batch_labels)
        loss = compute_loss(losses)

        total_loss += loss.item()
        num_batches += 1
        loss_metrics.update(losses)

        _, probabilities, predictions = extract_predictions(outputs)
        all_predictions.append(predictions)
        all_labels.append(batch_labels)
        all_probabilities.append(probabilities)
        del outputs, losses, loss


    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)


    if distributed and dist.is_initialized():
        world_size = dist.get_world_size()
        device = all_predictions.device


        local_size = torch.tensor([all_predictions.shape[0]], device=device)
        size_list = [
            torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)
        ]
        dist.all_gather(size_list, local_size)
        max_size = max([s.item() for s in size_list])


        def pad_tensor(t, max_len):
            if t.shape[0] < max_len:
                pad_shape = list(t.shape)
                pad_shape[0] = max_len - t.shape[0]
                padding = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
                return torch.cat([t, padding], dim=0)
            return t

        pred_padded = pad_tensor(all_predictions, max_size)
        label_padded = pad_tensor(all_labels, max_size)
        prob_padded = pad_tensor(all_probabilities, max_size)


        pred_gather = [torch.zeros_like(pred_padded) for _ in range(world_size)]
        label_gather = [torch.zeros_like(label_padded) for _ in range(world_size)]
        prob_gather = [torch.zeros_like(prob_padded) for _ in range(world_size)]

        dist.all_gather(pred_gather, pred_padded)
        dist.all_gather(label_gather, label_padded)
        dist.all_gather(prob_gather, prob_padded)


        all_predictions_list = []
        all_labels_list = []
        all_probabilities_list = []
        for i, size in enumerate(size_list):
            size_val = size.item()
            all_predictions_list.append(pred_gather[i][:size_val])
            all_labels_list.append(label_gather[i][:size_val])
            all_probabilities_list.append(prob_gather[i][:size_val])

        all_predictions = torch.cat(all_predictions_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0)
        all_probabilities = torch.cat(all_probabilities_list, dim=0)


        total_loss_tensor = torch.tensor([total_loss], device=device)
        num_batches_tensor = torch.tensor([num_batches], device=device)
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
        total_loss = total_loss_tensor.item()
        num_batches = int(num_batches_tensor.item())


    classification_metrics = ClassificationMetrics(num_classes=num_classes)
    classification_metrics.update(all_predictions, all_labels, all_probabilities)

    return compute_epoch_metrics(
        classification_metrics, loss_metrics, total_loss, num_batches
    )


@torch.no_grad()
def teacher_validate(
    model: M,
    dataloader: torch.utils.data.DataLoader,
    criterion: BaseLoss,
    num_classes: int = 2,
    distributed: bool = False,
) -> Dict[str, Any]:

    return _validate_base(
        model, dataloader, criterion, num_classes, distributed=distributed
    )


@torch.no_grad()
def student_validate(
    student_model: M,
    teacher_model: M,
    dataloader: torch.utils.data.DataLoader,
    criterion: BaseLoss,
    num_classes: int = 2,
    distributed: bool = False,
) -> Dict[str, Any]:

    import torch.distributed as dist

    student_model.eval()
    teacher_model.eval()
    total_loss = 0.0
    num_batches = 0
    loss_metrics = LossMetrics()


    all_predictions = []
    all_labels = []
    all_probabilities = []

    for batch_data, batch_labels in dataloader:
        batch_data, batch_labels = process_batch(
            batch_data, batch_labels, student_model.device
        )


        teacher_outputs = teacher_model(batch_data)
        student_outputs = student_model(batch_data)


        losses = criterion(batch_labels, student_outputs, teacher_outputs)
        loss = compute_loss(losses)

        total_loss += loss.item()
        num_batches += 1
        loss_metrics.update(losses)

        _, probabilities, predictions = extract_predictions(student_outputs)
        all_predictions.append(predictions)
        all_labels.append(batch_labels)
        all_probabilities.append(probabilities)
        del student_outputs, teacher_outputs, losses, loss


    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)


    if distributed and dist.is_initialized():
        world_size = dist.get_world_size()
        local_rank = dist.get_rank()
        device = all_predictions.device


        local_size = torch.tensor([all_predictions.shape[0]], device=device)
        size_list = [
            torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)
        ]
        dist.all_gather(size_list, local_size)
        max_size = max([s.item() for s in size_list])


        def pad_tensor(t, max_len):
            if t.shape[0] < max_len:
                pad_shape = list(t.shape)
                pad_shape[0] = max_len - t.shape[0]
                padding = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
                return torch.cat([t, padding], dim=0)
            return t

        pred_padded = pad_tensor(all_predictions, max_size)
        label_padded = pad_tensor(all_labels, max_size)
        prob_padded = pad_tensor(all_probabilities, max_size)


        pred_gather = [torch.zeros_like(pred_padded) for _ in range(world_size)]
        label_gather = [torch.zeros_like(label_padded) for _ in range(world_size)]
        prob_gather = [torch.zeros_like(prob_padded) for _ in range(world_size)]

        dist.all_gather(pred_gather, pred_padded)
        dist.all_gather(label_gather, label_padded)
        dist.all_gather(prob_gather, prob_padded)


        all_predictions_list = []
        all_labels_list = []
        all_probabilities_list = []
        for i, size in enumerate(size_list):
            size_val = size.item()
            all_predictions_list.append(pred_gather[i][:size_val])
            all_labels_list.append(label_gather[i][:size_val])
            all_probabilities_list.append(prob_gather[i][:size_val])

        all_predictions = torch.cat(all_predictions_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0)
        all_probabilities = torch.cat(all_probabilities_list, dim=0)


        total_loss_tensor = torch.tensor([total_loss], device=device)
        num_batches_tensor = torch.tensor([num_batches], device=device)
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_batches_tensor, op=dist.ReduceOp.SUM)
        total_loss = total_loss_tensor.item()
        num_batches = int(num_batches_tensor.item())


    classification_metrics = ClassificationMetrics(num_classes=num_classes)
    classification_metrics.update(all_predictions, all_labels, all_probabilities)

    return compute_epoch_metrics(
        classification_metrics, loss_metrics, total_loss, num_batches
    )


validate = _validate_base


def train_one_epoch(
    model: M,
    dataloader: torch.utils.data.DataLoader,
    criterion: BaseLoss,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    sample_rate: float = 0.1,
    logger: Optional[TensorBoardLogger] = None,
    num_classes: int = 2,
    distributed: bool = False,
) -> Dict[str, Any]:

    model.train()
    total_loss = 0.0
    num_batches = 0

    classification_metrics = ClassificationMetrics(num_classes=num_classes)
    loss_metrics = LossMetrics()

    import torch.distributed as dist
    from tqdm import tqdm

    should_print = not distributed or (dist.is_initialized() and dist.get_rank() == 0)

    total_batches = len(dataloader)

    if should_print:
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch}",
            total=total_batches,
            bar_format="{l_bar}{bar:30}{r_bar}",
            ncols=120,
        )
    else:
        pbar = dataloader

    for batch_idx, (batch_data, batch_labels) in enumerate(pbar):
        batch_data, batch_labels = process_batch(batch_data, batch_labels, model.device)

        optimizer.zero_grad()
        outputs = model(batch_data)

        losses = criterion(outputs, batch_labels)
        loss = compute_loss(losses)

        loss_metrics.update(losses)

        _, probabilities, predictions = extract_predictions(outputs)
        classification_metrics.update(predictions, batch_labels, probabilities)

        if should_print:
            current_loss = loss.item()
            class_loss = losses.get("class_loss", 0.0)
            supcon_loss = losses.get("supcon_loss", 0.0)

            pbar.set_postfix(
                {
                    "Loss": f"{current_loss:.4f}",
                    "CLS": f"{class_loss:.4f}",
                    "SupCon": f"{supcon_loss:.4f}",
                }
            )

        if logger and batch_idx % 10 == 0:
            logger.log_batch(batch_idx, loss.item(), losses)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

        optimizer.step()
        total_loss += loss.item()
        num_batches += 1

        del outputs, losses, loss

        if (batch_idx + 1) % 5 == 0:
            torch.cuda.empty_cache()

        if (batch_idx + 1) % 20 == 0:
            import gc

            gc.collect()
            torch.cuda.empty_cache()

    if should_print:
        pbar.close()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    metrics = classification_metrics.compute()
    if should_print:
        print(
            f"    >>> Epoch {epoch} completed - Avg Loss: {avg_loss:.4f} | "
            f"Acc: {metrics.get('accuracy', 0):.4f} | F1: {metrics.get('f1_score', 0):.4f}"
        )

    return compute_epoch_metrics(
        classification_metrics, loss_metrics, total_loss, num_batches
    )


def train_one_kd_epoch(
    student_model,
    teacher_model,
    train_loader,
    val_loader,
    student_criterion,
    teacher_criterion,
    student_optimizer,
    teacher_optimizer,
    epoch,
    sample_rate=0.1,
    logger=None,
    num_classes=2,
    distributed=False,
):
    from utils.Loss import ConservedManifoldLoss

    conserved_loss_obj = ConservedManifoldLoss(student_criterion.loss_config)

    actual_student = student_model.module if distributed else student_model
    actual_teacher = teacher_model.module if distributed else teacher_model
    actual_student.train()
    actual_teacher.distillation()

    import torch.distributed as dist
    from tqdm import tqdm

    should_print = not distributed or (dist.is_initialized() and dist.get_rank() == 0)

    val_iter = iter(cycle(val_loader))
    total_loss = 0.0
    num_batches = 0
    classification_metrics = ClassificationMetrics(num_classes=num_classes)
    loss_metrics = LossMetrics()

    total_batches = len(train_loader)

    if should_print:
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}",
            total=total_batches,
            bar_format="{l_bar}{bar:30}{r_bar}",
            ncols=120,
        )
    else:
        pbar = train_loader

    for batch_idx, (batch_data, batch_labels) in enumerate(pbar):
        conserved_loss_obj.clear()
        train_batch_data, train_batch_labels = process_batch(
            batch_data, batch_labels, actual_student.device
        )
        val_data_raw, val_labels_raw = next(val_iter)
        val_batch_data, val_batch_labels = process_batch(
            val_data_raw, val_labels_raw, actual_student.device
        )

        student_optimizer.zero_grad()
        teacher_optimizer.zero_grad()

        teacher_outputs = actual_teacher(train_batch_data)
        student_outputs = actual_student(train_batch_data)

        conserved_loss_obj.register_t0(teacher_outputs)

        student_loss_dict = student_criterion(
            train_batch_labels, student_outputs, teacher_outputs
        )
        distill_loss = student_loss_dict["total_loss"]

        student_params, student_buffers = actual_student.get_param_and_buffer()

        trainable_params = {
            name: param for name, param in student_params.items() if param.requires_grad
        }

        grads_student = torch.autograd.grad(
            distill_loss,
            trainable_params.values(),
            create_graph=True,
            retain_graph=True,
        )

        current_lr = student_optimizer.param_groups[0]["lr"]
        fast_params = student_params.copy()
        for (name, param), grad in zip(trainable_params.items(), grads_student):
            fast_params[name] = param - current_lr * grad

        student_logits_val = functional_call(
            actual_student, (fast_params, student_buffers), (val_batch_data,)
        )

        loss_val_cls_dct = teacher_criterion(student_logits_val, val_batch_labels)
        loss_val_cls = compute_loss(loss_val_cls_dct)
        loss_val_cls.backward()
        torch.nn.utils.clip_grad_norm_([actual_teacher.alpha], max_norm=1.0)
        teacher_optimizer.step()
        alpha_loss = loss_val_cls.item()

        student_optimizer.zero_grad()

        with torch.no_grad():
            teacher_outputs = actual_teacher(train_batch_data)

        student_outputs = actual_student(train_batch_data)

        conserved_loss_obj.register_t1(teacher_outputs, student_outputs)

        conserved_loss_obj.step(debug=(batch_idx == 0 and should_print))

        losses = student_criterion(
            train_batch_labels, student_outputs, teacher_outputs, conserved_loss_obj
        )

        loss = compute_loss(losses)

        loss_metrics.update(losses)
        _, probabilities, predictions = extract_predictions(student_outputs)
        classification_metrics.update(predictions, train_batch_labels, probabilities)

        if should_print:
            student_loss = loss.item()
            kl_loss = losses.get("distillation_loss", 0.0)
            fusion_loss = losses.get("fusion_loss", 0.0)
            conserved_loss_value = losses.get("conserved_loss", 0.0)

            pbar.set_postfix(
                {
                    "T": f"{student_loss:.4f}",
                    "A": f"{alpha_loss:.4f}",
                    "KL": f"{kl_loss:.4f}",
                    "Fus": f"{fusion_loss:.4f}",
                    "Con": f"{conserved_loss_value:.4f}",
                }
            )

        if logger:
            logger.log_batch(batch_idx, loss.item(), losses)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=10.0)
        student_optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        del (
            student_outputs,
            teacher_outputs,
            losses,
            loss,
            distill_loss,
            student_logits_val,
            loss_val_cls,
        )

        if (batch_idx + 1) % 5 == 0:
            torch.cuda.empty_cache()
        if (batch_idx + 1) % 20 == 0:
            import gc

            gc.collect()
            torch.cuda.empty_cache()

    if should_print:
        pbar.close()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    metrics = classification_metrics.compute()
    if should_print:
        print(
            f"    >>> Epoch {epoch} completed - Avg Loss: {avg_loss:.4f} | "
            f"Acc: {metrics.get('accuracy', 0):.4f} | F1: {metrics.get('f1_score', 0):.4f}"
        )

    return compute_epoch_metrics(
        classification_metrics, loss_metrics, total_loss, num_batches
    )
