from utils.Config import NetworkConfig, LossConfig
from utils.Loss import TeacherLoss, StudentLoss, TeacherKDLoss
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os
from pathlib import Path
from typing import Dict, Any
from models.Teacher import TeacherModel
from models.Student import StudentModel

from utils.TrainUtils import (
    set_seed,
    setup_training_environment,
    log_epoch_metrics,
    save_checkpoint,
    finalize_training,
    create_dataloaders,
    create_teacher_dataloaders,
    save_dual_metric_models,
    teacher_validate,
    student_validate,
    train_one_epoch,
    train_one_kd_epoch
)
from utils.TestUtils import (
    initialize_device,
    load_checkpoint,
    test_model as _test_model
)


def train_teacher(
    config: NetworkConfig,
    data_path: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str = 'cuda',
    save_dir: str = './teacher_model',
    visualize_interval: int = 5,
    enable_visualization: bool = True,
    enable_tensorboard: bool = True,
    experiment_name: str = None,
    num_classes: int = 2,
    validate_every: int = 1,
    save_best_only: bool = True,
    early_stopping_patience: int = 20,
    distributed: bool = False,
    class_weights: tuple = (1.0, 3.3),
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    seed: int = 42,
    deterministic: bool = True
):


    local_rank = 0
    world_size = 1
    if distributed:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')

    set_seed(seed, deterministic=deterministic, rank=local_rank)

    loss_cfg = LossConfig(
        class_weights=class_weights,
        use_focal_loss=use_focal_loss,
        focal_gamma=focal_gamma
    )
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if distributed:
        if local_rank == 0:
            print(f">>> Distributed training on {world_size} GPUs")
            print(f">>> Total batch size: {batch_size * world_size}")
            print(f">>> Model checkpoints will be saved to: {save_dir}")
    else:
        device = initialize_device(device)
        if local_rank == 0 or not distributed:
            print(f">>> Model checkpoints will be saved to: {save_dir}")

    if local_rank == 0 or not distributed:
        print(f">>> Using device: {device}")

    model = TeacherModel(config).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if local_rank == 0:
            print(f">>> Model wrapped with DDP (find_unused_parameters=True)")

    if local_rank == 0 or not distributed:
        print(f">>> TeacherModel Architecture: {model}")

    training_params = {
        'epochs': epochs,
        'batch_size': batch_size,
        'total_batch_size': batch_size * world_size,
        'learning_rate': lr,
        'num_classes': num_classes,
        'device': str(device),
        'distributed': distributed,
        'world_size': world_size
    }

    logger, f1_tracker, auc_tracker = None, None, None
    if local_rank == 0 or not distributed:
        logger, f1_tracker, auc_tracker = setup_training_environment(
            save_dir=save_dir,
            experiment_name=experiment_name or 'teacher_training',
            config=config,
            loss_cfg=loss_cfg,
            training_params=training_params,
            enable_tensorboard=enable_tensorboard,
            early_stopping_patience=early_stopping_patience,
            num_classes=num_classes,
            data_path=data_path
        )

    train_loader, val_loader = create_teacher_dataloaders(data_path, batch_size, distributed=distributed)
    criterion = TeacherLoss(loss_config=loss_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_metrics = {}
    for epoch in range(epochs):
        if distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch+1,
            sample_rate=0.1,
            logger=logger if (local_rank == 0 or not distributed) else None,
            num_classes=num_classes,
            distributed=distributed
        )

        val_metrics = {}
        if (epoch + 1) % validate_every == 0:
            val_metrics = teacher_validate(model, val_loader, criterion, num_classes=num_classes, distributed=distributed)

            if local_rank == 0 or not distributed:
                current_f1 = val_metrics.get('f1_score', 0.0)
                current_auc = val_metrics.get('auc', 0.0)
                is_best_f1, should_stop_f1 = f1_tracker.update(current_f1, epoch + 1)
                is_best_auc, should_stop_auc = auc_tracker.update(current_auc, epoch + 1)

                model_to_save = model.module if distributed else model

                best_metrics = save_dual_metric_models(
                    model_to_save, save_dir, epoch + 1, current_f1, current_auc,
                    is_best_f1, is_best_auc,
                    optimizer, scheduler, train_metrics, val_metrics, config,
                    save_best_only, model_type='teacher'
                )

                if should_stop_f1 and should_stop_auc:
                    print(f"    >>> Early stopping triggered at epoch {epoch + 1}")
                    print(f"    >>> Both metrics (F1, AUC) stopped improving")
                    break

        if local_rank == 0 or not distributed:
            log_epoch_metrics(
                epoch + 1, epochs, train_metrics, val_metrics,
                optimizer.param_groups[0]['lr'],
                logger, model, num_classes
            )
        scheduler.step()

        if not save_best_only and (epoch + 1) % 10 == 0:
            if local_rank == 0 or not distributed:
                model_to_save = model.module if distributed else model
                save_checkpoint(
                    save_dir, 'best_teacher_model', epoch + 1, model_to_save, optimizer, scheduler,
                    train_metrics, val_metrics, config,
                    checkpoint_name=f'checkpoint_epoch_{epoch+1}.pt'
                )

    if local_rank == 0 or not distributed:
        finalize_training(best_metrics, f1_tracker, auc_tracker, logger, training_params)

    if distributed:
        dist.destroy_process_group()

    return model


def train_student(
    config: NetworkConfig,
    data_path: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str = 'cuda',
    save_dir: str = './student_model',
    teacher_checkpoint: str = None,
    enable_visualization: bool = True,
    enable_tensorboard: bool = True,
    experiment_name: str = None,
    num_classes: int = 2,
    validate_every: int = 1,
    save_best_only: bool = True,
    early_stopping_patience: int = 20,
    distributed: bool = False,
    class_weights: tuple = (1.0, 2.0),
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    seed: int = 42,
    deterministic: bool = True
):

    local_rank = 0
    world_size = 1
    if distributed:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')

    set_seed(seed, deterministic=deterministic, rank=local_rank)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if distributed:
        if local_rank == 0:
            print(f">>> Distributed training on {world_size} GPUs")
            print(f">>> Total batch size: {batch_size * world_size}")
            print(f">>> Model checkpoints will be saved to: {save_dir}")
    else:
        device = initialize_device(device)
        if local_rank == 0 or not distributed:
            print(f">>> Model checkpoints will be saved to: {save_dir}")

    if local_rank == 0 or not distributed:
        print(f">>> Using device: {device}")

    loss_cfg = LossConfig(
        class_weights=class_weights,
        use_focal_loss=use_focal_loss,
        focal_gamma=focal_gamma
    )

    teacher_model = TeacherModel(config).to(device)
    teacher_checkpoint_path = Path(teacher_checkpoint or save_dir / 'best_teacher_model.pt')
    try:
        load_checkpoint(teacher_model, str(teacher_checkpoint_path), device)
    except FileNotFoundError:
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_checkpoint_path}")
    teacher_model.eval()

    if distributed:
        teacher_model = DDP(teacher_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    student_model = StudentModel(config).to(device)

    student_model.load_teacher_dict(teacher_model.module.state_dict() if distributed else teacher_model.state_dict())

    if distributed:
        student_model = DDP(student_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if local_rank == 0:
            print(f">>> Models wrapped with DDP (find_unused_parameters=True)")

    if local_rank == 0 or not distributed:
        print(f">>> StudentModel Architecture: {student_model}")

    training_params = {
        'epochs': epochs,
        'batch_size': batch_size,
        'total_batch_size': batch_size * world_size,
        'learning_rate': lr,
        'num_classes': num_classes,
        'device': str(device),
        'distributed': distributed,
        'world_size': world_size
    }

    logger, f1_tracker, auc_tracker = None, None, None
    if local_rank == 0 or not distributed:
        logger, f1_tracker, auc_tracker = setup_training_environment(
            save_dir=save_dir,
            experiment_name=experiment_name or 'student_training',
            config=config,
            loss_cfg=loss_cfg,
            training_params=training_params,
            enable_tensorboard=enable_tensorboard,
            early_stopping_patience=early_stopping_patience,
            num_classes=num_classes,
            data_path=data_path
        )

    train_loader, val_loader = create_dataloaders(data_path, batch_size, distributed=distributed)

    from data.dataloader import create_dataloader as create_dl
    if distributed:
        from data.dataloader.hdf5_dataloader import HDF5MultiModalDataset
        from torch.utils.data.distributed import DistributedSampler
        test_dataset = HDF5MultiModalDataset(hdf5_file=data_path, split='test')
        test_sampler = DistributedSampler(test_dataset, shuffle=False, drop_last=False)
        test_loader = create_dl(
            hdf5_file=data_path,
            split='test',
            batch_size=batch_size,
            num_workers=16,
            shuffle=False,
            pin_memory=True,
            sampler=test_sampler
        )
    else:
        test_loader = create_dl(
            hdf5_file=data_path,
            split='test',
            batch_size=batch_size,
            num_workers=16,
            shuffle=False,
            pin_memory=True
        )

    student_criterion = StudentLoss(loss_config=loss_cfg).to(device)
    student_optimizer = torch.optim.AdamW(student_model.parameters(), lr=lr)
    student_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(student_optimizer, T_max=epochs)

    teacher_criterion = TeacherKDLoss(loss_config=loss_cfg).to(device)
    actual_teacher = teacher_model.module if distributed else teacher_model
    teacher_optimizer = torch.optim.AdamW(actual_teacher.kd_parameters(), lr=lr)
    teacher_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(teacher_optimizer, T_max=epochs)

    best_metrics = {}

    actual_student = student_model.module if distributed else student_model

    for epoch in range(epochs):

        if epoch < loss_cfg.kd_warmup_epochs:
            for param in actual_student.video_encoder.parameters():
                param.requires_grad = False
            for param in actual_student.motion_encoder.parameters():
                param.requires_grad = False
            for param in actual_student.classifier.parameters():
                param.requires_grad = False
        else:
            for param in actual_student.parameters():
                param.requires_grad = True

        if distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        student_model.train()
        actual_teacher.distillation()


        train_metrics = train_one_kd_epoch(
            student_model,
            teacher_model,
            train_loader,
            val_loader,
            student_criterion,
            teacher_criterion,
            student_optimizer,
            teacher_optimizer,
            epoch + 1,
            sample_rate=0.1,
            logger=logger if (local_rank == 0 or not distributed) else None,
            num_classes=num_classes,
            distributed=distributed
        )

        test_metrics = {}
        if (epoch + 1) % validate_every == 0:
            student_model.eval()
            teacher_model.eval()
            test_metrics = student_validate(
                student_model, teacher_model, test_loader, student_criterion,
                num_classes=num_classes, distributed=distributed
            )

            if local_rank == 0 or not distributed:
                current_f1 = test_metrics.get('f1_score', 0.0)

                is_best_f1, should_stop_f1 = f1_tracker.update(current_f1, epoch + 1)

                student_to_save = student_model.module if distributed else student_model


                if is_best_f1:
                    best_metrics = {**train_metrics, **test_metrics}
                    if save_best_only:
                        for old_file in save_dir.glob(f'best_f1_score_*_student.pt'):
                            old_file.unlink()
                            print(f"    >>> Deleted old best F1 model: {old_file.name}")

                        f1_value_str = f"{current_f1:.4f}"
                        model_filename = f'best_f1_score_{f1_value_str}_student.pt'

                        save_checkpoint(
                            save_dir, model_filename, epoch + 1, student_to_save,
                            student_optimizer, student_scheduler,
                            train_metrics, test_metrics, config, is_best=True
                        )
                        print(f"    >>> Saved best F1 model on test set: {model_filename} (f1={current_f1:.4f})")

                if should_stop_f1:
                    print(f"    >>> Early stopping triggered at epoch {epoch + 1}")
                    print(f"    >>> F1 score stopped improving on test set")
                    break

        if local_rank == 0 or not distributed:
            log_epoch_metrics(
                epoch + 1, epochs, train_metrics, test_metrics,
                student_optimizer.param_groups[0]['lr'],
                logger, student_model, num_classes
            )

        student_scheduler.step()
        teacher_scheduler.step()

        if not save_best_only and (epoch + 1) % 10 == 0:
            if local_rank == 0 or not distributed:
                student_to_save = student_model.module if distributed else student_model
                save_checkpoint(
                    save_dir, 'best_student_model', epoch + 1, student_to_save, student_optimizer, student_scheduler,
                    train_metrics, test_metrics, config,
                    checkpoint_name=f'checkpoint_epoch_{epoch+1}.pt'
                )

    if local_rank == 0 or not distributed:
        finalize_training(best_metrics, f1_tracker, auc_tracker, logger, training_params)

    if distributed:
        dist.destroy_process_group()

    return student_model


@torch.no_grad()
def test_teacher_model(
    model: TeacherModel,
    data_path: str,
    batch_size: int = 32,
    device: str = 'cuda',
    num_classes: int = 2,
    save_results: bool = True,
    results_dir: str = './test_results',
    checkpoint_path: str = None
) -> Dict[str, Any]:

    loss_cfg = LossConfig()
    criterion = TeacherLoss(loss_config=loss_cfg)

    return _test_model(
        model=model,
        criterion=criterion,
        data_path=data_path,
        batch_size=batch_size,
        device=device,
        num_classes=num_classes,
        save_results=save_results,
        results_dir=results_dir,
        checkpoint_path=checkpoint_path,
        model_name='Teacher Model'
    )


@torch.no_grad()
def test_student_model(
    model: StudentModel,
    data_path: str,
    batch_size: int = 32,
    device: str = 'cuda',
    num_classes: int = 2,
    save_results: bool = True,
    results_dir: str = './test_results',
    checkpoint_path: str = None
) -> Dict[str, Any]:

    loss_cfg = LossConfig()
    criterion = StudentLoss(loss_config=loss_cfg)

    return _test_model(
        model=model,
        criterion=criterion,
        data_path=data_path,
        batch_size=batch_size,
        device=device,
        num_classes=num_classes,
        save_results=save_results,
        results_dir=results_dir,
        checkpoint_path=checkpoint_path,
        model_name='Student Model'
    )
