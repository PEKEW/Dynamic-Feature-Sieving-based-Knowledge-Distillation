

import torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, Tuple, TypeVar
from data.dataloader import create_dataloader
from utils.Config import LossConfig
from utils.Loss import BaseLoss, TeacherLoss, StudentLoss
from utils.Metrics import ClassificationMetrics, LossMetrics, format_metrics
from utils.TensorUtils import process_batch

T = TypeVar('T', bound=torch.Tensor)
M = TypeVar('M', bound=torch.nn.Module)


def initialize_device(device: str) -> torch.device:

    if not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device)


def load_checkpoint(model: M, checkpoint_path: str, device: torch.device) -> None:

    print(f"Loading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    state_dict = checkpoint['model_state_dict']
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    print(f"Model loaded from epoch {checkpoint['epoch']}")


def create_test_dataloader(
    data_path: str,
    batch_size: int,
    num_workers: int = 8
) -> torch.utils.data.DataLoader:

    return create_dataloader(
        hdf5_file=data_path,
        split='test',
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
    )


def save_test_results(
    test_metrics: Dict[str, Any],
    all_predictions: list,
    all_labels: list,
    all_probabilities: list,
    results_dir: Path,
    classification_metrics: ClassificationMetrics
) -> None:

    import json

    results_dir.mkdir(parents=True, exist_ok=True)


    metrics_file = results_dir / 'test_metrics.json'
    metrics_to_save = {}
    for k, v in test_metrics.items():
        if isinstance(v, np.ndarray):
            metrics_to_save[k] = v.tolist()
        elif isinstance(v, (int, float, str, bool, list, dict)):
            metrics_to_save[k] = v
        else:
            metrics_to_save[k] = str(v)

    with open(metrics_file, 'w') as f:
        json.dump(metrics_to_save, f, indent=4)

    print(f"\nTest metrics saved to {metrics_file}")


    predictions_file = results_dir / 'predictions.npz'
    np.savez(
        predictions_file,
        predictions=np.array(all_predictions),
        labels=np.array(all_labels),
        probabilities=np.array(all_probabilities)
    )
    print(f"Predictions saved to {predictions_file}")


    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        confusion_matrix = test_metrics['confusion_matrix']


        fig, axes = plt.subplots(2, 2, figsize=(15, 12))


        sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                   ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted Label')
        axes[0, 0].set_ylabel('True Label')


        max_probs = np.max(all_probabilities, axis=1)
        axes[0, 1].hist(max_probs, bins=50, edgecolor='black')
        axes[0, 1].set_title('Prediction Confidence Distribution')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')


        unique_labels, label_counts = np.unique(all_labels, return_counts=True)
        unique_preds, pred_counts = np.unique(all_predictions, return_counts=True)

        x = np.arange(len(unique_labels))
        width = 0.35

        axes[1, 0].bar(x - width/2, label_counts, width, label='True Labels')
        axes[1, 0].bar(x + width/2, pred_counts, width, label='Predictions')
        axes[1, 0].set_title('Class Distribution')
        axes[1, 0].set_xlabel('Class')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(unique_labels)
        axes[1, 0].legend()


        main_metrics = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score']
        metric_values = []
        metric_names = []

        for metric in main_metrics:
            key = f'test_{metric}'
            if key in test_metrics:
                metric_values.append(test_metrics[key])
                metric_names.append(metric.replace('_', ' ').title())

        if metric_values:
            axes[1, 1].bar(metric_names, metric_values)
            axes[1, 1].set_title('Classification Metrics')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_ylim([0, 1])
            axes[1, 1].grid(axis='y', alpha=0.3)


            for i, v in enumerate(metric_values):
                axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center')

        plt.tight_layout()


        plot_file = results_dir / 'test_results_visualization.png'
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Visualization saved to {plot_file}")

    except ImportError:
        print("Matplotlib not available, skipping visualization")


def compute_loss(losses: Dict[str, T]) -> T:

    if isinstance(losses, dict):
        if 'total_loss' in losses:
            return losses['total_loss']
        else:
            return sum(losses.values())
    else:
        raise ValueError("Unsupported loss type returned by criterion")


@torch.no_grad()
def test_model(
    model: M,
    criterion: BaseLoss,
    data_path: str,
    batch_size: int = 32,
    device: str = 'cuda',
    num_classes: int = 2,
    save_results: bool = True,
    results_dir: str = './test_results',
    checkpoint_path: str = None,
    model_name: str = 'Model'
) -> Dict[str, Any]:


    device = initialize_device(device)
    model = model.to(device)
    criterion = criterion.to(device)


    if checkpoint_path:
        load_checkpoint(model, checkpoint_path, device)


    test_loader = create_test_dataloader(data_path, batch_size)


    classification_metrics = ClassificationMetrics(num_classes=num_classes)
    loss_metrics = LossMetrics()

    model.eval()
    total_loss = 0.0
    num_batches = 0

    all_predictions = []
    all_labels = []
    all_probabilities = []

    print(f"Starting {model_name} evaluation...")

    for batch_idx, (batch_data, batch_labels) in enumerate(test_loader):
        batch_data, batch_labels = process_batch(batch_data, batch_labels, device)


        outputs = model(batch_data)
        losses = criterion(outputs, batch_labels)
        loss = compute_loss(losses)

        total_loss += loss.item()
        num_batches += 1


        loss_metrics.update(losses)


        if 'logits' in outputs:
            logits = outputs['logits']
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)


            classification_metrics.update(predictions, batch_labels, probabilities)


            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())


        if (batch_idx + 1) % 10 == 0:
            print(f"  Processed {batch_idx + 1}/{len(test_loader)} batches")

        del outputs, losses, loss


    test_metrics = {}
    test_metrics['avg_loss'] = total_loss / num_batches if num_batches > 0 else 0.0


    class_metrics = classification_metrics.compute()
    test_metrics.update(class_metrics)


    loss_stats = loss_metrics.compute()
    test_metrics.update(loss_stats)


    confusion_matrix = classification_metrics.get_confusion_matrix()
    test_metrics['confusion_matrix'] = confusion_matrix


    print("\n" + "="*80)
    print(f"{model_name} Test Results:")
    print("="*80)
    print(format_metrics(test_metrics))


    print("\nConfusion Matrix:")
    print(confusion_matrix)


    print("\nClassification Report:")
    print(classification_metrics.get_classification_report())


    if save_results:
        save_test_results(
            test_metrics, all_predictions, all_labels, all_probabilities,
            Path(results_dir), classification_metrics
        )

    return test_metrics
