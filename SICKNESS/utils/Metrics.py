import torch
import numpy as np
from typing import Dict, Optional, Tuple, List
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

class ClassificationMetrics:
    def __init__(self, num_classes: int = 2):

        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.all_predictions = []
        self.all_labels = []
        self.all_probabilities = []

    def update(self, predictions: torch.Tensor, labels: torch.Tensor,
               probabilities: Optional[torch.Tensor] = None):
        if predictions.dim() > 1 and predictions.size(1) > 1:

            predictions = predictions.argmax(dim=1)
        if labels.dim() > 1 and labels.size(1) > 1:
            labels = labels.argmax(dim=1)

        self.all_predictions.extend(predictions.cpu().numpy().tolist())
        self.all_labels.extend(labels.cpu().numpy().tolist())

        if probabilities is not None:
            self.all_probabilities.extend(probabilities.detach().cpu().numpy().tolist())

    def compute(self) -> Dict[str, float]:
        if len(self.all_predictions) == 0:
            return {}

        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)

        metrics = {}

        metrics['accuracy'] = self._accuracy(predictions, labels)

        metrics.update(self._binary_classification_metrics(predictions, labels))


        if self.all_probabilities:
            probabilities = np.array(self.all_probabilities)
            metrics.update(self._probability_based_metrics(probabilities, labels))

        return metrics

    def _accuracy(self, predictions: np.ndarray, labels: np.ndarray) -> float:
        return float(np.mean(predictions == labels))

    def _binary_classification_metrics(self, predictions: np.ndarray,
                                      labels: np.ndarray) -> Dict[str, float]:
        metrics = {}

        cm = confusion_matrix(labels, predictions, labels=[0, 1])

        eps = 1e-7


        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()

            sensitivity = tp / (tp + fn + eps)
            metrics['sensitivity'] = float(sensitivity)
            metrics['recall'] = float(sensitivity)

            specificity = tn / (tn + fp + eps)
            metrics['specificity'] = float(specificity)

            precision = tp / (tp + fp + eps)
            metrics['precision'] = float(precision)

            f1 = 2 * (precision * sensitivity) / (precision + sensitivity + eps)
            metrics['f1_score'] = float(f1)

            metrics['ppv'] = float(precision)
            npv = tn / (tn + fn + eps)
            metrics['npv'] = float(npv)

            mcc_numerator = (tp * tn) - (fp * fn)
            mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + eps)
            mcc = mcc_numerator / mcc_denominator
            metrics['mcc'] = float(mcc)

            balanced_acc = (sensitivity + specificity) / 2
            metrics['balanced_accuracy'] = float(balanced_acc)

            metrics['fpr'] = float(fp / (fp + tn + eps))
            metrics['fnr'] = float(fn / (fn + tp + eps))

        return metrics

    def _probability_based_metrics(self, probabilities: np.ndarray,
                                labels: np.ndarray) -> Dict[str, float]:

        metrics = {}

        max_probs = np.max(probabilities, axis=1)
        metrics['avg_confidence'] = float(np.mean(max_probs))

        eps = 1e-7
        entropy = -np.sum(probabilities * np.log(probabilities + eps), axis=1)
        metrics['avg_entropy'] = float(np.mean(entropy))

        if self.num_classes == 2 and probabilities.shape[1] == 2:
            from sklearn.metrics import roc_auc_score
            try:
                auc = roc_auc_score(labels, probabilities[:, 1])
                metrics['auc'] = float(auc)
            except:
                pass
        return metrics

    def get_confusion_matrix(self) -> np.ndarray:

        if len(self.all_predictions) == 0:
            return np.array([])

        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)

        return confusion_matrix(labels, predictions)

    def get_classification_report(self) -> str:
        if len(self.all_predictions) == 0:
            return ""

        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)

        return classification_report(labels, predictions)


class LossMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.loss_components = {}
        self.batch_count = 0

    def update(self, loss_dict: Dict[str, float]):
        for key, value in loss_dict.items():
            if key not in self.loss_components:
                self.loss_components[key] = []
            self.loss_components[key].append(float(value))
        self.batch_count += 1

    def compute(self) -> Dict[str, float]:
        avg_losses = {}
        for key, values in self.loss_components.items():
            avg_losses[f'avg_{key}'] = float(np.mean(values))
            avg_losses[f'std_{key}'] = float(np.std(values))
            avg_losses[f'min_{key}'] = float(np.min(values))
            avg_losses[f'max_{key}'] = float(np.max(values))

        avg_losses['batch_count'] = self.batch_count

        return avg_losses

    def get_latest(self) -> Dict[str, float]:
        latest_losses = {}
        for key, values in self.loss_components.items():
            if values:
                latest_losses[key] = values[-1]
        return latest_losses


def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    lines = []

    main_metrics = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auc']
    loss_metrics = ['total_loss', 'class_loss', 'supcon_loss', 'cross_modal_loss',
                'sigma_kl_loss', 'covariance_reg_loss', 'alpha_reg_loss']

    main_line = []
    for metric in main_metrics:
        if metric in metrics:
            main_line.append(f"{metric}: {metrics[metric]:.{precision}f}")
        elif f"avg_{metric}" in metrics:
            main_line.append(f"{metric}: {metrics[f'avg_{metric}']:.{precision}f}")

    if main_line:
        lines.append("Classification: " + ", ".join(main_line))

    loss_line = []
    for metric in loss_metrics:
        if metric in metrics:
            loss_line.append(f"{metric}: {metrics[metric]:.{precision}f}")
        elif f"avg_{metric}" in metrics:
            loss_line.append(f"{metric}: {metrics[f'avg_{metric}']:.{precision}f}")

    if loss_line:
        lines.append("Losses: " + ", ".join(loss_line[:4]))
        if len(loss_line) > 4:
            lines.append("        " + ", ".join(loss_line[4:]))

    return "\n".join(lines)