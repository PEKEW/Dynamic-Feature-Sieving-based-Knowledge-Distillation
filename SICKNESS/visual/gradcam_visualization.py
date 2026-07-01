

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
from PIL import Image
from matplotlib import cm


class GradCAM:


    def __init__(self, model: nn.Module, target_layer: nn.Module):

        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None


        self._register_hooks()

    def _register_hooks(self):


        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(
        self,
        input_dict: Dict[str, torch.Tensor],
        target_class: Optional[int] = None
    ) -> np.ndarray:

        self.model.eval()


        outputs = self.model(input_dict)
        prediction = outputs['prediction']


        if target_class is None:
            target_class = prediction.argmax(dim=1)


        self.model.zero_grad()


        one_hot = torch.zeros_like(prediction)
        one_hot[0, target_class] = 1


        prediction.backward(gradient=one_hot, retain_graph=True)


        gradients = self.gradients
        activations = self.activations


        weights = gradients.mean(dim=(3, 4), keepdim=True)


        cam = (weights * activations).sum(dim=1)


        cam = F.relu(cam)


        cam = cam.squeeze(0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


class GradCAMPlusPlus(GradCAM):


    def generate_cam(
        self,
        input_dict: Dict[str, torch.Tensor],
        target_class: Optional[int] = None
    ) -> np.ndarray:

        self.model.eval()


        outputs = self.model(input_dict)
        prediction = outputs['prediction']


        if target_class is None:
            target_class = prediction.argmax(dim=1)


        self.model.zero_grad()
        one_hot = torch.zeros_like(prediction)
        one_hot[0, target_class] = 1
        prediction.backward(gradient=one_hot, retain_graph=True)

        gradients = self.gradients
        activations = self.activations


        grad_2 = gradients ** 2
        grad_3 = gradients ** 3


        sum_activations = activations.sum(dim=(3, 4), keepdim=True)


        alpha_num = grad_2
        alpha_denom = 2 * grad_2 + sum_activations * grad_3 + 1e-8
        alpha = alpha_num / alpha_denom


        weights = (alpha * F.relu(gradients)).sum(dim=(3, 4), keepdim=True)


        cam = (weights * activations).sum(dim=1)
        cam = F.relu(cam)


        cam = cam.squeeze(0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def overlay_cam_on_frame(
    frame: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5,
    colormap: str = 'jet'
) -> np.ndarray:


    cam_pil = Image.fromarray(np.uint8(255 * cam))
    cam_resized = np.array(cam_pil.resize((frame.shape[1], frame.shape[0]), Image.BILINEAR)) / 255.0


    cmap = cm.get_cmap(colormap)
    cam_colored = cmap(cam_resized)[:, :, :3]


    if frame.max() > 1:
        frame = frame / 255.0


    overlay = alpha * cam_colored + (1 - alpha) * frame
    overlay = np.clip(overlay, 0, 1)

    return overlay


def visualize_video_gradcam(
    model: nn.Module,
    input_dict: Dict[str, torch.Tensor],
    target_layer: nn.Module,
    save_path: Optional[str] = None,
    num_frames: int = 6,
    use_plus_plus: bool = False
) -> plt.Figure:


    if use_plus_plus:
        gradcam = GradCAMPlusPlus(model, target_layer)
    else:
        gradcam = GradCAM(model, target_layer)


    with torch.enable_grad():
        cam = gradcam.generate_cam(input_dict)


    video = input_dict['video'].squeeze(0).cpu().numpy()
    video = video.transpose(0, 2, 3, 1)


    total_frames = video.shape[0]
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)


    fig, axes = plt.subplots(3, num_frames, figsize=(3 * num_frames, 9))

    for i, frame_idx in enumerate(frame_indices):

        frame = video[frame_idx]
        axes[0, i].imshow(frame)
        axes[0, i].set_title(f'Frame {frame_idx}')
        axes[0, i].axis('off')


        cam_frame = cam[min(frame_idx, cam.shape[0]-1)]
        axes[1, i].imshow(cam_frame, cmap='jet')
        axes[1, i].set_title('Grad-CAM')
        axes[1, i].axis('off')


        overlay = overlay_cam_on_frame(frame, cam_frame)
        axes[2, i].imshow(overlay)
        axes[2, i].set_title('Overlay')
        axes[2, i].axis('off')


    axes[0, 0].set_ylabel('Original', fontsize=12)
    axes[1, 0].set_ylabel('Heatmap', fontsize=12)
    axes[2, 0].set_ylabel('Overlay', fontsize=12)

    plt.suptitle('Grad-CAM Visualization (like DINO attention)', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved Grad-CAM visualization to {save_path}")

    return fig


if __name__ == '__main__':
    print("Grad-CAM Visualization Module")
    print("Usage:")
    print("  from visual.gradcam_visualization import visualize_video_gradcam")
    print("  fig = visualize_video_gradcam(model, input_dict, target_layer)")
