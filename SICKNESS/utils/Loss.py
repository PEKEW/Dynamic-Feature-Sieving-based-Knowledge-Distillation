import torch
import itertools
from torch import nn
from typing import List, Tuple, TypeVar, Dict
import torch.nn.functional as F
from utils.Manifold import GaussianManifold
from utils.GaussianUtils import cal_sim_kl

T = TypeVar("T", bound=torch.Tensor)
M = TypeVar("M", bound=GaussianManifold)


class DistributedGatherLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, output_list):
        import torch.distributed as dist

        dist.all_gather(output_list, input)
        return tuple(output_list)

    @staticmethod
    def backward(ctx, *grads):
        grad_input = torch.stack(grads).sum(dim=0)
        return grad_input, None


class BaseLoss(nn.Module):
    def __init__(self, loss_config):
        super(BaseLoss, self).__init__()
        self.loss_config = loss_config

    def forward(self, features: List[T], predictions: T, targets: T) -> Tuple[T, ...]:
        raise NotImplementedError


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = alpha
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.alpha is not None and self.alpha.device != logits.device:
            self.alpha = self.alpha.to(logits.device)

        ce_loss = F.cross_entropy(logits, targets, reduction="none")

        pt = torch.exp(-ce_loss)

        focal_weight = (1 - pt) ** self.gamma

        focal_loss = focal_weight * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class CrossModalAlignmentLoss(BaseLoss):


    def __init__(self, loss_config):
        super().__init__(loss_config)
        self.temperature = getattr(loss_config, "cross_modal_temperature", 0.07)
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self,
        outputs: Dict[str, T],
    ) -> Dict[str, T]:

        manifolds = {
            "video": outputs["video_manifold"],
            "eeg": outputs["eeg_manifold"],
            "motion": outputs["motion_manifold"],
        }
        pair_names = list(itertools.combinations(manifolds.keys(), 2))
        total_loss = torch.tensor(0.0, device=manifolds["video"].mu.device)
        for a, b in pair_names:
            total_loss += self._compute_info_nce_loss(manifolds[a], manifolds[b])
        total_loss /= len(pair_names)
        return {"cross_modal_loss": total_loss}

    def _compute_info_nce_loss(
        self, m1: GaussianManifold, m2: GaussianManifold
    ) -> torch.Tensor:

        mu1 = F.normalize(m1.mu, dim=-1)
        mu2 = F.normalize(m2.mu, dim=-1)
        logits = torch.matmul(mu1, mu2.T) / self.temperature
        batch_size = mu1.shape[0]
        labels = torch.arange(batch_size, device=mu1.device)
        loss_12 = self.criterion(logits, labels)
        loss_21 = self.criterion(logits.T, labels)
        loss = (loss_12 + loss_21) / 2
        return loss


class CovarianceRegularizationLoss(BaseLoss):


    def __init__(self, loss_config):
        super().__init__(loss_config)
        self.min_eigenvalue = getattr(loss_config, "min_eigenvalue", 1e-3)

    def forward(
        self,
        outputs: Dict[str, T],
    ) -> Dict[str, T]:
        ms = (
            outputs["video_manifold"],
            outputs["eeg_manifold"],
            outputs["motion_manifold"],
        )
        total_loss = (
            torch.sum(torch.tensor([self._compute_regularization(m) for m in ms])) / 3.0
        )
        return {"covariance_reg_loss": total_loss}

    def _compute_regularization(self, manifold: GaussianManifold) -> T:
        L = manifold.L
        L_diag = torch.diagonal(L, dim1=-2, dim2=-1)
        approx_variances = L_diag**2
        lower_violation = torch.relu(self.min_eigenvalue - approx_variances)
        lower_penalty = (lower_violation**2).mean()
        return lower_penalty


class SigmaKLRegLoss(BaseLoss):


    def __init__(self, loss_config):
        super().__init__(loss_config)

    def forward(
        self,
        outputs: Dict[str, T],
    ) -> Dict[str, T]:
        manifolds = (
            outputs["video_manifold"],
            outputs["eeg_manifold"],
            outputs["motion_manifold"],
        )


        results = [self._compute_sigma_kl_with_stats(m) for m in manifolds]


        total_loss = sum(r["kl_loss"] for r in results) / 3.0


        avg_trace = sum(r["trace_sigma"] for r in results) / 3.0
        avg_logdet = sum(r["logdet_sigma"] for r in results) / 3.0

        return {
            "sigma_kl_loss": total_loss,
            "trace_sigma": avg_trace,
            "logdet_sigma": avg_logdet,
        }

    def _compute_sigma_kl_with_stats(self, manifold: GaussianManifold) -> Dict[str, T]:

        L = manifold.L
        d = L.shape[-1]
        trace_sigma = torch.sum(L**2, dim=(-1, -2))
        L_diag = torch.diagonal(L, dim1=-2, dim2=-1)
        L_diag = torch.clamp(L_diag, min=1e-6)
        logdet_sigma = 2.0 * torch.sum(torch.log(L_diag), dim=-1)
        kl_loss = 0.5 * (trace_sigma - d - logdet_sigma)

        return {
            "kl_loss": kl_loss.mean(),
            "trace_sigma": trace_sigma.mean().detach(),
            "logdet_sigma": logdet_sigma.mean().detach(),
        }


class PairSampleLoss(BaseLoss):
    def __init__(self, loss_config):
        raise NotImplementedError
        super().__init__(loss_config)


class ConservedManifoldLoss(BaseLoss):
    def __init__(self, loss_config=None):
        super().__init__(loss_config)
        self.loss_weight = (
            getattr(loss_config, "conserved_loss_weight", 0.2) if loss_config else 0.2
        )

        self.t0_teacher_manifold = None
        self.t1_teacher_manifold = None
        self.student_manifold = None
        self.weighted_loss = 0.0

    def clear(self):

        self.t0_teacher_manifold = None
        self.t1_teacher_manifold = None
        self.student_manifold = None
        self.weighted_loss = 0.0

    def register_t0(self, teacher_outputs):

        manifold = teacher_outputs["eeg_manifold"]
        self.t0_teacher_manifold = GaussianManifold(
            mu=manifold.mu.detach().clone(), L=manifold.L.detach().clone()
        )

    def register_t1(self, teacher_outputs, student_outputs):

        teacher_manifold = teacher_outputs["eeg_manifold"]
        student_manifold = student_outputs["eeg_manifold"]

        self.t1_teacher_manifold = GaussianManifold(
            mu=teacher_manifold.mu.detach().clone(),
            L=teacher_manifold.L.detach().clone(),
        )

        self.student_manifold = student_manifold

    def step(self, debug: bool = False):
        if (
            self.t0_teacher_manifold is None
            or self.t1_teacher_manifold is None
            or self.student_manifold is None
        ):
            self.weighted_loss = 0.0
            return

        d_old = cal_sim_kl(self.student_manifold, self.t0_teacher_manifold)
        d_new = cal_sim_kl(self.student_manifold, self.t1_teacher_manifold)
        distance_change = 0.5 * (torch.abs(d_new - d_old)) ** 2
        self.weighted_loss = self.loss_weight * distance_change

        if debug:
            print(
                f"[ConservedLoss] d_old={d_old.item():.6f}, d_new={d_new.item():.6f}, "
                f"change={distance_change.item():.6f}, weighted={self.weighted_loss.item():.6f}"
            )

    def forward(self):
        return self.weighted_loss


class AlphaRegLoss(BaseLoss):
    def __init__(self, loss_config):
        super().__init__(loss_config)
        self.l1_weight = loss_config.alpha_l1_weight
        self.l2_weight = loss_config.alpha_l2_weight
        self.min_alpha_num = loss_config.min_alpha_num

    def forward(
        self,
        alpha: T,
    ) -> Dict[str, T]:

        if alpha.dim() == 2:
            alpha = alpha.squeeze(0)
        l1_loss = torch.abs(alpha).sum().mean()
        l2_loss = (alpha**2).sum().mean()


        threshold = 0.01
        temperature = 0.005
        soft_active_count = torch.sum(
            torch.sigmoid((torch.abs(alpha) - threshold) / temperature)
        )
        preservation_loss = 50.0 * F.relu(self.min_alpha_num - soft_active_count)


        total_loss = (
            self.l1_weight * l1_loss + self.l2_weight * l2_loss + preservation_loss
        )


        with torch.no_grad():
            hard_active_count = torch.sum((torch.abs(alpha) > threshold).float())

        return {
            "alpha_reg_loss": total_loss,
            "alpha_l1_loss": l1_loss,
            "alpha_l2_loss": l2_loss,
            "alpha_sparsity": (torch.abs(alpha) < threshold).float().mean(),
            "alpha_nonzero_count": hard_active_count,
        }


class SupconLoss(BaseLoss):


    def __init__(self, loss_config):
        super().__init__(loss_config)
        self.temperature = getattr(loss_config, "temperature", 0.07)

    def forward(self, outputs: Dict[str, T], labels: T) -> Dict[str, T]:

        video_manifold = outputs["video_manifold"]
        eeg_manifold = outputs["eeg_manifold"]
        motion_manifold = outputs["motion_manifold"]


        z_video = video_manifold.mu
        z_eeg = eeg_manifold.mu
        z_motion = motion_manifold.mu


        z_total = torch.cat([z_video, z_eeg, z_motion], dim=0)


        z_norm = torch.nn.functional.normalize(z_total, dim=-1)


        labels_total = torch.cat([labels, labels, labels], dim=0)


        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():

            world_size = dist.get_world_size()
            rank = dist.get_rank()


            z_norm_list = [torch.zeros_like(z_norm) for _ in range(world_size)]
            z_norm_list = DistributedGatherLayer.apply(z_norm, z_norm_list)
            z_norm_global = torch.cat(z_norm_list, dim=0)


            labels_list = [torch.zeros_like(labels_total) for _ in range(world_size)]
            dist.all_gather(labels_list, labels_total)
            labels_global = torch.cat(labels_list, dim=0)


            z_norm = z_norm_global
            labels_total = labels_global


        sim_matrix = (
            torch.matmul(z_norm, z_norm.T) / self.temperature
        )


        batch_size = z_norm.shape[0]
        labels_equal = labels_total.unsqueeze(0) == labels_total.unsqueeze(
            1
        )
        mask_self = torch.eye(
            batch_size, dtype=torch.bool, device=z_norm.device
        )
        positive_mask = labels_equal & ~mask_self


        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()


        exp_logits = torch.exp(logits) * (~mask_self)
        log_prob = logits - torch.log(
            exp_logits.sum(dim=1, keepdim=True) + 1e-8
        )


        positive_count = positive_mask.sum(dim=1)

        valid_anchors = positive_count > 0

        if valid_anchors.sum() == 0:

            return {
                "supcon_loss": torch.tensor(0.0, device=z_total.device),
                "positive_pairs_count": torch.tensor(0.0, device=z_total.device),
            }


        mean_log_prob = (log_prob * positive_mask).sum(dim=1) / (
            positive_count + 1e-8
        )


        loss = -mean_log_prob[valid_anchors].mean()

        return {
            "supcon_loss": loss,
            "positive_pairs_count": positive_count[valid_anchors].float().mean(),
        }


class TeacherLoss(BaseLoss):


    def __init__(self, loss_config):
        super().__init__(loss_config)

        use_focal = getattr(loss_config, "use_focal_loss", False)

        if (
            hasattr(loss_config, "class_weights")
            and loss_config.class_weights is not None
        ):
            class_weights = torch.tensor(loss_config.class_weights, dtype=torch.float32)
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.2f}x")
                self.class_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma)
            else:
                print(
                    f">>> Using CrossEntropyLoss with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.2f}x")
                self.register_buffer("class_weights_buffer", class_weights)
                self.class_loss_fn = nn.CrossEntropyLoss(
                    weight=self.class_weights_buffer
                )
        else:
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) without class weights"
                )
                self.class_loss_fn = FocalLoss(alpha=None, gamma=focal_gamma)
            else:
                print(">>> Using CrossEntropyLoss with uniform class weights")
                self.class_loss_fn = nn.CrossEntropyLoss()


        self.supcon_loss_fn = SupconLoss(loss_config)
        self.cross_modal_loss_fn = CrossModalAlignmentLoss(loss_config)
        self.sigma_kl_loss_fn = SigmaKLRegLoss(loss_config)
        self.cov_reg_loss_fn = CovarianceRegularizationLoss(loss_config)
        self.alpha_reg_loss_fn = AlphaRegLoss(loss_config)

    def forward(self, outputs: Dict[str, T], labels: T) -> Dict[str, T]:


        class_loss = self.class_loss_fn(outputs["prediction"], labels)

        supcon_losses = self.supcon_loss_fn(outputs, labels)
        supcon_loss = supcon_losses["supcon_loss"]

        cross_modal_losses = self.cross_modal_loss_fn(outputs)
        cross_modal_loss = cross_modal_losses["cross_modal_loss"]

        sigma_kl_losses = self.sigma_kl_loss_fn(outputs)
        sigma_kl_loss = sigma_kl_losses["sigma_kl_loss"]

        cov_reg_losses = self.cov_reg_loss_fn(outputs)
        covariance_reg_loss = cov_reg_losses["covariance_reg_loss"]

        alpha_reg_losses = self.alpha_reg_loss_fn(outputs["alpha"])
        alpha_reg_loss = alpha_reg_losses["alpha_reg_loss"]

        total_loss = (
            class_loss
            + self.loss_config.supcon_weight * supcon_loss
            + self.loss_config.cross_modal_weight * cross_modal_loss
            + self.loss_config.sigma_kl_weight * sigma_kl_loss
            + self.loss_config.covariance_reg_weight * covariance_reg_loss
            + self.loss_config.alpha_reg_weight * alpha_reg_loss
        )

        return {
            "total_loss": total_loss,
            "class_loss": class_loss,
            "supcon_loss": supcon_loss,
            "cross_modal_loss": cross_modal_loss,
            "sigma_kl_loss": sigma_kl_loss,
            "covariance_reg_loss": covariance_reg_loss,
            "alpha_reg_loss": alpha_reg_loss,
            "positive_pairs_count": supcon_losses["positive_pairs_count"],
            "alpha_l1_loss": alpha_reg_losses["alpha_l1_loss"],
            "alpha_l2_loss": alpha_reg_losses["alpha_l2_loss"],
            "alpha_sparsity": alpha_reg_losses["alpha_sparsity"],
            "alpha_nonzero_count": alpha_reg_losses["alpha_nonzero_count"],

            "trace_sigma": sigma_kl_losses["trace_sigma"],
            "logdet_sigma": sigma_kl_losses["logdet_sigma"],
        }


class GaussianKLLoss(BaseLoss):
    def __init__(self, loss_config):
        super().__init__(loss_config)
        self.motion_distillation_weight = loss_config.distillation_motion_weight
        self.video_distillation_weight = loss_config.distillation_video_weight

    def forward(
        self,
        motion_m1: GaussianManifold,
        motion_m2: GaussianManifold,
        video_m1: GaussianManifold,
        video_m2: GaussianManifold,
    ) -> Dict[str, T]:
        motion_kl = cal_sim_kl(motion_m1, motion_m2)
        video_kl = cal_sim_kl(video_m1, video_m2)
        total_kl = (
            self.motion_distillation_weight * motion_kl
            + self.video_distillation_weight * video_kl
        )
        return {
            "total_kl_loss": total_kl,
            "motion_kl_loss": motion_kl,
            "video_kl_loss": video_kl,
        }


class FusionLoss(BaseLoss):
    def __init__(self, loss_config=None):
        super().__init__(loss_config)
        self.mse_loss_fn = nn.MSELoss()

    def forward(self, student_feat: T, teacher_feat: T) -> Dict[str, T]:
        fusion_loss = self.mse_loss_fn(student_feat, teacher_feat)
        return {"fusion_loss": fusion_loss}


class StudentLoss(BaseLoss):
    def __init__(self, loss_config):

        super().__init__(loss_config)
        self.distillation_kl_weight = loss_config.distillation_kl_weight
        self.distillation_fusion_weight = loss_config.distillation_fusion_weight
        self.kl_loss_fn = GaussianKLLoss(loss_config)
        self.fusion_loss_fn = FusionLoss(loss_config)


        use_focal = getattr(loss_config, "use_focal_loss", False)

        if (
            hasattr(loss_config, "class_weights")
            and loss_config.class_weights is not None
        ):
            class_weights = torch.tensor(loss_config.class_weights, dtype=torch.float32)
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.2f}x")
                self.class_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma)
            else:
                print(
                    f">>> Using CrossEntropyLoss with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.2f}x")
                self.register_buffer("class_weights_buffer", class_weights)
                self.class_loss_fn = nn.CrossEntropyLoss(
                    weight=self.class_weights_buffer
                )
        else:
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) without class weights"
                )
                self.class_loss_fn = FocalLoss(alpha=None, gamma=focal_gamma)
            else:
                print(">>> Using CrossEntropyLoss with uniform class weights")
                self.class_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        labels,
        student_outputs: Dict[str, T],
        teacher_outputs: Dict[str, T],
        conserved_loss_obj: "ConservedManifoldLoss" = None,
    ) -> Dict[str, T]:

        student_video_manifold = student_outputs["video_manifold"]
        student_motion_manifold = student_outputs["motion_manifold"]

        distillation_loss = self.kl_loss_fn(
            student_motion_manifold,
            teacher_outputs["motion_manifold"],
            student_video_manifold,
            teacher_outputs["video_manifold"],
        )


        student_fusioned_feat = student_outputs["distill_rep"]
        teacher_fusioned_feat = teacher_outputs["distill_rep"]

        fusion_loss = self.fusion_loss_fn(student_fusioned_feat, teacher_fusioned_feat)
        class_loss = self.class_loss_fn(student_outputs["prediction"], labels)


        total_loss = (
            2 * class_loss
            + self.distillation_kl_weight * distillation_loss["total_kl_loss"]
            + self.distillation_fusion_weight * fusion_loss["fusion_loss"]
        )

        conserved_loss_value = 0.0
        if conserved_loss_obj is not None:
            conserved_loss_value = 0.5 * conserved_loss_obj.forward()
            total_loss = total_loss + conserved_loss_value

        return {
            "total_loss": total_loss,
            "class_loss": class_loss,
            "fusion_loss": fusion_loss["fusion_loss"],
            "distillation_loss": distillation_loss["total_kl_loss"],
            "conserved_loss": conserved_loss_value,
        }


class TeacherKDLoss(BaseLoss):
    def __init__(self, loss_config):
        super().__init__(loss_config)

        use_focal = getattr(loss_config, "use_focal_loss", False)

        if (
            hasattr(loss_config, "class_weights")
            and loss_config.class_weights is not None
        ):
            class_weights = torch.tensor(loss_config.class_weights, dtype=torch.float32)
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.3f}")
                self.class_loss_fn = FocalLoss(alpha=class_weights, gamma=focal_gamma)
            else:
                print(
                    f">>> Using CrossEntropyLoss with class weights: {class_weights.tolist()}"
                )
                print(f"    Positive samples (class 1) weight: {class_weights[1]:.3f}")
                self.class_weights_buffer = class_weights
                self.class_loss_fn = nn.CrossEntropyLoss(
                    weight=self.class_weights_buffer
                )
        else:
            if use_focal:
                focal_gamma = getattr(loss_config, "focal_gamma", 2.0)
                print(
                    f">>> Using Focal Loss (gamma={focal_gamma}) without class weights"
                )
                self.class_loss_fn = FocalLoss(alpha=None, gamma=focal_gamma)
            else:
                print(">>> Using CrossEntropyLoss with uniform class weights")
                self.class_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        outputs: Dict[str, T],
        labels: T,
    ) -> Dict[str, T]:
        class_loss = self.class_loss_fn(outputs["prediction"], labels)
        return {"total_loss": class_loss}
