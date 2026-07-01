from typing import Dict, Tuple
import torch


def process_batch(batch_data: Dict, batch_labels: torch.Tensor, device: torch.device) -> Tuple[Dict, torch.Tensor]:

    processed_data = {
        k: (
            torch.stack([vv.to(device) for vv in v], dim=0)
            if isinstance(v, (list, tuple)) and all(isinstance(vv, torch.Tensor) for vv in v)
            else v.to(device) if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in batch_data.items()
    }
    processed_labels = batch_labels.to(device)
    return processed_data, processed_labels