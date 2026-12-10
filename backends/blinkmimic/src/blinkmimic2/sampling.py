"""Fixed-shape samplers for graph capture, including single-clip libraries."""
import torch


def gumbel_top(weights, slots):
    key = torch.where(weights > 0, torch.log(weights.clamp(min=1e-30))
                      - torch.log(-torch.log(torch.rand_like(weights).clamp(min=1e-20))), -torch.inf)
    values, ids = torch.topk(key, min(slots, weights.numel()))
    pad = slots - ids.numel()
    return torch.nn.functional.pad(ids, (0, pad)), torch.nn.functional.pad(values.isfinite(), (0, pad))


def horizon_indices(frames, clip_id, clip_end, horizon, batch):
    """Select valid candidates cyclically. Index len(frames) selects a clean reference reset."""
    valid = frames + horizon <= clip_end[clip_id[frames]]
    order = torch.argsort((~valid).to(torch.uint8), stable=True)
    count = valid.sum()
    idx = order[torch.arange(batch, device=frames.device) % count.clamp(min=1)]
    return torch.where(count > 0, idx, len(frames))
