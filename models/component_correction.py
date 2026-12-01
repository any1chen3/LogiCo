"""Normal component configurations and signed SMD logit correction."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F


def describe(labels, features, roles):
    """Keep an instance raster plus one geometry/appearance row per component."""
    size = labels.shape
    raster = np.full(size, -1, np.int32)
    geometry, classes = [], []
    summary = np.zeros((roles, 4), np.float32)
    for role in np.unique(labels):
        n, ids, stats, centers = cv2.connectedComponentsWithStats(
            (labels == role).astype(np.uint8))
        start = len(classes)
        inside = ids > 0
        raster[inside] = ids[inside] - 1 + start
        area = stats[1:, cv2.CC_STAT_AREA] / labels.size
        xy = centers[1:] / [size[1], size[0]]
        geometry.extend(np.column_stack((xy, area)))
        classes.extend([role] * (n - 1))
        summary[role] = [np.log1p(n - 1), area.sum(), *np.average(xy, axis=0, weights=area)]
    # Sample features on their native grid. Very small components use their centroid.
    xy = np.asarray(geometry, np.float32)
    h, w = features.shape[-2:]
    sample = cv2.resize(raster.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    idx = torch.as_tensor(sample.ravel(), device=features.device, dtype=torch.long)
    pixels = features.float().flatten(1).T
    pooled = pixels.new_zeros((len(classes), pixels.size(1))).index_add_(0, idx, pixels)
    counts = torch.bincount(idx, minlength=len(classes))
    centers = np.minimum((xy[:, :2] * [w, h]).astype(int), [w-1, h-1])
    fallback = features[:, centers[:, 1], centers[:, 0]].T
    pooled = torch.where(counts[:, None] > 0, pooled, fallback.float())
    return dict(ids=torch.from_numpy(raster), role=torch.tensor(classes).long(),
                geometry=torch.from_numpy(xy), summary=torch.from_numpy(summary),
                appearance=F.normalize(pooled).half().cpu())


class ComponentCorrection(nn.Module):
    def __init__(self, roles):
        super().__init__()
        self.roles = roles
        self.bank = {}
        self.head = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def record(self, keys, labels, features):
        for key, mask, feat in zip(keys, labels, features):
            self.bank[str(key)] = describe(mask.cpu().numpy().astype(np.int32), feat, self.roles)

    def evidence(self, query, exclude):
        refs = [v for k, v in self.bank.items() if k != exclude]
        if not refs:
            raise ValueError('Component matching needs a normal reference distinct from the query')
        summaries = np.stack([v['summary'].numpy() for v in refs])
        context = abs(summaries - query['summary'].numpy()).mean(axis=2)
        raster = query['ids'].numpy()
        maps = np.zeros((4, *raster.shape), np.float32)
        # For each instance, compare its best appearance match in every normal image.
        per_image = np.full((len(query['role']), len(refs)), 2., np.float32)
        for j, ref in enumerate(refs):
            similarity = query['appearance'].float() @ ref['appearance'].float().T
            different_role = query['role'][:, None] != ref['role'][None, :]
            per_image[:, j] = (1 - similarity).masked_fill(different_role, 2.).amin(1).clamp(0, 2).numpy()
        independent = per_image.min(axis=1)
        # Extra cost of explaining two different roles using one normal image.
        gap = np.zeros_like(independent)
        roles = query['role'].numpy()
        for i in range(len(roles)):
            partners = np.flatnonzero(roles != roles[i])
            if len(partners):
                joint = (per_image[i] + per_image[partners]).min(axis=1)
                gap[i] = max(0., (joint - independent[i] - independent[partners]).max())
        for role in range(self.roles):
            # Leave the target role out of retrieval. Evaluate several plausible layouts.
            distances = context.sum(axis=1) - context[:, role]
            shortlist = np.argsort(distances, kind='stable')[:3]
            q = np.flatnonzero(query['role'].numpy() == role)
            costs = []
            for index in shortlist:
                ref = refs[index]
                r = np.flatnonzero(ref['role'].numpy() == role)
                cost = np.empty((len(q), len(r)), np.float32)
                if len(q) and len(r):
                    geom = np.abs(query['geometry'].numpy()[q, None] -
                                  ref['geometry'].numpy()[None, r]).sum(axis=2)
                    appearance = query['appearance'][q].float() @ ref['appearance'][r].float().T
                    cost = geom + (1 - appearance.numpy()).clip(0, 2)
                qi, ri = linear_sum_assignment(cost)
                residual = np.ones(len(q), np.float32)
                residual[qi] = cost[qi, ri]
                missing = np.setdiff1d(r, r[ri])
                if len(missing):
                    maps[1] += np.isin(ref['ids'].numpy(), missing) / len(shortlist)
                costs.append(residual)
            if len(q):
                costs = np.stack(costs)
                separate = costs.min(axis=0)
                for i, instance in enumerate(q):
                    mask = raster == instance
                    maps[0, mask] = separate[i]
                    maps[2, mask] = independent[instance]
                    maps[3, mask] = gap[instance]
        return maps

    def forward(self, logits, labels, features, keys):
        evidence = []
        for mask, feat, key in zip(labels, features, keys):
            query = describe(mask.detach().cpu().numpy().astype(np.int32), feat.detach(), self.roles)
            evidence.append(self.evidence(query, key))
        spatial = torch.as_tensor(np.stack(evidence), device=logits.device, dtype=logits.dtype)
        return logits + self.head(torch.cat((logits, spatial), dim=1))

def paired_loss(normal, altered, targets, relation_masks=None):
    """Branch-level paired ranking, participant coverage and background stability."""
    normal, altered = normal.sigmoid()[:, 0], altered.sigmoid()[:, 0]
    def peak(values):
        return values.flatten().topk(max(1, int(values.numel() * .005))).values.mean()
    losses = []
    for i, (a, b, target) in enumerate(zip(normal, altered, targets)):
        parts = [target > 0]
        if relation_masks is not None:
            resized = F.interpolate(relation_masks[i:i+1].to(b).float(), size=b.shape,
                                    mode='nearest')[0]
            parts = [mask.bool() for mask in resized if mask.any()]
        parts = [mask for mask in parts if mask.any()]
        if not parts:
            losses.append(peak(b) + (a-b).abs().mean())
            continue
        outside = ~torch.stack(parts).any(0)
        loss = F.relu(.05 + peak(a) - peak(b))
        background = peak(b[outside]) if outside.any() else b.new_zeros(())
        for mask in parts:
            loss = loss + F.relu(.05 + torch.maximum(background, peak(a[mask])) -
                                 peak(b[mask])) / len(parts)
        if outside.any():
            loss = loss + peak((a[outside] - b[outside]).abs())
        losses.append(loss)
    return torch.stack(losses).mean()

@torch.no_grad()
def edited_features(features, original, edited):
    """Approximate feature-space edits using role appearances in the normal batch."""
    size = features.shape[-2:]
    source = F.interpolate(original[:, None].float(), size=size, mode='nearest')[:, 0]
    target = F.interpolate(edited[:, None].float(), size=size, mode='nearest')[:, 0]
    values = features.permute(0, 2, 3, 1)
    result = values.clone()
    for i in range(len(values)):
        changed = source[i] != target[i]
        for role in target[i][changed].unique():
            local = source[i] == role
            if local.any():
                prototype = values[i][local].mean(0)
            elif (source == role).any():
                prototype = values[source == role].mean(0)
            else:
                prototype = torch.zeros_like(values[i, 0, 0])
            result[i][changed & (target[i] == role)] = prototype
    return result.permute(0, 3, 1, 2)
