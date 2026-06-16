import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models import HEADS
from torchvision.ops import roi_align


@HEADS.register_module()
class BEVInstanceTrackingHead(nn.Module):
    """
    Contrastive instance tracking aux head on the BEV feature map.
    Branches off the BEV feature map in parallel. 
    Pure training signal — not used at inference.

    Args:
        in_channels (int): BEV feature channels (must match your BEV encoder output).
        embed_dim   (int): Projected embedding size for contrastive loss.
        temperature (float): InfoNCE softmax temperature.
        loss_weight (float): Scalar applied to loss_aux_tracking.
        bev_range   (float): Half-extent of BEV in metres (e.g. 51.2 for ±51.2m).
        pool_size   (int): RoI align output spatial size (pool_size × pool_size).
    """

    def __init__(self,
                 in_channels=256,
                 embed_dim=128,
                 temperature=0.07,
                 loss_weight=0.1,
                 bev_range=51.2,
                 pool_size=4):
        super().__init__()
        self.temperature = temperature
        self.loss_weight = loss_weight
        self.bev_range   = bev_range
        self.pool_size   = pool_size

        # Projector: flattened RoI pool output → compact embedding vector.
        # Two-layer MLP with LayerNorm for training stability. The bottleneck
        # (flat_dim → in_channels → embed_dim) follows the SimCLR projection
        # head design: compress spatial information before the contrastive loss
        # so the loss operates on a semantically dense, low-dim space.
        flat_dim = in_channels * pool_size * pool_size
        self.projector = nn.Sequential(
            nn.Linear(flat_dim, in_channels),
            nn.LayerNorm(in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, embed_dim),
        )

    # ------------------------------------------------------------------
    # Box unpacking
    # ------------------------------------------------------------------

    def _unpack_boxes(self, gt_boxes_list, device):
        """
        Converts a list of LiDARInstance3DBoxes (the format used throughout
        BEVFormer, matching what bevformer_head.loss() receives) into plain
        [N, 4] tensors of (cx, cy, w, l) in metres suitable for RoI align.

        gravity_center gives the (x, y, z) centre of each box in ego metres.
        tensor[:, 3:5] gives (w, l) — the BEV footprint dimensions.
        z and height are discarded because the tracking head operates purely
        in the 2D BEV plane.

        Also handles the case where boxes are already plain tensors (e.g.
        during unit tests or if called from a custom pipeline that pre-unpacks
        them) so the method is safe to call unconditionally.

        Args:
            gt_boxes_list (list): B entries, each either a
                LiDARInstance3DBoxes object or a plain [N_i, 4] Tensor.
            device (torch.device): Target device for the output tensors.

        Returns:
            list[Tensor]: B tensors, each [N_i, 4] (cx, cy, w, l) in metres.
        """
        unpacked = []
        for boxes in gt_boxes_list:
            if hasattr(boxes, 'gravity_center'):
                # LiDARInstance3DBoxes — same unpacking as bevformer_head.loss()
                # gravity_center: [N, 3] → take x, y columns only
                # tensor[:, 3:5]: [N, 2] → w, l (BEV footprint)
                xy = boxes.gravity_center[:, :2].to(device)   # [N, 2]
                wl = boxes.tensor[:, 3:5].to(device)          # [N, 2]
                unpacked.append(torch.cat([xy, wl], dim=-1))  # [N, 4]
            else:
                # Already a plain tensor — pass through unchanged
                unpacked.append(boxes.to(device))
        return unpacked

    # ------------------------------------------------------------------
    # RoI pooling
    # ------------------------------------------------------------------

    def _boxes_metric_to_pixel(self, boxes, batch_idx, bev_h, bev_w):
        """
        Converts instance boxes from BEV metric coordinates (metres, ego-frame)
        to pixel coordinates on the BEV feature map, formatted for roi_align.

        The BEV feature map spans [-bev_range, +bev_range] in both axes.
        We map that range linearly to [0, bev_w] / [0, bev_h] in pixels,
        then express each box as (x1, y1, x2, y2) corner pairs.
        The batch index column is prepended so the tensor is ready to pass
        directly to torchvision's roi_align, which expects [N, 5] input.

        Args:
            boxes     (Tensor): [N, 4]  (cx, cy, w, h) in metres, ego-frame.
            batch_idx (int):    Index of the sample in the batch (used as the
                                first column of the RoI tensor).
            bev_h, bev_w (int): Spatial size of the BEV feature map in pixels.

        Returns:
            Tensor: [N, 5]  (batch_idx, x1, y1, x2, y2) in BEV pixel space.
        """
        # Pixels per metre in each spatial dimension
        scale_x = bev_w / (self.bev_range * 2)
        scale_y = bev_h / (self.bev_range * 2)

        cx, cy, w, h = boxes.unbind(dim=-1)

        # Shift origin from BEV centre (0,0) to top-left corner (0,0) of the
        # feature map, then scale from metres to pixels
        x1 = (cx - w / 2 + self.bev_range) * scale_x
        y1 = (cy - h / 2 + self.bev_range) * scale_y
        x2 = (cx + w / 2 + self.bev_range) * scale_x
        y2 = (cy + h / 2 + self.bev_range) * scale_y

        # Prepend a constant batch-index column (required by roi_align)
        bidx = boxes.new_full((len(boxes), 1), batch_idx)
        return torch.cat([bidx, x1[:, None], y1[:, None],
                          x2[:, None], y2[:, None]], dim=1)  # [N, 5]

    def _extract_feats(self, bev_feat, gt_boxes_list):
        """
        Extracts a fixed-size feature vector for every GT instance by
        RoI-aligning the BEV feature map at each box location, then
        projecting the pooled region into the embedding space.

        Steps:
          1. Convert each sample's boxes from metric to pixel coords.
          2. Concatenate all RoIs across the batch into one tensor so
             roi_align runs in a single batched GPU call.
          3. Flatten the pooled spatial region [C, p, p] → [C*p*p] and
             pass through the projector MLP → [embed_dim].
          4. Split the flat output back into per-sample lists.

        Samples with no GT boxes receive a zero-row placeholder so the
        returned list always has length B and can be zipped safely with
        the GT ID lists.

        Args:
            bev_feat      (Tensor):     [B, C, H, W] BEV feature map.
            gt_boxes_list (list[Tensor]): B tensors, each [N_i, 4]
                                          (cx, cy, w, h) in metres.
                                          Must already be unpacked plain
                                          tensors — call _unpack_boxes first.

        Returns:
            list[Tensor]: B tensors, each [N_i, embed_dim].
        """
        B, C, H, W = bev_feat.shape

        rois_list, valid_idx = [], []
        for b, boxes in enumerate(gt_boxes_list):
            if boxes.numel() == 0:
                # Skip empty frames; they will get a zero placeholder below
                continue
            rois_list.append(self._boxes_metric_to_pixel(boxes, b, H, W))
            # Remember (batch index, box count) to split embeddings later
            valid_idx.append((b, len(boxes)))

        # If no sample in the batch has any GT box, return zero placeholders
        # for all samples. Multiplying by 0 preserves the autograd graph so
        # that a zero loss can still be added without breaking backprop.
        if not rois_list:
            return [bev_feat.new_zeros(0, self.projector[-1].out_features)
                    for _ in range(B)]

        # Single batched roi_align call across all samples — more efficient
        # than looping per sample and avoids redundant CUDA kernel launches
        all_rois = torch.cat(rois_list, dim=0)           # [total_N, 5]
        pooled   = roi_align(
            bev_feat, all_rois,
            output_size=self.pool_size,
            spatial_scale=1.0,   # boxes already in pixel coords
            aligned=True,        # half-pixel offset for sub-pixel accuracy
        )                                                 # [total_N, C, p, p]

        # Flatten spatial dims then project to embedding space
        embeddings = self.projector(pooled.flatten(1))    # [total_N, embed_dim]

        # Restore per-sample structure using the box counts recorded above
        splits = torch.split(embeddings, [n for _, n in valid_idx])
        result = [bev_feat.new_zeros(0, embeddings.shape[-1])] * B
        for (b, _), emb in zip(valid_idx, splits):
            result[b] = emb
        return result

    # ------------------------------------------------------------------
    # InfoNCE loss
    # ------------------------------------------------------------------

    def _info_nce(self, emb_t, emb_prev, ids_t, ids_prev):
        """
        Computes the InfoNCE contrastive loss between instance embeddings
        from two consecutive frames.

        For each instance in frame t, the instances in frame t-1 that share
        the same nuScenes tracking ID are treated as positives; all others
        are negatives. The loss pushes same-ID embeddings together and
        different-ID embeddings apart in the normalised embedding space.

        Soft targets are used instead of a hard one-hot so that the rare
        case of multiple valid positives (e.g. an instance visible in both
        frames at different positions) is handled gracefully — the loss is
        distributed equally over all positives rather than ignoring extras.

        Rows in emb_t with no matching ID in emb_prev (new objects that just
        entered the scene) are skipped via the has_pos mask, avoiding
        degenerate gradients from an all-negative row.

        Args:
            emb_t    (Tensor): [N, D] embeddings for current frame instances.
            emb_prev (Tensor): [M, D] embeddings for previous frame instances.
            ids_t    (Tensor): [N]    integer nuScenes instance IDs, frame t.
            ids_prev (Tensor): [M]    integer nuScenes instance IDs, frame t-1.

        Returns:
            Tensor: scalar loss value.
        """
        # L2-normalise so cosine similarity == dot product, keeping the
        # temperature the only scale parameter in the logits
        emb_t    = F.normalize(emb_t,    dim=-1)
        emb_prev = F.normalize(emb_prev, dim=-1)

        # Boolean positive mask: entry (i, j) is True when instance i in
        # frame t has the same tracking ID as instance j in frame t-1
        pos_mask = (ids_t.unsqueeze(1) == ids_prev.unsqueeze(0)).float()  # [N, M]

        # If no ID overlaps at all (e.g. scene cut between clips), return a
        # zero loss that still participates in the compute graph so that
        # calling code can safely add it without conditional branches
        if pos_mask.sum() == 0:
            return emb_t.sum() * 0.0

        # Scaled dot-product similarity matrix; temperature controls how
        # sharply peaked the distribution is (lower = harder negatives)
        logits  = torch.matmul(emb_t, emb_prev.T) / self.temperature  # [N, M]

        # Drop rows whose instance has no match in the previous frame
        # (newly appearing objects) — they have no valid positive to pull
        has_pos  = pos_mask.sum(dim=1) > 0
        logits   = logits[has_pos]
        pos_mask = pos_mask[has_pos]

        # Normalise each row to form a soft probability target over positives
        targets = pos_mask / pos_mask.sum(dim=1, keepdim=True)

        # Cross-entropy between soft targets and log-softmax of logits;
        # equivalent to InfoNCE when targets are one-hot
        return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def loss(self,
             bev_feat_t,    bev_feat_prev,
             gt_boxes_t,    gt_boxes_prev,
             gt_ids_t,      gt_ids_prev):
        """
        Top-level loss method called from the detector's forward_train.

        Orchestrates the full aux tracking loss computation:
          1. Unpack LiDARInstance3DBoxes → plain (cx, cy, w, l) tensors,
             mirroring the unpacking done in bevformer_head.loss().
          2. Extract per-instance embeddings from both BEV feature maps.
          3. Compute InfoNCE loss for each sample in the batch independently.
          4. Average over valid samples (those with GT boxes in both frames).
          5. Apply loss_weight and return as a dict so mmdet's runner can
             log and sum it automatically alongside all other loss_* keys.

        Averaging per-sample before weighting ensures the loss magnitude
        is stable regardless of how many instances happen to be visible in
        a given batch — important for the decaying weight schedule planned
        for the ego consistency phase.

        Args:
            bev_feat_t    (Tensor):      [B, C, H, W] current frame BEV.
            bev_feat_prev (Tensor):      [B, C, H, W] previous frame BEV.
            gt_boxes_t    (list):         B LiDARInstance3DBoxes, frame t.
            gt_boxes_prev (list):         B LiDARInstance3DBoxes, frame t-1.
            gt_ids_t      (list[Tensor]): B×[N_i] instance IDs frame t.
            gt_ids_prev   (list[Tensor]): B×[N_i] instance IDs frame t-1.

        Returns:
            dict: {'loss_aux_tracking': scalar Tensor}
        """
        device = bev_feat_t.device

        # Unpack LiDARInstance3DBoxes → plain (cx, cy, w, l) tensors
        # Must happen before _extract_feats which expects plain tensors
        gt_boxes_t    = self._unpack_boxes(gt_boxes_t,    device)
        gt_boxes_prev = self._unpack_boxes(gt_boxes_prev, device)

        # Extract embeddings for all instances in both frames in one pass each
        embs_t    = self._extract_feats(bev_feat_t,    gt_boxes_t)
        embs_prev = self._extract_feats(bev_feat_prev, gt_boxes_prev)

        total, n = bev_feat_t.new_zeros(1), 0
        for e_t, e_p, ids_t, ids_p in zip(embs_t, embs_prev, gt_ids_t, gt_ids_prev):
            # Skip samples where either frame has no GT instances — no pairs
            # can be formed so there is nothing to supervise
            if e_t.numel() == 0 or e_p.numel() == 0:
                continue
            total += self._info_nce(e_t, e_p, ids_t, ids_p)
            n     += 1

        # Normalise by number of valid samples so the loss scale is
        # independent of batch size and per-scene instance density
        if n > 0:
            total = total / n

        return dict(loss_aux_tracking=total * self.loss_weight)