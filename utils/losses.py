# utils/losses.py (最终修复版 - 解决确定性算法冲突)

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================================
# 基础损失函数定义 (Focal, Dice)
# =========================================================================================
class FocalLoss(nn.Module):
    """Focal Loss，用于解决类别不平衡和难易样本问题"""

    def __init__(self, gamma=2.0, ignore_index=255, weight=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss(reduction='none', ignore_index=ignore_index, weight=weight)

    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss)
        mask = targets != self.ce_loss.ignore_index
        if mask.sum() == 0: return torch.tensor(0.0, device=inputs.device)
        return focal_loss[mask].mean()


class DiceLoss(nn.Module):
    """Dice损失，用于处理类别不平衡"""

    def __init__(self, smooth=1e-5, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        inputs = inputs.float()
        inputs = F.softmax(inputs, dim=1)
        mask = (targets != self.ignore_index).unsqueeze(1)
        targets_one_hot = F.one_hot(targets.long().clamp(0), num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        inputs_masked = torch.where(mask, inputs, torch.zeros_like(inputs))
        targets_masked = torch.where(mask, targets_one_hot, torch.zeros_like(targets_one_hot))
        intersection = (inputs_masked * targets_masked).sum(dim=[2, 3])
        union = inputs_masked.sum(dim=[2, 3]) + targets_masked.sum(dim=[2, 3])
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return (1 - dice).mean()


# =========================================================================================
# [核心重构] 加权联合与自适应损失
# =========================================================================================
class WeightedJointLoss(nn.Module):
    """[重构版] 加权联合损失函数"""

    def __init__(self, config, model_config):
        super().__init__()
        self.config = config
        self.model_config = model_config
        self.weights = config.get('weights', {'w_ce': 1.0})
        class_weights = config.get('class_weights')
        self.class_weights = torch.tensor(class_weights, dtype=torch.float) if class_weights else None
        ignore_index = config.get('ignore_index', 255)

        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=self.class_weights)
        if self.weights.get('w_focal', 0) > 0:
            self.focal = FocalLoss(gamma=config.get('focal_gamma', 2.0), ignore_index=ignore_index,
                                   weight=self.class_weights)
        if self.weights.get('w_dice', 0) > 0:
            self.dice = DiceLoss(ignore_index=ignore_index)

        print("\n--- Initializing WeightedJointLoss ---")
        print(f"  - Base Loss Weights: {self.weights}")
        if self.class_weights is not None:
            print(f"  - Using Class Weights: {self.class_weights.tolist()}")

    def _compute_single_loss(self, pred, target):
        """为单个预测头计算加权损失"""
        # 确保预测图和标签图的空间尺寸一致
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)

        # AMP会将pred转为float16，但确定性模式下的CE不接受。因此，转回float32。
        pred = pred.float()

        loss = 0
        # [!!! 最终修复 !!!]
        # 使用with块，临时允许CrossEntropy以非确定性方式运行，以解决冲突。
        # FocalLoss内部也调用了CrossEntropy，因此同样需要包裹。
        with torch.backends.cudnn.flags(enabled=True, deterministic=False):
            if self.weights.get('w_ce', 0) > 0:
                loss += self.weights['w_ce'] * self.ce(pred, target)
            if self.weights.get('w_focal', 0) > 0:
                loss += self.weights['w_focal'] * self.focal(pred, target)

        # DiceLoss不受此影响
        if self.weights.get('w_dice', 0) > 0:
            loss += self.weights['w_dice'] * self.dice(pred, target)

        return loss

    def forward(self, preds_dict, targets):
        """计算最终的总损失"""
        if self.class_weights is not None and self.class_weights.device != targets.device:
            self.class_weights = self.class_weights.to(targets.device)
            self.ce.weight = self.class_weights
            if hasattr(self, 'focal'): self.focal.ce_loss.weight = self.class_weights

        total_loss = torch.tensor(0.0, device=targets.device)
        task_losses, task_weights = [], []

        # 主损失
        task_losses.append(self._compute_single_loss(preds_dict['out'], targets))
        task_weights.append(1.0)

        # 辅助损失
        if self.model_config['deep_supervision']['enabled']:
            for head_conf in self.model_config['deep_supervision']['heads']:
                stage_key = f"aux_{head_conf['stage']}"
                if stage_key in preds_dict:
                    task_losses.append(self._compute_single_loss(preds_dict[stage_key], targets))
                    task_weights.append(head_conf['weight'])

        # 应用权重策略
        if self.model_config['adaptive_loss_weight']['enabled'] and 'loss_weights' in preds_dict:
            learnable_weights = preds_dict['loss_weights']
            for i, loss in enumerate(task_losses):
                precision = torch.exp(-learnable_weights[i])
                total_loss += precision * loss + 0.5 * learnable_weights[i]
        else:
            for i, loss in enumerate(task_losses):
                total_loss += task_weights[i] * loss

        return total_loss