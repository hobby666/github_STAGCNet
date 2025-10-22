# nets/land_net.py (最终生产版 - 修复解码器上采样问题)

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# =========================================================================================
# 模块定义区 1: 基础构建块 (全局通用)
# =========================================================================================
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, dilation=1):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, dilation=dilation,
                      bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-3),
            nn.ReLU(inplace=True)
        )


class TemporalPooling(nn.Module):
    def __init__(self, mode='mean'):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        return torch.mean(x, dim=1) if self.mode == 'mean' else torch.max(x, dim=1)[0]


# =========================================================================================
# 模块定义区 2: 主干网络
# =========================================================================================
class SwinTransformerEncoder(nn.Module):
    def __init__(self, name='swin_tiny_patch4_window7_224', in_channels=3, img_size=(256, 256), pretrained=False,
                 **kwargs):
        super().__init__()
        self.swin = timm.create_model(name, pretrained=pretrained, in_chans=in_channels, features_only=True,
                                      out_indices=(0, 1, 2, 3), img_size=img_size)
        print(f"INFO: 已初始化 Swin Transformer 编码器 ('{name}') 结构. 预训练: {pretrained}.")

    def forward(self, x):
        features_channels_last = self.swin(x)
        # [CRITICAL FIX] 确保输出为标准的 NCHW (channels-first) 格式
        features_channels_first = [feat.permute(0, 3, 1, 2).contiguous() for feat in features_channels_last]
        return features_channels_first


# =========================================================================================
# 模块定义区 3: 解码器及其组件
# =========================================================================================
class DecoderBlock(nn.Module):
    """[最终版] 标准解码器模块，上采样步骤变为可选"""

    def __init__(self, in_channels, skip_channels, out_channels, config={}):
        super(DecoderBlock, self).__init__()

        # [核心修复] 根据配置决定是否执行上采样
        use_upsample = config.get('use_upsample', True)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) if use_upsample else nn.Identity()

        conv_in_channels = in_channels + skip_channels
        use_dropout = config.get('use_dropout', True)
        layers = [
            ConvBNReLU(conv_in_channels, out_channels, 3, padding=1),
            ConvBNReLU(out_channels, out_channels, 3, padding=1),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        self.convs = nn.Sequential(*layers)

    def forward(self, x, skip_feature):
        x = self.up(x)  # 如果 use_upsample=False, 此步不执行任何操作
        x = torch.cat([x, skip_feature], dim=1)
        return self.convs(x)


# ... ChangePriorModule and DeepSupervisionHead remain the same...
class ChangePriorModule(nn.Module):
    def __init__(self, in_channels, branch_channels):
        super().__init__()
        self.initial_conv = ConvBNReLU(in_channels, branch_channels[0], kernel_size=3, padding=1)
        self.encoder_s2 = nn.Sequential(
            nn.Conv2d(branch_channels[0], branch_channels[1], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(branch_channels[1]), nn.ReLU(inplace=True))
        self.encoder_s3 = nn.Sequential(
            nn.Conv2d(branch_channels[1], branch_channels[2], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(branch_channels[2]), nn.ReLU(inplace=True))
        self.encoder_s4 = nn.Sequential(
            nn.Conv2d(branch_channels[2], branch_channels[3], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(branch_channels[3]), nn.ReLU(inplace=True))

    def forward(self, x_diff):
        f0 = self.initial_conv(x_diff)
        f1 = F.max_pool2d(f0, kernel_size=2, stride=2)
        prior_stride_4 = self.encoder_s2(f1)
        prior_stride_8 = self.encoder_s3(prior_stride_4)
        prior_stride_16 = self.encoder_s4(prior_stride_8)
        return {'stride_4_feat': prior_stride_4, 'stride_8_feat': prior_stride_8, 'stride_16_feat': prior_stride_16}


class GuidedFusionUnit(DecoderBlock):
    """[最终版] GFU，同样继承了可选的上采样功能"""

    def __init__(self, in_channels, skip_channels, out_channels, config={}):
        # super() 调用会正确处理 use_upsample 配置
        super().__init__(in_channels, skip_channels, out_channels, config)
        self.attention_type = config.get('attention_type', 'none')
        if self.attention_type == 'spatial':
            self.attention_gate = nn.Sequential(
                nn.Conv2d(in_channels + skip_channels, 1, kernel_size=1, bias=False),
                nn.Sigmoid()
            )
        else:
            self.attention_gate = None

    def forward(self, x, skip_feature):
        x = self.up(x)  # 如果 use_upsample=False, 此步不执行任何操作
        f_concat = torch.cat([x, skip_feature], dim=1)
        if self.attention_gate is not None:
            attention_weights = self.attention_gate(f_concat)
            f_concat = f_concat * attention_weights.expand_as(f_concat)
        return self.convs(f_concat)


class DeepSupervisionHead(nn.Module):
    def __init__(self, in_channels, num_classes, upsample_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=upsample_factor) if upsample_factor > 1 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.upsample(x)
        return x
