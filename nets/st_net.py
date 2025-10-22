# nets/st_net.py (最终生产版 - 修复深度监督逻辑)
import torch
import torch.nn as nn
import torch.nn.functional as F

from .land_net import (
    SwinTransformerEncoder,
    DecoderBlock,
    TemporalPooling,
    ChangePriorModule,
    GuidedFusionUnit,
    DeepSupervisionHead
)


class STAGCNet(nn.Module):
    def __init__(self, num_classes, in_channels, num_timesteps, config):
        super().__init__()
        self.config = config
        self.num_classes = num_classes

        print("-" * 30)
        print("Initializing STAGCNet Model (Production Ready Version)...")

        # 1. 编码器
        self.encoder = SwinTransformerEncoder(name=config['backbone']['name'], in_channels=in_channels,
                                              img_size=config.get('input_shape', [256, 256]))
        self.enc_channels = config['backbone']['output_channels']

        # 2. 变化先验分支与通道适配器
        self.change_prior_branch = None
        self.channel_adapters = None
        if config['change_prior']['enabled']:
            print("  - Module [Enabled]: Change Prior Branch")
            prior_channels = config['change_prior']['branch_channels']
            self.change_prior_branch = ChangePriorModule(in_channels=in_channels, branch_channels=prior_channels)
            adapter_in_channels = [prior_channels[1], prior_channels[2], prior_channels[3]]
            adapter_out_channels = [self.enc_channels[0], self.enc_channels[1], self.enc_channels[2]]
            self.channel_adapters = nn.ModuleList([nn.Conv2d(in_ch, out_ch, kernel_size=1) for in_ch, out_ch in
                                                   zip(adapter_in_channels, adapter_out_channels)])

        # 3. 时空融合模块
        if config['spatio_temporal_fusion']['enabled']:
            print("  - Module [Enabled]: Spatio-Temporal Fusion")
            self.temporal_fusion = TemporalPooling(mode='mean')
        else:
            self.temporal_fusion = None

        # 4. 解码器
        decoder_input_dim = self.enc_channels[-1]
        decoder_type = config['decoder']['type']
        print(f"  - Decoder Type: {decoder_type.upper()}")
        DecoderClass = GuidedFusionUnit if decoder_type == 'gfu' else DecoderBlock
        decoder_config = config['decoder'].get(decoder_type, {})

        self.decoder4 = DecoderClass(decoder_input_dim, self.enc_channels[2], self.enc_channels[2], decoder_config)
        self.decoder3 = DecoderClass(self.enc_channels[2], self.enc_channels[1], self.enc_channels[1], decoder_config)
        self.decoder2 = DecoderClass(self.enc_channels[1], self.enc_channels[0], self.enc_channels[0], decoder_config)
        decoder1_config = {**decoder_config, 'attention_type': 'none', 'use_upsample': False}
        self.decoder1 = DecoderClass(self.enc_channels[0], self.enc_channels[0], self.enc_channels[0] // 2,
                                     decoder1_config)

        # 5. 深度监督
        self.deep_supervision_heads = None
        if config['deep_supervision']['enabled']:
            print("  - Module [Enabled]: Deep Supervision")
            self.deep_supervision_heads = nn.ModuleList()

            # [核心修复] 确保每个监督头的输入通道数(in_ch)与对应解码器输出张量的通道数严格匹配
            for head_conf in config['deep_supervision']['heads']:
                stage = head_conf['stage']
                if stage == 'd3':
                    # head_d3 接收 d3, d3是decoder3的输出, 通道数为 enc_channels[1]
                    in_ch, up_factor = self.enc_channels[1], 8
                elif stage == 'd2':
                    # head_d2 接收 d2, d2是decoder2的输出, 通道数为 enc_channels[0]
                    in_ch, up_factor = self.enc_channels[0], 4
                elif stage == 'd1':
                    # head_d1 接收 d1, d1是decoder1的输出, 通道数为 enc_channels[0] // 2
                    in_ch, up_factor = self.enc_channels[0] // 2, 2
                else:
                    continue
                self.deep_supervision_heads.add_module(f'head_{stage}',
                                                       DeepSupervisionHead(in_ch, num_classes, up_factor))

        # 6. 最终输出与自适应权重
        # self.final_up = nn.UpsamplingBilinear2d(scale_factor=2)
        # 修复设定：将 d1 从 64x64 上采样到 256x256（原图大小）
        self.final_up = nn.UpsamplingBilinear2d(scale_factor=4)

        self.final_conv = nn.Conv2d(self.enc_channels[0] // 2, num_classes, kernel_size=1)
        if config['adaptive_loss_weight']['enabled'] and config['deep_supervision']['enabled']:
            print("  - Module [Enabled]: Adaptive Loss Weighting")
            self.adaptive_loss_weights = nn.Parameter(torch.zeros(len(config['deep_supervision']['heads']) + 1))
        else:
            self.adaptive_loss_weights = None
        print("-" * 30)

    def forward(self, x):
        b, t, c, h, w = x.shape
        outputs = {}

        # 编码
        x_reshaped = x.view(b * t, c, h, w)
        encoder_features = self.encoder(x_reshaped)
        s1_seq, s2_seq, s3_seq, s4_seq = [feat.view(b, t, *feat.shape[1:]) for feat in encoder_features]

        # 变化先验融合
        if self.change_prior_branch:
            prior_feats = self.change_prior_branch(x[:, -1] - x[:, 0])
            s1_seq += F.interpolate(self.channel_adapters[0](prior_feats['stride_4_feat']), size=s1_seq.shape[3:],
                                    mode='bilinear', align_corners=False).unsqueeze(1)
            s2_seq += F.interpolate(self.channel_adapters[1](prior_feats['stride_8_feat']), size=s2_seq.shape[3:],
                                    mode='bilinear', align_corners=False).unsqueeze(1)
            s3_seq += F.interpolate(self.channel_adapters[2](prior_feats['stride_16_feat']), size=s3_seq.shape[3:],
                                    mode='bilinear', align_corners=False).unsqueeze(1)

        # 时序聚合
        s1 = self.temporal_fusion(s1_seq) if self.temporal_fusion else s1_seq[:, -1]
        s2 = self.temporal_fusion(s2_seq) if self.temporal_fusion else s2_seq[:, -1]
        s3 = self.temporal_fusion(s3_seq) if self.temporal_fusion else s3_seq[:, -1]
        s4 = self.temporal_fusion(s4_seq) if self.temporal_fusion else s4_seq[:, -1]

        # 解码
        d4 = self.decoder4(s4, s3)
        d3 = self.decoder3(d4, s2)
        d2 = self.decoder2(d3, s1)
        d1 = self.decoder1(d2, s1)

        # 生成输出 (这里的调用逻辑是正确的, 无需修改)
        outputs['out'] = self.final_conv(self.final_up(d1))
        if self.deep_supervision_heads:
            if hasattr(self.deep_supervision_heads, 'head_d3'): outputs['aux_d3'] = self.deep_supervision_heads.head_d3(
                d3)
            if hasattr(self.deep_supervision_heads, 'head_d2'): outputs['aux_d2'] = self.deep_supervision_heads.head_d2(
                d2)
            if hasattr(self.deep_supervision_heads, 'head_d1'): outputs['aux_d1'] = self.deep_supervision_heads.head_d1(
                d1)

        if self.adaptive_loss_weights is not None:
            outputs['loss_weights'] = self.adaptive_loss_weights
        return outputs

def st_net(num_classes, in_channels, num_timesteps, config, **kwargs):
    # 使用 getattr 安全地获取模块属性，如果不存在则返回 config 本身
    model_config = getattr(config, 'MODEL_CONFIG', config) # <--- 修正这一行
    # 下一行也需要用同样的方式修正
    model_config['input_shape'] = getattr(config, 'INPUT_SHAPE', [256, 256])
    return STAGCNet(num_classes, in_channels, num_timesteps, model_config)

# def st_net(num_classes, in_channels, num_timesteps, config, **kwargs):
#     model_config = config.get('MODEL_CONFIG', config)
#     model_config['input_shape'] = config.get('INPUT_SHAPE', [256, 256])
#     return STAGCNet(num_classes, in_channels, num_timesteps, model_config)
