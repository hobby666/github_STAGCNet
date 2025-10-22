# config.py (Final version with updated table and comprehensive annotations)

import os
import torch

# ======================================================================================================================
# ╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║                                    STAGCNet 最终消融实验方案详情                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
#
# ======================================================================================================================
#   实验代号   | 编码结构           | Change Prior | CTAB+TAM | GFU Decoder | Deep Sup. | Adaptive Weight | 方案描述                                | 作用说明
# ------------+--------------------+--------------+----------+--------------+------------+------------------+------------------------------------------+--------------------------------------------------
#   'A'       | Swin-T Encoder     |       ✘      |    ✘     |      ✘       |     ✘      |        ✘         | Baseline (Swin + Simple Decoder)         | 构建最简结构，作为消融对比基线。
#   'A_plus'  | Swin-T Encoder     |       ✘      |    ✘     |      ✅       |     ✘      |        ✘         | A + GFU Decoder                          | 评估 GFU 解码器对结构信息提取的提升效果。
#   'B'       | Swin-T Encoder     |       ✘      |    ✅     |      ✘       |     ✘      |        ✘         | A + CTAB+TAM                             | 加入时空建模模块，探索时间特征对精度提升的作用。
#   'B1'      | Swin-T Encoder     |       ✅      |    ✘     |      ✘       |     ✘      |        ✘         | A + Change Guidance Module                        | 单独加入变化先验，引导编码阶段关注变化区域。 该模块旨在生成一个变化先验图（Change Prior Map），该图明确地指示了输入图像对中可能发生变化的区域。这个先验图随后被用来**引导（Guide）**编码器主干网络，使其在特征提取的早期阶段就将计算资源和注意力集中于这些关键的变化区域，从而抑制背景噪声，更高效、更精确地提取与变化相关的特征。
#   'B2'      | Swin-T Encoder     |       ✘      |    ✅     |      ✅       |     ✘      |        ✘         | A + CTAB+TAM + GFU Decoder               | 联合添加时空建模和融合解码器，验证协同增强能力。
#   'B3'      | Swin-T Encoder     |       ✅      |    ✘     |      ✅       |     ✘      |        ✘         | A + Change Guidance Module + GFU Decoder           | 联合添加先验分支与GFU解码器，测试信息融合效果。
#   'C'       | Dual-Branch Swin   |       ✅      |    ✅     |      ✘       |     ✘      |        ✘         | B + Change Guidance Module                         | 构建双分支差异引导结构，强化先验建模。
#   'D'       | Dual-Branch Swin   |       ✅      |    ✅     |      ✅       |     ✘      |        ✘         | C + GFU Decoder                          | 替换解码器为 GFU，进一步提升跨尺度融合表达能力。
#   'E'       | Dual-Branch Swin   |       ✅      |    ✅     |      ✅       |     ✅      |        ✘         | D + Deep Supervision                     | 加入深度监督，提升训练稳定性和细粒度分割能力。
#   'F'       | Dual-Branch Swin   |       ✅      |    ✅     |      ✅       |     ✅      |        ✅         | E + Adaptive Loss Weighting              | 完整模型结构，加入自适应权重以提升监督动态适应性。
#   'G'       | Dual-Branch Swin   |       ✅      |    ✅     |      ✅       |     ✅      |        ✘         | F - Adaptive Weighting                   | 禁用自适应权重回归E方案，获得稳定最优性能表现。
# ======================================================================================================================
#----------------------------------------------------------------------------
# 缩写	        全称（英文）	                    中文释义
#----------------------------------------------------------------------------
# CTAB	Cross-scale Temporal Attention Block	跨尺度时序注意力模块
# TAM	Temporal Aggregation Module	            时序聚合模块
# GFU	Guided Fusion Unit	                    引导融合单元解码器
# Deep Sup	Deep Supervision	                深度监督机制
# CGM	 Change Guidance Module	                变化先验 (变化引导模块)
#----------------------------------------------------------------------------



# ======================================================================================================
# ---------------------------  ✅ 1. 消融实验ID (主控制开关)  --------------------------------------
# ======================================================================================================
# 在此切换实验ID，下方的配置将根据 'ABLATION_SETUPS' 自动更新。
# 'F' 或 'FULL' 代表最终的完整模型。
CURRENT_EXPERIMENT_ID = 'G'  # 可选: 'A', 'A_plus', 'B', 'C', 'D', 'E', 'F', 'FULL'


# ======================================================================================================
# -----------------------  ✅ 2. 模型核心组件配置 (默认/最全蓝图)  --------------------------------
# ======================================================================================================
# 此字典定义了STAGCNet所有可拔插模块及其默认参数，是一个“功能完备”的模型蓝图。
# 下方的 'ABLATION_SETUPS' 将通过修改此字典中的开关来动态构建不同的消融模型。
MODEL_CONFIG = {
    # (1) 主干网络
    'backbone': {
        'type': 'swin',                             # 骨干网络类型, 当前固定为 'swin'。
        'name': 'swin_tiny_patch4_window7_224',     # Swin Transformer 的具体模型名称 (从 timm 库调用)。
        'output_channels': [96, 192, 384, 768],   # Swin-T 各个Stage输出的特征图通道数, 必须提供以匹配解码器。
    },
    # (2) 变化先验分支 (Change Prior Branch)
    'change_prior': {
        'enabled': True,                            # [开关] True: 启用变化先验分支; False: 禁用。
        'input_type': 'difference',                 # 输入类型: 'difference' (t_last - t_first) 或 'concat'。
        'branch_channels': [16, 32, 64, 128],       # 先验分支经过4次下采样后的各阶段通道数。
        'fusion_stages': ['s2', 's3', 's4'],        # 定义在主干网络的哪些阶段(stage)融合先验特征。
    },
    # (3) 时空融合模块 (Spatio-Temporal Fusion)
    'spatio_temporal_fusion': {
        'enabled': True,                            # [开关] True: 启用时空特征聚合 (如 TemporalPooling); False: 禁用。
    },
    # (4) 解码器 (Decoder)
    'decoder': {
        'type': 'gfu',                              # [开关] 解码器类型: 'gfu' (引导融合单元) 或 'standard' (标准Unet解码器)。
        'gfu': {                                    # GFU (引导融合单元) 的特定配置。
            'attention_type': 'spatial',            # GFU内部使用的注意力类型: 'spatial', 'channel', 或 'none'。
            'use_dropout': True,                    # 是否在GFU模块中使用Dropout。
        },
        'standard': {                               # 标准解码器 (DecoderBlock) 的配置。
            'use_dropout': True,                    # 是否在标准解码器模块中使用Dropout。
        }
    },
    # (5) 深度监督 (Deep Supervision)
    'deep_supervision': {
        'enabled': True,                            # [开关] True: 启用深度监督; False: 禁用。
        'heads': [                                  # 定义每个辅助头的配置信息。
            {'stage': 'd2', 'weight': 0.8},         # 在 decoder第2层 输出后添加辅助头, 'weight' 为其固定损失权重。
            {'stage': 'd1', 'weight': 0.6},         # 在 decoder第1层 输出后添加辅助头。
        ]                                           # 注意: 如果'adaptive_loss_weight'启用，这里的 'weight' 值将被忽略。
    },
    # (6) 自适应损失权重 (Adaptive Loss Weighting)
    'adaptive_loss_weight': {
        'enabled': True                             # [开关] True: 启用不确定性自适应权重; False: 使用固定的损失权重。
    }
}


# ======================================================================================================
# ------------------------------  ✅ 3. 消融实验方案定义  -----------------------------------------
# ======================================================================================================
# 该字典将实验ID映射到具体的模型配置，自动覆写上方的默认蓝图。
ABLATION_SETUPS = {
    # 实验 A: Baseline (Swin + Simple Decoder)
    'A': {
        'change_prior':           {'enabled': False},  # [A] 变化先验: 禁用
        'spatio_temporal_fusion': {'enabled': False},  # [A] 时空融合: 禁用
        'decoder':                {'type': 'standard'}, # [A] 解码器:   使用标准解码器
        'deep_supervision':       {'enabled': False},  # [A] 深度监督: 禁用
        'adaptive_loss_weight':   {'enabled': False},  # [A] 自适应权重: 禁用
    },
    # 实验 A_plus: A + GFU Decoder
    'A_plus': {
        'change_prior':           {'enabled': False},  # [A+] 变化先验: 禁用
        'spatio_temporal_fusion': {'enabled': False},  # [A+] 时空融合: 禁用
        'decoder':                {'type': 'gfu'},     # [A+] 解码器:   替换为 GFU (增量修改)
        'deep_supervision':       {'enabled': False},  # [A+] 深度监督: 禁用
        'adaptive_loss_weight':   {'enabled': False},  # [A+] 自适应权重: 禁用
    },
    # 实验 B: A + Spatio-Temporal Fusion
    'B': {
        'change_prior':           {'enabled': False},  # [B] 变化先验: 禁用
        'spatio_temporal_fusion': {'enabled': True},   # [B] 时空融合: 启用 (增量修改)
        'decoder':                {'type': 'standard'}, # [B] 解码器:   使用标准解码器
        'deep_supervision':       {'enabled': False},  # [B] 深度监督: 禁用
        'adaptive_loss_weight':   {'enabled': False},  # [B] 自适应权重: 禁用
    },
#-------------------------------------------------------------------------------------------
    # 实验 B1: A + Change Prior Branch (单独开启 Change Prior)
    'B1': {
        'change_prior': {'enabled': True},  # [B1] 变化先验: 启用 (单独开启)
        'spatio_temporal_fusion': {'enabled': False},  # [B1] 时空融合: 保持关闭
        'decoder': {'type': 'standard'},  # [B1] 解码器: 使用标准解码器
        'deep_supervision': {'enabled': False},  # [B1] 深度监督: 禁用
        'adaptive_loss_weight': {'enabled': False},  # [B1] 自适应权重: 禁用
    },

    # 实验 B2: A + GFU Decoder + CTAB+TAM (联合开启)
    'B2': {
        'change_prior': {'enabled': False},  # [B2] 变化先验: 禁用
        'spatio_temporal_fusion': {'enabled': True},  # [B2] 时空融合: 启用
        'decoder': {'type': 'gfu'},  # [B2] 解码器: GFU 解码器
        'deep_supervision': {'enabled': False},  # [B2] 深度监督: 禁用
        'adaptive_loss_weight': {'enabled': False},  # [B2] 自适应权重: 禁用
    },

    # 实验 B3: A + GFU Decoder + Change Prior (联合开启)
    'B3': {
        'change_prior': {'enabled': True},  # [B3] 变化先验: 启用
        'spatio_temporal_fusion': {'enabled': False},  # [B3] 时空融合: 禁用
        'decoder': {'type': 'gfu'},  # [B3] 解码器: GFU 解码器
        'deep_supervision': {'enabled': False},  # [B3] 深度监督: 禁用
        'adaptive_loss_weight': {'enabled': False},  # [B3] 自适应权重: 禁用
    },
#-------------------------------------------------------------------------------------------
    # 实验 C: B + Change Prior Branch
    'C': {
        'change_prior':           {'enabled': True},   # [C] 变化先验: 启用 (增量修改)
        'spatio_temporal_fusion': {'enabled': True},   # [C] 时空融合: 保持启用
        'decoder':                {'type': 'standard'}, # [C] 解码器:   使用标准解码器
        'deep_supervision':       {'enabled': False},  # [C] 深度监督: 禁用
        'adaptive_loss_weight':   {'enabled': False},  # [C] 自适应权重: 禁用
    },
    # 实验 D: C + GFU Decoder
    'D': {
        'change_prior':           {'enabled': True},   # [D] 变化先验: 保持启用
        'spatio_temporal_fusion': {'enabled': True},   # [D] 时空融合: 保持启用
        'decoder':                {'type': 'gfu'},     # [D] 解码器:   替换为 GFU (增量修改)
        'deep_supervision':       {'enabled': False},  # [D] 深度监督: 禁用
        'adaptive_loss_weight':   {'enabled': False},  # [D] 自适应权重: 禁用
    },
    # 实验 E: D + Deep Supervision
    'E': {
        'change_prior':           {'enabled': True},   # [E] 变化先验: 保持启用
        'spatio_temporal_fusion': {'enabled': True},   # [E] 时空融合: 保持启用
        'decoder':                {'type': 'gfu'},     # [E] 解码器:   保持 GFU
        'deep_supervision':       {'enabled': True},   # [E] 深度监督: 启用 (增量修改)
        'adaptive_loss_weight':   {'enabled': False},  # [E] 自适应权重: 禁用
    },
    # --- 消融实验方案新增 E_V2 ---

    'E_V2': {
        'change_prior': {'enabled': True},  # [E] 变化先验: 保持启用
        'spatio_temporal_fusion': {'enabled': True},  # [E] 时空融合: 保持启用
        'decoder': {'type': 'gfu'},  # [E] 解码器:   保持 GFU
        # 'deep_supervision':       {'enabled': True},
        'deep_supervision': {  # [E] 深度监督: 启用 (增量修改)
            'enabled': True,
            'heads': [
                {'stage': 'd3', 'weight': 0.1},
                {'stage': 'd2', 'weight': 0.1},
                {'stage': 'd1', 'weight': 0.1},
            ]
        },
        'adaptive_loss_weight': {'enabled': False},  # [E] 自适应权重: 禁用
    },


    # 实验 F: E + Adaptive Loss Weighting (Final Model)
    'F': {
        'change_prior':           {'enabled': True},   # [F] 变化先验: 保持启用
        'spatio_temporal_fusion': {'enabled': True},   # [F] 时空融合: 保持启用
        'decoder':                {'type': 'gfu'},     # [F] 解码器:   保持 GFU
        'deep_supervision':       {'enabled': True},   # [F] 深度监督: 保持启用
        'adaptive_loss_weight':   {'enabled': True},   # [F] 自适应权重: 启用 (增量修改)
    },
# ==================================================================
    # ✅ 新增 G 方案：理想的最终配置
    # =================================G方案综合E方案和F方案的优化=================================
    'G': {
        'change_prior':           {'enabled': True},   # [G] 变化先验: 启用，让模型学习变化特征
        'spatio_temporal_fusion': {'enabled': True},   # [G] 时空融合: 启用，聚合时间序列信息
        'decoder':                {'type': 'gfu'},     # [G] 解码器:   使用更强大的 GFU 解码器
        'deep_supervision':       {'enabled': True},   # [G] 深度监督: 启用，以辅助梯度回传
        'adaptive_loss_weight':   {'enabled': False},  # [G] 自适应权重: [核心修正] 禁用，避免F方案的训练崩溃问题，回归到E方案的稳定模式
    },
}
ABLATION_SETUPS['FULL'] = ABLATION_SETUPS['F']

# --- 根据当前实验ID，自动更新 MODEL_CONFIG (关键逻辑) ---
if CURRENT_EXPERIMENT_ID in ABLATION_SETUPS:
    for key, value in ABLATION_SETUPS[CURRENT_EXPERIMENT_ID].items():
        if key in MODEL_CONFIG and isinstance(MODEL_CONFIG[key], dict): MODEL_CONFIG[key].update(value)
        else: MODEL_CONFIG[key] = value
else:
    raise ValueError(f"CRITICAL ERROR: Experiment ID '{CURRENT_EXPERIMENT_ID}' not found in ABLATION_SETUPS.")


# ======================================================================================================
# ------------------------------  ✅ 4. 数据与训练超参数配置  ---------------------------------------
# ======================================================================================================
# --- 数据集参数 ---
NUM_CLASSES           = 7                               # 类别总数, 必须包含背景类。
NAME_CLASSES          = ['Background', 'Farmland', 'Forest', 'Grassland', 'Water', 'Artificial', 'Unused'] # 每个类别ID对应的名称, 顺序必须严格匹配, 用于日志和图表。
NUM_TIMESTEPS         = 4                               # 每个数据样本包含的时间序列影像数量 (e.g., 4个季节)。
INPUT_SHAPE           = [256, 256]                      # 输入网络图像的尺寸 [Height, Width]。
IN_CHANNELS           = 14                              # 输入图像的通道数 (e.g., 6 for RGBNIR, 14 for feature-engineered)。

# --- 训练控制 ---
EPOCHS                = 100                             # 训练总轮次。
SEED                  = 42                              # 全局随机种子，用于确保实验的可复现性。
CONTINUE_TRAINING     = False                           # 是否从断点处继续训练。若为 True  False , 必须提供有效的 'WEIGHTS_PATH'。
START_EPOCH           = 0                               # 训练起始轮次。若CONTINUE_TRAINING, 会自动计算；若从头训练, 保持为0。
WEIGHTS_PATH          = ""                              # 用于断点续练或加载预训练模型的权重文件路径。

# --- 优化器与学习率 ---
OPTIMIZER_TYPE        = 'adamw'                         # 优化器类型, 可选: 'adamw', 'sgd'。
INIT_LR               = 2e-4                            # 初始学习率 (会被下方的硬件特定配置覆盖)。
WEIGHT_DECAY          = 5e-4                            # 优化器的权重衰减系数 (L2正则化)。
ACCUMULATION_STEPS    = 1                               # 梯度累积步数。设为1表示不使用。用于在显存不足时模拟大Batch Size。

# --- 损失函数 ---
LOSS_CONFIG = {
    'type': 'WeightedJointLoss',                        # 使用的损失函数类的名称。
    'weights': {'w_ce': 0.5, 'w_focal': 0.5},            # 主损失中各种基础损失的组合权重, 推荐总和为1.0。
    'focal_gamma': 2.0,                                 # Focal Loss的核心参数, 用于调节难易样本的权重。
    'ignore_index': 255,                                # 计算损失时需要忽略的像素值 (通常用于未标注区域)。
    'class_weights': None,                              # 类别权重, 用于解决类别不平衡。格式为list, e.g., [0.1, 1.0, ...]。None表示不使用。
}

# --- 回调函数与保存策略 ---
EVAL_PERIOD           = 2                               # 模型评估周期 (每 x 轮在验证集上评估一次)。
SAVE_PERIOD           = 2                               # 模型权重保存周期 (每 x 轮保存一次)。
EARLY_STOPPING_CONFIG = {'enabled': True, 'patience': 25, 'delta': 0.0001} # 早停策略: 'patience'轮val_loss无改善则停止; 'delta'为改善的最小阈值。

# --- 数据增强与采样策略 ---
AUGMENTATION_CONFIG   = {'enabled': True, 'prob': 0.5}   # 数据增强开关与施加概率。
OVERSAMPLING_CONFIG   = {'enabled': False, 'factors': {3: 2, 6: 3}} # 类别过采样配置, key: class_id, value: 采样倍率。
# 添加一个if语句，当运行G方案时，再将其改为True
if CURRENT_EXPERIMENT_ID == 'G':
    OVERSAMPLING_CONFIG['enabled'] = True

# ======================================================================================================
# ------------------------------  ✅ 5. 硬件与路径特定配置  -----------------------------------------
# ======================================================================================================
# --- 手动指定GPU类型以选择预设配置 ---
GPU_TYPE_MANUAL_SET   = '4090D'                          # 手动指定当前使用的硬件环境: 'A800', '4090D', 或 'other'。
MarkData='Sentinel2'
# --- (A) 默认配置 (当GPU_TYPE_MANUAL_SET为'other'或未匹配时生效) ---
BATCH_SIZE            = 8                               # 每张GPU的批处理大小。
NUM_WORKERS           = 8                               # 训练数据加载器的工作进程数。
VALIDATION_WORKERS    = 8                               # 验证数据加载器的工作进程数。
VOCDEVKIT_PATH        = "" # 数据集的默认根目录。

# --- (B) 根据GPU类型覆写配置 ---
if GPU_TYPE_MANUAL_SET == 'A800':
    BATCH_SIZE            = 64
    NUM_WORKERS           = 14
    VALIDATION_WORKERS    = 14
    VOCDEVKIT_PATH        = "/share/home/7120220074/DataSet/Landsat8_2020_Dataset_V2"
    INIT_LR               = 2e-4
elif GPU_TYPE_MANUAL_SET == '4090D':
    # 针对4090D的优化配置
    BATCH_SIZE            = 8
    NUM_WORKERS           = 4
    VALIDATION_WORKERS    = 4
    VOCDEVKIT_PATH        = "G:/wsl/datasets/Landsat8_2020_Dataset_V2"
    # "D:/wsl/Landsat5_2010_Dataset_ALL"   D:\wsl\Sentinel2_2020_Dataset_V3   "G:/wsl/datasets/Landsat8_2020_Dataset_V2"
    # VOCDEVKIT_PATH        = "D:\wsl\Landsat8_2020_Dataset_ALL"   #预测时使用的地址，预测全部代码

    INIT_LR               = 5e-5

# --- 根据IN_CHANNELS自动确定LMDB数据库路径 (避免硬编码错误) ---
LMDB_DIR_SUFFIX       = f"_{IN_CHANNELS}ch_zerocopy"
LMDB_TRAIN_PATH       = os.path.join(VOCDEVKIT_PATH, f"train_lmdb{LMDB_DIR_SUFFIX}")
LMDB_VAL_PATH         = os.path.join(VOCDEVKIT_PATH, f"val_lmdb{LMDB_DIR_SUFFIX}")

# --- 训练过程全局开关 ---
CUDA                  = True                            # 是否使用CUDA进行GPU训练。
EVAL_FLAG             = True                            # 是否在训练期间启用验证评估。
VISUALIZATION_FLAG    = False                           # 是否在验证时生成混淆矩阵等可视化图片 (通常在最终评估时开启)。

# ======================================================================================================
# -----------------------------  ✅ 6. 最终配置确认与打印  ----------------------------------------
# ======================================================================================================
# [核心修复] 将打印逻辑封装到函数中，以避免被数据加载的子进程重复调用。
def log_final_config():
    """
    在脚本启动时打印最终生效的核心配置，方便确认。
    此函数应仅从主进程调用一次。
    """
    # 只在主进程打印
    if 'RANK' not in os.environ or os.environ['RANK'] == '0':
        print("\n" + "="*70)
        print(f"✅ Final Configuration Loaded for Experiment ID: '{CURRENT_EXPERIMENT_ID}'")
        print("="*70)
        print(f"  - Change Prior Branch:       {'✅ Enabled' if MODEL_CONFIG['change_prior']['enabled'] else '❌ Disabled'}")
        print(f"  - Spatio-Temporal Fusion:    {'✅ Enabled' if MODEL_CONFIG['spatio_temporal_fusion']['enabled'] else '❌ Disabled'}")
        print(f"  - Decoder Type:              {MODEL_CONFIG['decoder']['type'].upper()}")
        print(f"  - Deep Supervision:          {'✅ Enabled' if MODEL_CONFIG['deep_supervision']['enabled'] else '❌ Disabled'}")
        print(f"  - Adaptive Loss Weighting:   {'✅ Enabled' if MODEL_CONFIG['adaptive_loss_weight']['enabled'] else '❌ Disabled'}")
        print("-" * 70)
        print(f"  - Hardware Profile:          {GPU_TYPE_MANUAL_SET}")
        print(f"  - Batch Size (per GPU):      {BATCH_SIZE}")
        print(f"  - Initial Learning Rate:     {INIT_LR}")
        print(f"  - Dataset Path:              {VOCDEVKIT_PATH}")
        print(f"  - Train DB Path:             {LMDB_TRAIN_PATH}")
        print("="*70 + "\n", flush=True) # 使用 flush=True 确保信息立即显示


