# train.py (最终修正版 - 修复 DataLoader worker 种子范围问题)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
warnings.filterwarnings("ignore", message=".*nll_loss2d_forward_out_cuda_template.*")


import shutil, datetime, torch, torch.nn as nn, torch.optim as optim
import numpy as np, random, json, inspect

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import config as cfg
from config import log_final_config

from nets.st_net import st_net
from utils.dataloader import SpatioTemporalDataset, spatio_temporal_collate
from utils.utils_fit import fit_one_epoch, set_seed_everything
from utils.losses import WeightedJointLoss
from utils.callbacks import LossHistory, EvalCallback, EarlyStopping


# --- [核心修改] 修复种子范围问题 ---
def seed_worker(worker_id):
    """
    为 DataLoader 的每个 worker 设置独立的、可复现的种子。
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info:
        # Pytorch的 worker_info.seed 可能返回一个64位的长整数
        # 而 numpy.random.seed 和 random.seed 需要32位的种子
        # 因此，使用模运算将其约束在 32-bit 范围内
        worker_seed = worker_info.seed % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)


def save_config_to_log(log_dir, config_module):
    # 此函数无需修改
    config_path_verbatim = os.path.join(log_dir, 'config_verbatim.py')
    config_path_json = os.path.join(log_dir, 'config_final.json')
    try:
        shutil.copy(inspect.getfile(config_module), config_path_verbatim)
        final_config = {
            k: v for k, v in vars(config_module).items()
            if not k.startswith('__') and not inspect.ismodule(v) and not inspect.isfunction(v)
        }
        with open(config_path_json, 'w', encoding='utf-8') as f:
            json.dump(final_config, f, indent=4, default=lambda o: '<not serializable>')
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            pass
    except Exception as e:
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            print(f"WARNING: Could not save config files. Error: {e}")


def cleanup_pycache(root_dir='.'):
    # 此函数无需修改
    for root, dirs, _ in os.walk(root_dir):
        if "__pycache__" in dirs:
            pycache_path = os.path.join(root, "__pycache__")
            shutil.rmtree(pycache_path)


def ddp_setup():
    # 此函数无需修改
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def main():
    # (main 函数的其余部分保持不变, 无需修改)
    is_ddp = 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1
    rank = int(os.environ.get("LOCAL_RANK", 0))

    if rank == 0:
        log_final_config()

    if is_ddp: ddp_setup()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    set_seed_everything()

    g = None
    if cfg.SEED is not None:
        g = torch.Generator()
        g.manual_seed(cfg.SEED)

    if rank == 0:
        print(f"INFO: Hardware: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        print(f"INFO: Effective Batch Size: {cfg.BATCH_SIZE * (int(os.environ.get('WORLD_SIZE', 1)))}")
        print(f"INFO: DDP mode: {'Enabled' if is_ddp else 'Disabled'}")

    log_dir = None
    if rank == 0:
        now = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        # log_dir = os.path.join('logs', f"{now}_{cfg.CURRENT_EXPERIMENT_ID}_{cfg.MarkData}_{'DDP' if is_ddp else 'SingleGPU'}")
        log_dir = os.path.join('logs', f"{now}_{cfg.CURRENT_EXPERIMENT_ID}_{cfg.MarkData}")

        os.makedirs(log_dir, exist_ok=True)
        save_config_to_log(log_dir, cfg)

    if is_ddp: dist.barrier()

    if rank == 0: print("\nInitializing datasets...")
    train_dataset = SpatioTemporalDataset(cfg.LMDB_TRAIN_PATH, cfg.INPUT_SHAPE, cfg.NUM_CLASSES, True,
                                          num_timesteps=cfg.NUM_TIMESTEPS, aug_config=cfg.AUGMENTATION_CONFIG,
                                          oversampling_config=cfg.OVERSAMPLING_CONFIG)
    val_dataset = SpatioTemporalDataset(cfg.LMDB_VAL_PATH, cfg.INPUT_SHAPE, cfg.NUM_CLASSES, False,
                                        num_timesteps=cfg.NUM_TIMESTEPS)

    train_sampler = DistributedSampler(train_dataset) if is_ddp else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_ddp else None

    train_loader = DataLoader(train_dataset, cfg.BATCH_SIZE, shuffle=(train_sampler is None),
                              num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True,
                              collate_fn=spatio_temporal_collate, sampler=train_sampler,
                              worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_dataset, cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.VALIDATION_WORKERS,
                            pin_memory=True, drop_last=True, collate_fn=spatio_temporal_collate, sampler=val_sampler,
                            worker_init_fn=seed_worker, generator=g)

    if rank == 0: print("Initializing model...")
    model = st_net(num_classes=cfg.NUM_CLASSES, in_channels=cfg.IN_CHANNELS, num_timesteps=cfg.NUM_TIMESTEPS,
                   config=cfg.MODEL_CONFIG).to(device)

    if cfg.CONTINUE_TRAINING and os.path.exists(cfg.WEIGHTS_PATH):
        if rank == 0: print(f"INFO: Loading weights from: {cfg.WEIGHTS_PATH}")
        model_to_load = model.module if hasattr(model, 'module') else model
        state_dict = torch.load(cfg.WEIGHTS_PATH, map_location=device)
        model_to_load.load_state_dict(state_dict, strict=False)

    if is_ddp:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    elif torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    if rank == 0: print("Initializing optimizer and loss function...")
    criterion = WeightedJointLoss(cfg.LOSS_CONFIG, cfg.MODEL_CONFIG).to(device)
    optimizer = optim.AdamW(model.parameters(), cfg.INIT_LR, weight_decay=cfg.WEIGHT_DECAY)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=cfg.INIT_LR * 0.01)
    scaler = torch.amp.GradScaler(enabled=cfg.CUDA)

    if cfg.START_EPOCH > 0:
        for _ in range(cfg.START_EPOCH): lr_scheduler.step()

    loss_history = eval_callback = early_stopping = None
    if rank == 0:
        print("Initializing callbacks...")
        loss_history = LossHistory(log_dir)
        eval_callback = EvalCallback(model, val_loader, cfg.NUM_CLASSES, log_dir, cfg.CUDA, cfg.NAME_CLASSES,
                                     cfg.EVAL_FLAG, cfg.EVAL_PERIOD, cfg.VISUALIZATION_FLAG)
        if cfg.EARLY_STOPPING_CONFIG['enabled']:
            es_conf = cfg.EARLY_STOPPING_CONFIG
            early_stopping = EarlyStopping(patience=es_conf['patience'], verbose=True,
                                           path=os.path.join(log_dir, 'best_epoch_weights.pth'))

    if rank == 0: print("\n" + "=" * 25 + " Starting Training " + "=" * 25)
    for epoch in range(cfg.START_EPOCH, cfg.EPOCHS):
        if is_ddp: train_loader.sampler.set_epoch(epoch)
        avg_loss, avg_val_loss = fit_one_epoch(model, loss_history, eval_callback, optimizer, epoch, len(train_loader),
                                               len(val_loader), train_loader, val_loader, cfg.EPOCHS, cfg.CUDA,
                                               criterion, cfg.SAVE_PERIOD, log_dir, scaler, lr_scheduler,
                                               cfg.ACCUMULATION_STEPS, rank)
        if rank == 0 and early_stopping and early_stopping(avg_val_loss, model):
            print("Early stopping triggered.")
            break
        lr_scheduler.step()
        if is_ddp: dist.barrier()

    if is_ddp: dist.destroy_process_group()
    if rank == 0: print("\n" + "=" * 27 + " Training Finished " + "=" * 27 + "\n")


if __name__ == "__main__":
    if 'LOCAL_RANK' not in os.environ or os.environ['LOCAL_RANK'] == '0':
        print("=" * 20 + " Initializing Environment " + "=" * 20)
        print("INFO: Cleaning up __pycache__ folders before run...")
        cleanup_pycache()
        print("INFO: __pycache__ cleanup complete.")
        print("=" * 58 + "\n")
    main()
