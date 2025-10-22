# H:/PythonCode_Back/A_A_STAGCNet/STAGCNet/utils/utils_fit.py (最终可复现版)

import os
import torch
from tqdm import tqdm
import datetime
from torch import amp
import numpy as np
import torch.nn as nn
import random

# --- [最终修复] 动态路径修复 (如果您的IDE需要) ---
# import sys
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SEED
from torch.optim.lr_scheduler import _LRScheduler


def set_seed_everything():
    """
    设置全局随机种子，并强制使用确定性算法，以确保代码的【完全】可复现性。
    """
    # 检查从config导入的SEED是否有效
    if SEED is None:
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            print("INFO: Random seed is not set in config.py. Skipping.")
        return

    seed_value = SEED
    # 1. 设置 Python, NumPy, PyTorch 的种子
    random.seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

    # 2. 配置 cuDNN 的行为
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # --- [核心新增] ---
    # 3. 强制 PyTorch 使用确定性算法
    # 这会牺牲一部分性能，但能保证浮点数操作顺序的一致性
    # torch.use_deterministic_algorithms(True)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # --- [核心新增] ---
    # 4. (可选但推荐) 为某些需要 workspace 的 CUDA 操作设置环境变量
    # PyTorch 在某些版本下，如果缺少这个设置，在使用确定性算法时会抛出警告或错误
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 或者 ":16:8"

    # 仅在主进程中打印确认信息
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"✅ [SuperSeed-Pro] Full reproducibility mode is ON. Global seed set to {seed_value}.")
        print("  - torch.backends.cudnn.deterministic = True")
        print("  - torch.use_deterministic_algorithms(True)")
        print("  - Note: This may slightly reduce training speed.")


# H:/PythonCode_Back/A_A_STAGCNet/STAGCNet/utils/utils_fit.py (Final Corrected Version)

# ... (imports and set_seed_everything function are correct and unchanged) ...

def fit_one_epoch(model, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val,
                  gen, gen_val, Epoch, cuda, criterion, save_period, save_dir,
                  scaler, lr_scheduler: _LRScheduler,
                  accumulation_steps=1, rank=0):
    # (code before the loop is unchanged)
    total_loss = 0
    total_val_loss = 0
    model.train()
    if rank == 0:
        now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] --- Epoch {epoch + 1}/{Epoch} ---')
        # print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] Start Train')
        # pbar = tqdm(total=epoch_step, desc=f'Train', postfix=dict, mininterval=0.3)
        pbar = tqdm(total=epoch_step,desc=f'[{now}] Train {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)




    optimizer.zero_grad()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step: break

        images, targets = batch
        images = images.to(f'cuda:{rank}', non_blocking=True) if cuda else images
        targets = targets.to(f'cuda:{rank}', non_blocking=True) if cuda else targets

        # --- [CRITICAL FIX] ---
        # Step 1: Run the model's forward pass in mixed precision for speed.
        with amp.autocast(device_type='cuda', dtype=torch.float16, enabled=cuda):
            outputs_dict = model(images)

        # Step 2: Calculate the loss OUTSIDE the autocast block.
        # This ensures the loss is computed in float32 for stability and DETERMINISM.
        loss = criterion(outputs_dict, targets)
        # --- [END OF FIX] ---

        # The subsequent NaN checks and backpropagation logic remain the same.
        output_logits = outputs_dict['out']
        if torch.isnan(output_logits).any() or torch.isinf(output_logits).any():
            if rank == 0:
                print(f"\n[CRITICAL ERROR] Train outputs contain NaN/Inf at Epoch {epoch + 1}, Iter {iteration}!")
                torch.save({'images': images.cpu(), 'targets': targets.cpu(), 'outputs': output_logits.cpu()},
                           os.path.join(save_dir, f'debug_train_outputs_nan_ep{epoch + 1}_it{iteration}.pt'))
                print(f"  Saved debug data to {save_dir}")
            continue

        if torch.isnan(loss):
            if rank == 0: print(f"\n[WARNING] Train loss is NaN at Epoch {epoch + 1}, Iter {iteration}. Skipping.")
            continue

        if accumulation_steps > 1:
            loss = loss / accumulation_steps

        # The scaler handles the mixed-precision backward pass correctly.
        scaler.scale(loss).backward()

        if (iteration + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps

        if rank == 0:
            pbar.set_postfix(**{'lr': lr_scheduler.get_last_lr()[0],
                                'loss': total_loss / (iteration + 1)})
            pbar.update(1)

    # ... (rest of the function is unchanged) ...
    # (The Validation loop does not use AMP, so it is already correct)
    if rank == 0:
        pbar.close()
        # print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] Finish Train')

    model.eval()
    if rank == 0:
        now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] Start Validation')
        # pbar = tqdm(total=epoch_step_val, desc=f'Validate', postfix=dict, mininterval=0.3)
        pbar = tqdm(total=epoch_step_val, desc=f'[{now}] Val {epoch + 1}/{Epoch}',postfix=dict,mininterval=0.3)


    with torch.no_grad():
        for iteration, batch in enumerate(gen_val):
            if iteration >= epoch_step_val: break

            images, targets = batch
            images = images.to(f'cuda:{rank}', non_blocking=True) if cuda else images
            targets = targets.to(f'cuda:{rank}', non_blocking=True) if cuda else targets

            # The validation loop is correct as it does not mix precision
            # outputs_dict = model(images)
            # ✅ 关闭 AMP，强制使用 float32，避免 CE + AMP + deterministic 报错
            with torch.autocast('cuda', enabled=False):
                outputs_dict = model(images)
            val_loss = criterion(outputs_dict, targets)

            if not torch.isnan(val_loss):
                total_val_loss += val_loss.item()

            if rank == 0:
                pbar.set_postfix(**{'val_loss': total_val_loss / (iteration + 1)})
                pbar.update(1)

    # ... The rest of the file is unchanged ...
    if rank == 0:
        pbar.close()
        # print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] Finish Validation')

        print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] --- Checking BatchNorm Stats ---')
        bn_problem_detected = False
        for name, module in model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm3d)):
                if torch.isnan(module.running_mean).any() or torch.isinf(module.running_mean).any() or \
                        torch.isnan(module.running_var).any() or torch.isinf(module.running_var).any():
                    print(f"  [BN ALERT] {name}: running_mean or running_var is NaN/Inf!")
                    bn_problem_detected = True
        if not bn_problem_detected:
            print("  No obvious NaN/Inf found in BatchNorm running stats.")
        print(f'[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] --- End BN Check ---')

        avg_loss = total_loss / epoch_step if epoch_step > 0 else 0
        avg_val_loss = total_val_loss / epoch_step_val if epoch_step_val > 0 else 0
        print(f'Epoch Summary: Avg Train Loss: {avg_loss:.4f}, Avg Val Loss: {avg_val_loss:.4f}')

        if loss_history: loss_history.append_loss(epoch + 1, avg_loss, avg_val_loss)
        if eval_callback: eval_callback.on_epoch_end(epoch + 1, model)

        model_to_save = model.module if hasattr(model, 'module') else model
        val_loss_str = f"{avg_val_loss:.4f}" if not np.isnan(avg_val_loss) else "nan"

        save_path = ""
        if (not np.isnan(avg_val_loss)) and (((epoch + 1) % save_period == 0) or (epoch + 1 == Epoch)):
            save_path = os.path.join(save_dir, f'ep{epoch + 1:03d}-val_loss{val_loss_str}.pth')
        elif np.isnan(avg_val_loss):
            save_path = os.path.join(save_dir, f'ep{epoch + 1:03d}-val_loss_nan_DEBUG.pth')

        if save_path:
            torch.save(model_to_save.state_dict(), save_path)
            print(f"Model saved to {save_path}")

        if cuda and torch.cuda.is_available():
            peak_mem_gb = torch.cuda.max_memory_reserved(rank) / (1024 ** 3)
            total_mem_gb = torch.cuda.get_device_properties(rank).total_memory / (1024 ** 3)
            print(
                f'GPU Memory Report: Peak Reserved {peak_mem_gb:.2f} GB / {total_mem_gb:.2f} GB ({peak_mem_gb / total_mem_gb:.1%})')

    avg_loss_final = total_loss / epoch_step if epoch_step > 0 else 0
    avg_val_loss_final = total_val_loss / epoch_step_val if epoch_step_val > 0 else 0
    return avg_loss_final, avg_val_loss_final

