# utils/callbacks.py (最终完善版：适配字典输出，保留所有优秀功能)

import os
import torch
import datetime
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import scipy.signal

from .utils_metrics import compute_mIoU_from_arrays


def show_results(log_dir, hist, IoUs, PA_Recall, Precision, name_classes):
    """
    [已保留] 可视化指标并保存为图片。
    生成归一化混淆矩阵图和每类别的IoU、Precision、Recall条形图。
    """
    # ... (此函数代码完全来自您的版本，无任何改动) ...
    fig_cm, ax_cm = plt.subplots(figsize=(12, 10))
    hist_normalized = hist.astype('float') / np.maximum(hist.sum(axis=1)[:, np.newaxis], 1)
    im = ax_cm.imshow(hist_normalized, cmap='Blues')
    cbar = ax_cm.figure.colorbar(im, ax=ax_cm)
    cbar.ax.set_ylabel("Prediction Confidence", rotation=-90, va="bottom")
    ax_cm.set_xticks(np.arange(len(name_classes)))
    ax_cm.set_yticks(np.arange(len(name_classes)))
    ax_cm.set_xticklabels(name_classes, rotation=45, ha="right")
    ax_cm.set_yticklabels(name_classes)
    for i in range(len(name_classes)):
        for j in range(len(name_classes)):
            color = "white" if hist_normalized[i, j] > 0.5 else "black"
            ax_cm.text(j, i, f"{hist_normalized[i, j]:.2f}", ha="center", va="center", color=color)
    ax_cm.set_title("Normalized Confusion Matrix (Semantic Classes)")
    ax_cm.set_ylabel("True Label")
    ax_cm.set_xlabel("Predicted Label")
    fig_cm.tight_layout()
    plt.savefig(os.path.join(log_dir, "confusion_matrix.png"))
    plt.close(fig_cm)

    fig_metrics, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 18))
    x = np.arange(len(name_classes))
    width = 0.5
    ax1.bar(x, IoUs * 100, width, label='IoU', color='royalblue')
    ax1.set_ylabel('IoU (%)')
    ax1.set_title('Intersection over Union per Class')
    ax1.set_xticks(x)
    ax1.set_xticklabels(name_classes, rotation=45, ha="right")
    ax1.legend()
    ax2.bar(x, Precision * 100, width, label='Precision', color='seagreen')
    ax2.set_ylabel('Precision (%)')
    ax2.set_title('Precision per Class')
    ax2.set_xticks(x)
    ax2.set_xticklabels(name_classes, rotation=45, ha="right")
    ax2.legend()
    ax3.bar(x, PA_Recall * 100, width, label='Recall (PA)', color='coral')
    ax3.set_ylabel('Recall (%)')
    ax3.set_title('Recall (Pixel Accuracy) per Class')
    ax3.set_xticks(x)
    ax3.set_xticklabels(name_classes, rotation=45, ha="right")
    ax3.legend()
    fig_metrics.tight_layout()
    plt.savefig(os.path.join(log_dir, "metrics_per_class.png"))
    plt.close(fig_metrics)


class LossHistory():
    """
    [已保留] 记录和绘制损失曲线的类。
    功能健全，无需改动。
    """

    # ... (此类代码完全来自您的版本，无任何改动) ...
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

    def append_loss(self, epoch, loss, val_loss):
        if np.isnan(loss) or np.isnan(val_loss):
            print(f"Warning: NaN detected in losses at epoch {epoch}. Skipping logging for this epoch.")
            return
        self.losses.append(loss)
        self.val_loss.append(val_loss)
        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss) + "\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(str(val_loss) + "\n")
        self.writer.add_scalar('Loss/train', loss, epoch)
        self.writer.add_scalar('Loss/validation', val_loss, epoch)
        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))
        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth=2, label='train loss')
        plt.plot(iters, self.val_loss, 'coral', linewidth=2, label='val loss')
        try:
            if len(self.losses) > 5:
                num = 5 if len(self.losses) < 25 else 15
                plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle='--', linewidth=2,
                         label='smooth train loss')
                plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle='--',
                         linewidth=2, label='smooth val loss')
        except:
            pass
        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend(loc="upper right")
        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))
        plt.cla()
        plt.close("all")


class EarlyStopping:
    """
    [已保留] 早停机制类。
    功能健全，能正确处理NaN，无需改动。
    """

    # ... (此类代码完全来自您的版本，无任何改动) ...
    def __init__(self, patience=7, verbose=True, delta=0, path='best_epoch_weights.pth', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        if np.isnan(val_loss):
            self.early_stop = True
            self.trace_func(f"Validation loss is NaN. Stopping training.")
            return True
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose: self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
        return self.early_stop

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model to {self.path} ...')
        model_to_save = model.module if hasattr(model, 'module') else model
        torch.save(model_to_save.state_dict(), self.path)
        self.val_loss_min = val_loss


class EvalCallback():
    """
    [核心修改] 评估回调类。
    - on_epoch_end 方法已更新，以处理模型输出为字典的情况。
    - 其余所有专业的日志记录和指标计算功能均被完整保留。
    """

    def __init__(self, net, val_loader, num_classes, log_dir, cuda, name_classes,
                 eval_flag=True, period=1, visualization_flag=False):
        # ... (初始化代码完全来自您的版本，无任何改动) ...
        self.net = net
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.log_dir = log_dir
        self.cuda = cuda
        self.name_classes_full = name_classes
        self.name_classes_semantic = name_classes[1:] if len(name_classes) > 1 else name_classes
        self.eval_flag = eval_flag
        self.period = period
        self.visualization_flag = visualization_flag
        self.mious = [0]
        self.epoches = [0]
        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(str(0) + "\n")

    def on_epoch_end(self, epoch, model_eval):
        if not (epoch % self.period == 0 and self.eval_flag):
            return

        self.net = model_eval
        print("\nStarting evaluation on validation set...")

        gts, preds = [], []
        with torch.no_grad():
            model_to_eval = model_eval.module if hasattr(model_eval, 'module') else model_eval
            for img_cubes, gt_maps in tqdm(self.val_loader, desc="Model Inference"):
                img_cubes = img_cubes.to("cuda" if self.cuda else "cpu", non_blocking=True)

                pr_output = model_to_eval(img_cubes)
                if isinstance(pr_output, dict):
                    pr_logits = pr_output['out']
                else:
                    pr_logits = pr_output

                pr_maps = torch.argmax(pr_logits, 1).cpu().numpy()
                preds.extend(pr_maps)
                gts.extend(gt_maps.numpy())

        print("Inference complete, calculating metrics in memory...")
        hist, _, _, _, mF1, Accuracy, Kappa, IoUs, PA_Recall, Precision, F1 = compute_mIoU_from_arrays(
            preds, gts, self.num_classes
        )
        print("Metrics calculation complete.")

        mIoU_semantic = np.nanmean(IoUs[1:])
        mPA_semantic = np.nanmean(PA_Recall[1:])
        mPrecision_semantic = np.nanmean(Precision[1:])
        mF1_semantic = np.nanmean(F1[1:])

        self.mious.append(mIoU_semantic)
        self.epoches.append(epoch)
        with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
            f.write(f"{mIoU_semantic}\n")

        with open(os.path.join(self.log_dir, "Result.txt"), 'a', encoding='utf-8') as f:
            time_str = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime(
                '%Y-%m-%d %H:%M:%S')
            # -------------------- [修改 1 在这里] --------------------
            result_str = f"[{time_str}] Epoch {epoch:03d} | OA: {Accuracy * 100:.2f}% | Kappa: {Kappa:.4f} | mIoU (semantic): {mIoU_semantic * 100:.2f}% | mF1 (semantic): {mF1_semantic * 100:.2f}% | mPA (semantic): {mPA_semantic * 100:.2f}% | mPrecision (semantic): {mPrecision_semantic * 100:.2f}%\n"
            f.write(result_str)
            print(f"\n{result_str.strip()}")

        # -------------------- [修改 2 在这里] --------------------
        with open(os.path.join(self.log_dir, "Result_Class.txt"), 'a', encoding='utf-8') as f:
            time_str = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime(
                '%Y-%m-%d %H:%M:%S')
            f.write(f"[{time_str}] Epoch: {epoch}\n")

            for i, class_name in enumerate(self.name_classes_full):
                class_result_str = (
                    f"===> {class_name:<12} | IoU: {IoUs[i] * 100:.2f}% | F1: {F1[i] * 100:.2f}% | "
                    f"Recall(PA): {PA_Recall[i] * 100:.2f}% | Precision: {Precision[i] * 100:.2f}%\n"
                )
                f.write(class_result_str)

            f.write("-" * 80 + "\n")

        plt.figure()
        plt.plot(self.epoches, self.mious, 'red', linewidth=2, label='val mIoU (semantic)')
        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('mIoU')
        plt.title('Validation mIoU Curve (Semantic Classes)')
        plt.legend(loc="upper left")
        plt.savefig(os.path.join(self.log_dir, "epoch_miou.png"))
        plt.close("all")

        if self.visualization_flag:
            print("Generating evaluation charts (confusion matrix, per-class metrics)...")
            show_results(self.log_dir, hist[1:, 1:], IoUs[1:], PA_Recall[1:], Precision[1:], self.name_classes_semantic)
            print("Evaluation charts saved.")
