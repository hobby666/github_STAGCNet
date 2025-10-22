# utils/utils_metrics.py (最终版，集成 Kappa 和 F1-Score)

import numpy as np
import os
from PIL import Image


def fast_hist(a, b, n):
    """
    计算混淆矩阵
    a: 展平的真实标签 (H*W,)
    b: 展平的预测结果 (H*W,)
    n: 类别数
    """
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)


def per_class_iu(hist):
    """计算每个类别的IoU"""
    # np.maximum 防止分母为0
    return np.diag(hist) / np.maximum((hist.sum(1) + hist.sum(0) - np.diag(hist)), 1)


def per_class_pa_recall(hist):
    """计算每个类别的像素准确率 (等同于召回率/Producer's Accuracy)"""
    return np.diag(hist) / np.maximum(hist.sum(1), 1)


def per_class_precision(hist):
    """计算每个类别的精确率 (等同于User's Accuracy)"""
    return np.diag(hist) / np.maximum(hist.sum(0), 1)


def per_accuracy(hist):
    """计算总体像素准确率 (OA, Overall Accuracy)"""
    return np.sum(np.diag(hist)) / np.maximum(np.sum(hist), 1)


# [核心修改] 启用 Kappa 系数计算函数
def kappa_coefficient(hist):
    """
    根据混淆矩阵计算Kappa系数。
    """
    total_pixels = np.sum(hist)
    if total_pixels == 0:
        return 0 # 避免除零错误
    po = per_accuracy(hist)
    sum_rows = np.sum(hist, axis=1)
    sum_cols = np.sum(hist, axis=0)
    pe = np.sum(sum_rows * sum_cols) / (total_pixels * total_pixels)
    kappa = (po - pe) / (1 - pe + 1e-8)  # 加一个极小值防止分母为0
    return kappa


# [核心修改] 新增 F1-Score 计算函数
def per_class_f1_score(precision, recall):
    """
    根据精确率和召回率计算F1分数。
    """
    # 加一个极小值防止分母为0
    return 2 * (precision * recall) / np.maximum(precision + recall, 1e-8)


def compute_mIoU_from_arrays(preds, gts, num_classes):
    """
    [高性能版] 直接从numpy数组列表中计算所有指标。
    """
    hist = np.zeros((num_classes, num_classes))

    for lp, lt in zip(preds, gts):
        hist += fast_hist(lt.flatten(), lp.flatten(), num_classes)

    IoUs = per_class_iu(hist)
    PA_Recall = per_class_pa_recall(hist)
    Precision = per_class_precision(hist)
    Accuracy = per_accuracy(hist)
    Kappa = kappa_coefficient(hist) # [核心修改] 计算Kappa
    F1 = per_class_f1_score(Precision, PA_Recall) # [核心修改] 计算F1

    # 计算平均指标 (使用nanmean忽略NaN值)
    mIoU = np.nanmean(IoUs)
    mPA = np.nanmean(PA_Recall)
    mPrecision = np.nanmean(Precision)
    mF1 = np.nanmean(F1) # [核心修改] 计算mF1

    # [核心修改] 返回所有详细指标
    return hist, mIoU, mPA, mPrecision, mF1, Accuracy, Kappa, IoUs, PA_Recall, Precision, F1


def compute_mIoU(gt_dir, pred_dir, image_ids, num_classes, name_classes=None):
    """
    计算mIoU, mPA, Accuracy等指标 (从文件中读取)
    """
    hist = np.zeros((num_classes, num_classes))

    gt_imgs = [os.path.join(gt_dir, x + ".png") for x in image_ids]
    pred_imgs = [os.path.join(pred_dir, x + ".png") for x in image_ids]

    for ind in range(len(gt_imgs)):
        try:
            pred = np.array(Image.open(pred_imgs[ind]))
            label = np.array(Image.open(gt_imgs[ind]))
        except Exception as e:
            print(f"无法读取图片 {pred_imgs[ind]} 或 {gt_imgs[ind]}: {e}")
            continue

        if len(label.flatten()) != len(pred.flatten()):
            print(f'尺寸不匹配，跳过: {gt_imgs[ind]} 和 {pred_imgs[ind]}')
            continue

        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)

    # (这部分与上面的函数重复，保持其独立性)
    IoUs = per_class_iu(hist)
    PA_Recall = per_class_pa_recall(hist)
    Precision = per_class_precision(hist)
    Accuracy = per_accuracy(hist)
    Kappa = kappa_coefficient(hist)
    F1 = per_class_f1_score(Precision, PA_Recall)

    mIoU = np.nanmean(IoUs)
    mPA = np.nanmean(PA_Recall)
    mPrecision = np.nanmean(Precision)
    mF1 = np.nanmean(F1)

    return hist, mIoU, mPA, mPrecision, mF1, Accuracy, Kappa, IoUs, PA_Recall, Precision, F1