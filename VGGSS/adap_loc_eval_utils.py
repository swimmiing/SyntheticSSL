import torch
import numpy as np
from typing import List, Tuple, Dict
from sklearn import metrics


class Evaluator(object):
    def __init__(self) -> None:
        """
        Initialize the adaptive localization evaluator.
        """
        super(Evaluator, self).__init__()
        self.ciou = []
        self.ciou_adap = []
        self.metrics = ['cIoU', 'AUC','cIoU_adap', 'AUC_adap']

    def cal_CIOU(self, infer, gtmap, thr):
        infer_map = torch.zeros_like(gtmap)
        infer_map[infer >= thr] = 1
        ciou = (infer_map * gtmap).sum(-2).sum(-1) / (gtmap.sum(-2).sum(-1) + (infer_map * (gtmap == 0)).sum(-2).sum(-1))

        self.ciou.append(ciou.detach().cpu())

        return ciou.detach().cpu()

    def cal_CIOU_adap(self, infer, gtmap):
        gt_nums = gtmap.sum()
        infer_map = torch.zeros_like(gtmap)
        gt_nums = int(infer.shape[0] * infer.shape[1]) // 2 if int(gt_nums) == 0 else gt_nums

        thr = np.sort(infer.flatten().detach().cpu().numpy())[int(infer.shape[0] * infer.shape[1])-int(gt_nums)]

        infer_map[infer >= thr] = 1
        ciou = (infer_map * gtmap).sum(-2).sum(-1) / (gtmap.sum(-2).sum(-1) + (infer_map * (gtmap == 0)).sum(-2).sum(-1))
        self.ciou_adap.append(ciou.detach().cpu())

    def evaluate_batch(self, pred: torch.Tensor, target: torch.Tensor, thr: List[float] = None) -> None:
        """
        Evaluate a batch of predictions against ground truth.

        Args:
            pred (torch.Tensor): Model predictions.
            target (torch.Tensor): Ground truth.
            thr (List[float], optional): List of thresholds. If None, calculate threshold as median. Default is None.

        Notes:
            Updates metric buffers (self.mask_iou, self.Eval_Fmeasure)
        """
        thrs = []

        for j in range(pred.size(0)):
            infer = pred[j]
            if thr is None:
                thrs.append(np.sort(infer.detach().cpu().numpy().flatten())[int(infer.shape[1] * infer.shape[2] / 2)])
            else:
                thrs.append(thr)

        infers, gts = pred.squeeze(1), target.squeeze(1)

        for j in range(pred.size(0)):
            self.cal_CIOU(infers[j], gts[j], thrs[j])
            if thr is None:
                self.cal_CIOU_adap(infers[j], gts[j])

    def finalize_cIoU(self):
        out_dict = {}

        ciou = np.sum(np.array(self.ciou) >= 0.5) / len(self.ciou)
        out_dict[f'cIoU'] = ciou * 100

        if len(self.ciou_adap) > 0:
            ciou_adap = np.sum(np.array(self.ciou_adap) >= 0.5) / len(self.ciou_adap)
            out_dict[f'cIoU_adap'] = ciou_adap * 100
        return out_dict

    def finalize_AUC(self):
        out_dict = {}

        cious = [np.sum(np.array(self.ciou) >= 0.05 * i) / len(self.ciou)
                 for i in range(21)]
        thr = [0.05 * i for i in range(21)]
        auc = metrics.auc(thr, cious)
        out_dict[f'AUC'] = auc * 100

        if len(self.ciou_adap) > 0:
            cious_adap = [np.sum(np.array(self.ciou_adap) >= 0.05 * i) / len(self.ciou_adap)
                          for i in range(21)]
            thr = [0.05 * i for i in range(21)]
            auc_adap = metrics.auc(thr, cious_adap)
            out_dict[f'AUC_adap'] = auc_adap * 100

        return out_dict

    def finalize(self) -> Tuple[List[str], Dict[str, float]]:
        """
        Finalize evaluation and return the results.

        Returns:
            Tuple[List[str], Dict[str, float]]: Tuple containing metric names and corresponding values.
        """
        out_dict = {}
        out_dict.update(self.finalize_cIoU())
        out_dict.update(self.finalize_AUC())

        return out_dict