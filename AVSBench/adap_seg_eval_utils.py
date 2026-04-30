import torch
import numpy as np
from typing import List, Tuple, Dict
from sklearn import metrics


class Evaluator(object):
    def __init__(self) -> None:
        """
        Initialize the adaptive segmentation evaluator.
        """
        super(Evaluator, self).__init__()
        self.miou = []
        self.miou_adap = []
        self.ciou = []
        self.ciou_adap = []
        self.F = []
        self.F_adap = []
        self.N = 0
        self.N_adap = 0
        self.metrics = ['mIoU', 'mIoU_adap', 'cIoU', 'AUC','cIoU_adap', 'AUC_adap', 'F', 'F_adap']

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

        self.mask_iou(infers, gts, thrs)

        if thr is None:
            for j in range(pred.size(0)):
                self.cal_CIOU_adap(infers[j], gts[j])
            self.mask_iou_adap(infers, gts)
            self.Eval_Fmeasure(infers, gts)
            self.Eval_Fmeasure_adap(infers, gts)

    def mask_iou(self, preds: torch.Tensor, targets: torch.Tensor, thrs: List[float], eps: float = 1e-7) -> float:
        """
        Calculate mask IoU.

        Args:
            preds (torch.Tensor): Model predictions.
            targets (torch.Tensor): Ground truth.
            thrs (List[float]): List of thresholds.
            eps (float, optional): Small epsilon to avoid division by zero. Default is 1e-7.

        Returns:
            float: mIoU value.
        """
        assert len(preds.shape) == 3 and preds.shape == targets.shape
        self.N += 1

        N = preds.size(0)
        miou = 0.0
        for i in range(N):
            pred = preds[i].unsqueeze(0)
            target = targets[i].unsqueeze(0)

            num_pixels = pred.size(-1) * pred.size(-2)
            no_obj_flag = (target.sum(2).sum(1) == 0)

            pred = (pred > thrs[i]).int()
            inter = (pred * target).sum(2).sum(1)
            union = torch.max(pred, target).sum(2).sum(1)

            inter_no_obj = ((1 - target) * (1 - pred)).sum(2).sum(1)
            inter[no_obj_flag] = inter_no_obj[no_obj_flag]
            union[no_obj_flag] = num_pixels
            miou += (torch.sum(inter / (union + eps))).squeeze()
        miou = miou / N
        self.miou.append(miou.detach().cpu())

        return miou

    def mask_iou_adap(self, preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> float:
        """
        Calculate mask IoU.

        Args:
            preds (torch.Tensor): Model predictions.
            targets (torch.Tensor): Ground truth.
            eps (float, optional): Small epsilon to avoid division by zero. Default is 1e-7.

        Returns:
            float: mIoU value.
        """
        assert len(preds.shape) == 3 and preds.shape == targets.shape
        self.N_adap += 1

        N = preds.size(0)
        miou = 0.0
        for i in range(N):
            pred = preds[i].unsqueeze(0)
            target = targets[i].unsqueeze(0)

            num_pixels = pred.size(-1) * pred.size(-2)
            no_obj_flag = (target.sum(2).sum(1) == 0)

            gt_nums = target.sum()
            gt_nums = int(pred.shape[-1] * pred.shape[-2]) // 2 if gt_nums == 0 else gt_nums
            thr = np.sort(pred.squeeze().flatten().detach().cpu().numpy())[int(pred.shape[-1] * pred.shape[-2]) - int(gt_nums)]

            pred = (pred > thr).int()
            inter = (pred * target).sum(2).sum(1)
            union = torch.max(pred, target).sum(2).sum(1)

            inter_no_obj = ((1 - target) * (1 - pred)).sum(2).sum(1)
            inter[no_obj_flag] = inter_no_obj[no_obj_flag]
            union[no_obj_flag] = num_pixels
            miou += (torch.sum(inter / (union + eps))).squeeze()
        miou = miou / N
        self.miou_adap.append(miou.detach().cpu())

        return miou

    @staticmethod
    def _eval_pr(y_pred: torch.Tensor, y: torch.Tensor, num: int, cuda_flag: bool = True) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate precision and recall.

        Args:
            y_pred (torch.Tensor): Model predictions.
            y (torch.Tensor): Ground truth.
            num (int): Number of threshold values.
            cuda_flag (bool, optional): Whether to use CUDA. Default is True.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Precision and recall values.
        """
        if cuda_flag:
            prec, recall = torch.zeros(num).to(y_pred.device), torch.zeros(num).to(y_pred.device)
            thlist = torch.linspace(0, 1 - 1e-10, num).to(y_pred.device)
        else:
            prec, recall = torch.zeros(num), torch.zeros(num)
            thlist = torch.linspace(0, 1 - 1e-10, num)
        for i in range(num):
            y_temp = (y_pred >= thlist[i]).float()
            tp = (y_temp * y).sum()
            prec[i], recall[i] = tp / (y_temp.sum() + 1e-20), tp / (y.sum() + 1e-20)

        return prec, recall

    def Eval_Fmeasure(self, pred: torch.Tensor, gt: torch.Tensor, pr_num: int = 255) -> float:
        """
        Evaluate F-measure.

        Args:
            pred (torch.Tensor): Model predictions.
            gt (torch.Tensor): Ground truth.
            pr_num (int, optional): Number of precision-recall values. Default is 255.

        Returns:
            float: F-measure value.

        Notes:
            Fix bug in official test code (Issue: Results vary depending on the batch number)
            The official code had an issue because it optimized precision-recall thresholds for each mini-batch.
        """
        N = pred.size(0)
        beta2 = 0.3
        avg_f, img_num = 0.0, 0
        score = torch.zeros(pr_num).to(pred.device)

        for img_id in range(N):
            # examples with totally black GTs are out of consideration
            if torch.sum(gt[img_id]) == 0.0:
                continue
            prec, recall = self._eval_pr(pred[img_id], gt[img_id], pr_num)
            f_score = (1 + beta2) * prec * recall / (beta2 * prec + recall)
            f_score[f_score != f_score] = 0  # for Nan
            avg_f += f_score
            img_num += 1
            score = avg_f / img_num
            self.F.append(f_score.detach().cpu().numpy())
            # print('score: ', score)

        return score.max().item()

    @staticmethod
    def _eval_pr_adap(y_pred: torch.Tensor, y: torch.Tensor) \
            -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate precision and recall.

        Args:
            y_pred (torch.Tensor): Model predictions.
            y (torch.Tensor): Ground truth.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Precision and recall values.
        """

        gt_nums = y.sum()
        gt_nums = int(y_pred.shape[-1] * y_pred.shape[-2]) // 2 if gt_nums == 0 else gt_nums
        thr = np.sort(y_pred.squeeze().flatten().detach().cpu().numpy())[int(y_pred.shape[-1] * y_pred.shape[-2]) - int(gt_nums)]

        y_temp = (y_pred >= thr).float()
        tp = (y_temp * y).sum()
        prec, recall = tp / (y_temp.sum() + 1e-20), tp / (y.sum() + 1e-20)

        return prec, recall

    def Eval_Fmeasure_adap(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
        """
        Evaluate F-measure.

        Args:
            pred (torch.Tensor): Model predictions.
            gt (torch.Tensor): Ground truth.
            pr_num (int, optional): Number of precision-recall values. Default is 255.

        Returns:
            float: F-measure value.

        Notes:
            Fix bug in official test code (Issue: Results vary depending on the batch number)
            The official code had an issue because it optimized precision-recall thresholds for each mini-batch.
        """
        N = pred.size(0)
        beta2 = 0.3
        avg_f, img_num = 0.0, 0

        for img_id in range(N):
            # examples with totally black GTs are out of consideration
            if torch.sum(gt[img_id]) == 0.0:
                continue
            prec, recall = self._eval_pr_adap(pred[img_id], gt[img_id])
            f_score = (1 + beta2) * prec * recall / (beta2 * prec + recall)
            f_score = torch.nan_to_num(f_score, nan=0.0)
            # f_score[f_score != f_score] = 0  # for Nan
            avg_f += f_score
            img_num += 1
            score = avg_f / img_num
            self.F_adap.append(f_score.item())
            # print('score: ', score)

        if img_num > 0:
            return score.item()
        else:
           return 0.0

    def finalize_cIoU(self):
        out_dict = {}

        ciou05 = np.sum(np.array(self.ciou) >= 0.5) / len(self.ciou)
        ciou = ciou05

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
            auc_adap = metrics.auc(thr, cious_adap)
            out_dict[f'AUC_adap'] = auc_adap * 100

        return out_dict

    def finalize_mIoU(self):
        """
        Calculate the final mIoU value.
        """
        out_dict = {}

        miou = np.sum(np.array(self.miou)) / self.N
        out_dict[f'mIoU'] = miou * 100

        if len(self.miou_adap) > 0:
            miou_adap = np.sum(np.array(self.miou_adap)) / self.N_adap
            out_dict[f'mIoU_adap'] = miou_adap * 100

        return out_dict

    def finalize_Fmeasure(self):
        """
        Calculate the final F-measure value.

        Notes:
            Fix bug in official test code (Issue: Results vary depending on the batch number)
            The official code had an issue because it optimized precision-recall thresholds for each mini-batch
        """
        out_dict = {}

        # F = np.sum(np.array(self.F)) / self.N
        if len(self.F) > 0:
            F = np.max(np.mean(self.F, axis=0))
            out_dict['F'] = F * 100
        if len(self.F_adap) > 0:
            F_adap = np.mean(self.F_adap)
            out_dict['F_adap'] = F_adap * 100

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
        out_dict.update(self.finalize_mIoU())
        out_dict.update(self.finalize_Fmeasure())

        return out_dict