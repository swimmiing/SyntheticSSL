import torch
import numpy as np
from typing import List, Optional
from sklearn import metrics


class Evaluator(object):
    def __init__(self):
        """
        Initialize the adaptive interactive sound source localization evaluator.
        """
        super(Evaluator, self).__init__()
        self.iou = {}
        self.iou_adap = {}
        self.iiou = []
        self.iiou_adap = []

    def cal_CIOU(self, infer, gtmap, thr, name):
        infer_map = np.zeros((224, 224))
        infer_map[infer >= thr] = 1
        ciou = np.sum(infer_map * gtmap) / (np.sum(gtmap) + np.sum(infer_map * (gtmap == 0)))

        if name in self.iou.keys():
            self.iou[name].append(ciou)
        else:
            self.iou[name] = [ciou]

        return ciou, np.sum(infer_map * gtmap), (np.sum(gtmap) + np.sum(infer_map * (gtmap == 0)))

    def cal_CIOU_adap(self, infer, gtmap, thr, name):
        gt_nums = gtmap.sum()
        infer_map = np.zeros((224, 224))
        if int(gt_nums) == 0:
            gt_nums = int(infer.shape[0] * infer.shape[1]) // 2

        thr = np.sort(infer.flatten())[int(infer.shape[0] * infer.shape[1])-int(gt_nums)]

        infer_map[infer >= thr] = 1
        ciou = np.sum(infer_map * gtmap) / (np.sum(gtmap) + np.sum(infer_map * (gtmap == 0)))

        if name in self.iou_adap.keys():
            self.iou_adap[name].append(ciou)
        else:
            self.iou_adap[name] = [ciou]

    def finalize_IAUC(self):
        """Compute IAUC from IoU-over-threshold interaction curves."""

        out_dict = {}
        iious = []
        for i in range(21):
            iiou = []
            for name in self.iou:
                iou_pair = np.array(self.iou[name])
                iou_pair[iou_pair >= 0.05 * i] = 1
                iou_pair[iou_pair < 0.05 * i] = 0
                iiou.append(np.min(iou_pair))
            iious.append(np.mean(iiou))

        thr = [0.05 * i for i in range(21)]
        auc = metrics.auc(thr, iious)
        out_dict['IAUC'] = auc * 100
        return out_dict

    def finalize_IAUC_adap(self):
        """Compute adaptive IAUC from adaptive IoU-over-threshold curves."""

        out_dict = {}
        iious = []
        for i in range(21):
            iiou_adap = []
            for name in self.iou_adap:
                iou_pair = np.array(self.iou_adap[name])
                iou_pair[iou_pair >= 0.05 * i] = 1
                iou_pair[iou_pair < 0.05 * i] = 0
                iiou_adap.append(np.min(iou_pair))
            iious.append(np.mean(iiou_adap))

        thr = [0.05 * i for i in range(21)]
        auc = metrics.auc(thr, iious)
        out_dict['IAUC_adap'] = auc * 100
        return out_dict

    def finalize_IIoU(self):
        """Compute final IIoU and adaptive IIoU at threshold 0.5."""

        out_dict = {}

        for name in self.iou:
            iou_pair = np.array(self.iou[name])
            iou_pair[iou_pair >= 0.5] = 1
            iou_pair[iou_pair < 0.5] = 0
            self.iiou.append(np.min(iou_pair))
        for name in self.iou_adap:
            iou_pair = np.array(self.iou_adap[name])
            iou_pair[iou_pair >= 0.5] = 1
            iou_pair[iou_pair < 0.5] = 0
            self.iiou_adap.append(np.min(iou_pair))

        out_dict['IIoU'] = np.mean(self.iiou) * 100
        out_dict['IIoU_adap'] = np.mean(self.iiou_adap) * 100

        return out_dict

    def evaluate_batch(self, pred: torch.Tensor, bboxes: torch.Tensor, thr: Optional[float] = None, name: str = None) -> None:
        thrs = []

        for j in range(pred.size(0)):
            infer = pred[j]
            if thr is None:
                thrs.append(np.sort(infer.detach().cpu().numpy().flatten())[int(infer.shape[1] * infer.shape[2] / 2)])
            else:
                thrs.append(thr)

        for j in range(pred.size(0)):
            infers, bboxes = pred.squeeze(1).detach().cpu().numpy(), bboxes.squeeze(1).detach().cpu().numpy()

            short_name = name[j].rsplit('_', 1)[0]

            self.cal_CIOU(infers[j], bboxes[j], thrs[j], short_name)
            self.cal_CIOU_adap(infers[j], bboxes[j], thrs[j], short_name)

    def clear(self):
        self.iou = {}
        self.iou_adap = {}
        self.iiou = []
        self.iiou_adap = []

    def finalize(self):
        out_dict = {}
        out_dict.update(self.finalize_IIoU())
        out_dict.update(self.finalize_IAUC())
        out_dict.update(self.finalize_IAUC_adap())

        return out_dict

