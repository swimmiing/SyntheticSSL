import torch
import os
import cv2

import numpy as np

from PIL import Image
from tqdm import tqdm
from typing import Optional
from itertools import zip_longest

from torchvision import transforms as vt
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from util import get_prompt_template
from viz_utils import draw_overall, draw_overlaid, draw_overlaid_gt

import VGGSS.adap_loc_eval_utils as adaptive_loc_eval
import AVSBench.adap_seg_eval_utils as adaptive_seg_eval
import IS4.interactive_eval_utils as interactive_loc_eval

from typing import Optional
import torch.nn.functional as F

@torch.no_grad()
def eval_visualization(model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    gt_type: str = 'mask'
):
    test_split = test_dataloader.dataset.split

    # Get placeholder text
    prompt_template = get_prompt_template()

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate dataset({test_split})...")):
        images, audios = data['images'], data['audios']
        gts = data[gt_type]
        labels, name = data['labels'], data['ids']

        # Inference
        audio_driven_embedding = model.encode_audio(audios.to(model.device), prompt_template)

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 224)

        # Visual results
        for j in range(test_dataloader.batch_size):
            seg = out_dict['heatmap'][j:j+1]
            seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)

            os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
            cv2.imwrite(f'{result_dir}/heatmap/{name[j]}.jpg', seg_image)

        # Overall figure
        for j in range(test_dataloader.batch_size):
            origin_fn = name[j] + f'.{test_dataloader.dataset.image_format}'
            origin_image_dir = os.path.join(test_dataloader.dataset.image_path, origin_fn)
            original_image = Image.open(origin_image_dir).resize((224, 224))
            gt_image = vt.ToPILImage()(gts[j]).resize((224, 224)).point(lambda p: 255 - p)
            heatmap_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224))
            seg_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224)).point(
                lambda p: 0 if p / 255 < 0.5 else 255)

            draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], name[j])
            draw_overlaid(result_dir, original_image, heatmap_image, name[j])
            if epoch == -1:
                draw_overlaid_gt(result_dir, original_image, gt_image, name[j])


@torch.no_grad()
def eval_adaptive_localization(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None):
    '''
    Evaluate the model on Adaptive Sound Source Localization test.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Notes:
        The evaluation includes threshold optimization.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split
    os.makedirs(f'{result_dir}', exist_ok=True)

    # Get placeholder text
    prompt_template = get_prompt_template()

    # Threshold sweep: None triggers adaptive (median-based) thresholding
    thrs = [None, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [adaptive_loc_eval.Evaluator() for i in range(len(thrs))]
    best_AUC = 0

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate dataset({test_split})...")):
        images, audios = data['images'], data['audios']
        gts = data['bboxes']

        # Inference
        audio_driven_embedding = model.encode_audio(audios.to(model.device), prompt_template)

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 352)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            heatmap = F.interpolate(out_dict['heatmap'], gts.shape[-2:], mode='bicubic')
            evaluators[i].evaluate_batch(heatmap, gts.to(model.device), thr)

        # Save result
    rst_path = os.path.join(f'{result_dir}/', 'test_localization.txt')
    msg = ''

    # Aggregate per-threshold results
    for i, thr in enumerate(thrs):
        audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        pairs = zip_longest(*[iter(audio_loc_dict.items())] * 2, fillvalue=(None, None))
        for (k1, v1), (k2, v2) in pairs:
            msg += f"{k1}: {v1}, {k2}: {v2}\n" if k2 else f"{k1}: {v1}\n"

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/{test_split}_adap({thr})', audio_loc_dict, epoch)

        if test_split == 'vggss_test' or test_split == 'vggss_heard_test':
            best_AUC = audio_loc_dict['AUC'] if best_AUC < audio_loc_dict['AUC'] else best_AUC


    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()

    result_dict = {'epoch': epoch, 'best_AUC': best_AUC}
    return result_dict


@torch.no_grad()
def eval_adaptive_segmentation(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate the model on adaptive audio-visual segmentation.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split
    os.makedirs(f'{result_dir}', exist_ok=True)

    # Get placeholder text
    prompt_template = get_prompt_template()

    # Threshold sweep: None triggers adaptive (median-based) thresholding
    thrs = [None, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [adaptive_seg_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate dataset({test_split})...")):
        images, audios = data['images'], data['audios']
        gts = data['gts'] if 'gts' in data else data['masks']
        labels, name = data['labels'], data['ids']

        # Inference
        audio_driven_embedding = model.encode_audio(audios.to(model.device), prompt_template)

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 352)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            heatmap = F.interpolate(out_dict['heatmap'], gts.shape[-2:], mode='bicubic')
            evaluators[i].evaluate_batch(heatmap, gts.to(model.device), thr)

        # Save result
    rst_path = os.path.join(f'{result_dir}/', 'test_segmentation.txt')
    msg = ''

    # Aggregate per-threshold results
    for i, thr in enumerate(thrs):
        audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        pairs = zip_longest(*[iter(audio_loc_dict.items())] * 2, fillvalue=(None, None))
        for (k1, v1), (k2, v2) in pairs:
            msg += f"{k1}: {v1}, {k2}: {v2}\n" if k2 else f"{k1}: {v1}\n"

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/{test_split}_adap({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


@torch.no_grad()
def eval_inter_localization(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate the model on Interactive Sound Source Localization test.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split
    os.makedirs(f'{result_dir}', exist_ok=True)

    # Get placeholder text
    prompt_template = get_prompt_template()

    # Thresholds for evaluation
    thrs = [None, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [interactive_loc_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate dataset({test_split})...")):
        images, audios, bboxes, masks = data['images'], data['audios'], data['bboxes'], data['masks']
        labels, name = data['labels'], data['ids']

        # Inference
        audio_driven_embedding = model.encode_audio(audios.to(model.device), prompt_template)

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 352)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            heatmap = F.interpolate(out_dict['heatmap'], bboxes.shape[-2:], mode='bicubic')
            evaluators[i].evaluate_batch(heatmap, bboxes.to(model.device), masks.to(model.device), thr, name)

        # Save result
    rst_path = os.path.join(f'{result_dir}/', 'test_inter.txt')
    msg = ''

    # Final result (aggressive)
    for i, thr in enumerate(thrs):
        audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        pairs = zip_longest(*[iter(audio_loc_dict.items())] * 2, fillvalue=(None, None))
        for (k1, v1), (k2, v2) in pairs:
            msg += f"{k1}: {v1}, {k2}: {v2}\n" if k2 else f"{k1}: {v1}\n"

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/{test_split}({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()