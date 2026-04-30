import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

def create_red_colormap():
    colormap = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        colormap[i, 0, 0] = i   # Red channel (linearly increasing 0–255)
        colormap[i, 0, 1] = 0   # Green channel (fixed at 0)
        colormap[i, 0, 2] = 0   # Blue channel (fixed at 0)
    return colormap

def apply_custom_colormap(image):
    red_colormap = create_red_colormap()
    return cv2.applyColorMap(image, red_colormap)

def draw_overall(result_dir: str, original_image: Image.Image, gt_image: Image.Image, heatmap_image: Image.Image,
                 seg_image: Image.Image, label: str, name: str) -> None:
    '''
    Draw an overall result figure with original, ground truth, heatmap, and binarized heatmap images.

    Args:
        result_dir (str): Directory to save the figure.
        original_image (Image.Image): Original image.
        gt_image (Image.Image): Ground truth image.
        heatmap_image (Image.Image): Heatmap image.
        seg_image (Image.Image): Binarized heatmap image.
        label (str): Label information.
        name (str): Name identifier.

    Returns:
        None
    '''
    result_box_shape = (2, 2)

    # Calculate IoU
    np_gt = 1 - (np.array(gt_image) / 255)
    np_seg = 1 - np.array(seg_image) / 255
    seg_iou = (np_seg * np_gt).sum() / (((np_seg + np_gt) > 0).sum() + 1e-6)

    # Draw overall result figure
    image_width, image_height = 224, 224
    padding = 10
    canvas_width = (image_width * result_box_shape[1]) + (padding * (result_box_shape[1] + 1))
    canvas_height = (image_height * result_box_shape[0]) + (padding * (result_box_shape[0] + 1))
    canvas = Image.new('RGB', (canvas_width, canvas_height))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    out_text = [f'Label: {label}', f'IoU: {seg_iou:.2f}']

    resized_images = [original_image, gt_image, heatmap_image, seg_image]
    for i in range(np.prod(result_box_shape)):
        row = i % 2
        col = i // 2
        x = (image_width + padding) * col
        y = (image_height + padding) * row
        canvas.paste(resized_images[i], (x, y))

        if row == 1:
            text = out_text[i // 2]
            text_x = (image_width + padding) * col
            text_y = (image_height + padding) * row + image_height + padding
            draw.text((text_x, text_y), text, font=font, fill=(255, 255, 255))

    # save fig
    output_path = os.path.join(result_dir, 'overall')
    os.makedirs(output_path, exist_ok=True)
    canvas.save(os.path.join(output_path, f'{name}.jpg'))


def draw_overlaid(result_dir: str, original_image: Image.Image, heatmap_image: Image.Image, name: str) -> None:
    '''
    Draw an overlaid figure with the original image and heatmap.

    Args:
        result_dir (str): Directory to save the figure.
        original_image (Image.Image): Original image.
        heatmap_image (Image.Image): Heatmap image.
        name (str): Name identifier.

    Returns:
        None
    '''
    heatmap_image = cv2.applyColorMap(np.array(heatmap_image), cv2.COLORMAP_JET)
    overlaid_image = cv2.addWeighted(np.array(np.array(original_image.convert('RGB'))), 0.5, heatmap_image, 0.5, 0)
    overlaid_image = Image.fromarray(overlaid_image)

    # save fig
    output_path = os.path.join(result_dir, 'overlaid')
    os.makedirs(output_path, exist_ok=True)
    overlaid_image.save(os.path.join(output_path, f'{name}.jpg'))


def draw_overlaid_gt(result_dir: str, original_image: Image.Image, heatmap_image: Image.Image, name: str) -> None:
    '''
    Draw an overlaid figure with the original image and heatmap.

    Args:
        result_dir (str): Directory to save the figure.
        original_image (Image.Image): Original image.
        heatmap_image (Image.Image): Heatmap image.
        name (str): Name identifier.

    Returns:
        None
    '''
    # Convert PIL image to NumPy array (RGB mode)
    original_image = np.array(original_image.convert("RGB"), dtype=np.uint8)
    heatmap_image = 255 - np.array(heatmap_image.convert("L"), dtype=np.uint8)  # Convert heatmap to inverted grayscale

    # Apply red-channel colormap to highlight regions
    mask = (heatmap_image > 0).astype(np.uint8)  # Binary mask (0 or 1)
    heatmap_image = apply_custom_colormap(heatmap_image) * mask[:, :, None] + original_image * (1 - mask[:, :, None])

    # Blend the colorized heatmap with the original image
    overlaid_image = cv2.addWeighted(original_image, 0.6, heatmap_image, 0.4, 0)

    # Convert back to PIL for saving
    overlaid_image = Image.fromarray(overlaid_image)

    # Create output directory and save
    output_path = os.path.join(result_dir, 'gt_colored')
    os.makedirs(output_path, exist_ok=True)
    overlaid_image.save(os.path.join(output_path, f"{name}.jpg"))
