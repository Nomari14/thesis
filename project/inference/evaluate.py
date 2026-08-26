import time
import os
import sys
from comet_ml import Experiment
import torch  # pytorch basic package
from torch.utils.data import DataLoader, Dataset  # to work with data
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import json
from torchvision.utils import draw_segmentation_masks, draw_bounding_boxes
from torchvision.io import read_image
from torchvision.transforms.functional import to_pil_image
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
import torchvision.models.convnext
from glob import glob
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
#from project.prepocess.opensltile import WSITile
import torchvision.transforms as transforms
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from test import run_midog_evaluation
from test2 import run_midog_evaluation2
from datetime import datetime
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights)
from sklearn.model_selection import train_test_split
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from project.prepocess.opensltile_noCross import WSITile, get_transform
from project.training.models.convnext import *
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())

experiment = Experiment(project_name="mitodest")

## Test Parameters

# Select tumor type for model and test data: 0 - breast cancer, 1 - human melanoma, 2 - neuroendocrine tumor, 3 - general
tumour_types = ["human_breast_cancer", "human_melanoma", "human_neuroendocrine_tumor", "general"]
model_id = 3
data_id = 1

# Select model (True - ResNet, False - ConvNeXT)
resNet = False

# Test specifics
conf_threshold = 0.25
radius = 30

##-----------------------------------------------

# Setting model
model_type= "res" if resNet else "conv"
load_model=f"best_{model_type}_{tumour_types[model_id]}"
name=f"ujtest_{load_model}_data_{tumour_types[data_id]}_conf{conf_threshold}" # name in the experiment

experiment.set_name(name)

# Model Parameters
torch.manual_seed(0)
image_size= 1024
num_classes = 8
ann_file= "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json"
COCO_CLASSES = [
    "prophase", "prometaphase", "metaphase", "anaphase", "telophase", "non-mitotic (negative)", "atypical mitotic figures"
]

# Spliting test images from the data
X_test = []
general_test = []

for tumor in tumour_types:
    if tumor == "general":
        X_test = general_test
        break

    root_dir = f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/{tumor}"  # image paths
    slide_paths = glob(os.path.join(root_dir, "*.tiff"))
    slide_paths.sort()

    X_train, X_test = train_test_split(slide_paths, test_size=0.15, random_state=42)

    if tumor == tumour_types[data_id]:
        break

    general_test.extend(X_test)

anchor_generator = AnchorGenerator(
        sizes=((32,), (48,), (56,), (64,), (128,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
)

if resNet:
    # ResNet
    model_resNet_maskRcnn = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT, anchor_generator=anchor_generator)

    # Replace the box predictor
    in_features_box = model_resNet_maskRcnn.roi_heads.box_predictor.cls_score.in_features
    model_resNet_maskRcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # Replace the mask predictor
    in_features_mask = model_resNet_maskRcnn.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model_resNet_maskRcnn.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    model_resNet_maskRcnn = model_resNet_maskRcnn.to('cuda')
    model_resNet_maskRcnn.load_state_dict(torch.load(Path(f'/storage02/noorimaria24/dev/Thesis_project/thesis_project/project/training/models/resnet/{load_model}.pth')))
    model = model_resNet_maskRcnn

else:
    # ConvNext
    convnext = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features

    backbone = BackboneWithFPN(backbone=convnext, return_layers={
            "1": "0",
            "3": "1",
            "5": "2",
            "7": "3",
        },
        in_channels_list=[96, 192, 384, 768],
        out_channels=256,
    )

    model_convNet_maskRcnn = MaskRCNN(backbone, rpn_anchor_generator=anchor_generator, num_classes=num_classes, min_size=image_size, max_size=image_size)
    model_convNet_maskRcnn.to(device)
    model_convNet_maskRcnn.load_state_dict(torch.load(Path(f'/storage02/noorimaria24/dev/Thesis_project/thesis_project/project/training/models/convnext/{load_model}.pth')))
    model = model_convNet_maskRcnn

# # Models load
# model_convNet_maskRcnn.load_state_dict(torch.load(f'models/{conv_model}'))
# model_resNet_maskRcnn.load_state_dict(torch.load(f'models/{res_model}'))
#
# model = model_resNet_maskRcnn if resNet else model_convNet_maskRcnn


test_data = WSITile(X_test, ann_file, tile_size=1024, transform=transforms.ToTensor())
testLoader = DataLoader(test_data, batch_size=6, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

model.eval()
t0 = time.time()

with torch.no_grad():   # disables gradients (faster + less memory)
        print(f'TEST EPOCH --------------------')
        #f1_score, precision, recall = run_midog_evaluation(testLoader, model, device, conf_threshold=conf_threshold, radius=radius)
        f1_score, precision, recall, cm = run_midog_evaluation2(testLoader, model, device, conf_threshold=conf_threshold, radius=radius)

        results = {"conf_threshold": conf_threshold, "f1_score": f1_score, "precision": precision, "recall": recall}

        # print("cm shape:", cm.shape)
        # print("labels:", len(COCO_CLASSES + ["background"]))
        # print("NaN:", np.isnan(cm).any())
        # print("Inf:", np.isinf(cm).any())

        experiment.log_metric("conv_f1", f1_score)
        experiment.log_metric("conv_precision", precision)
        experiment.log_metric("comv_recall", recall)

        experiment.log_confusion_matrix(
            matrix=cm,
            labels=COCO_CLASSES + ["background"],
            title=f"{name} Confusion Matrix"
        )


## Upload all test results to "test_results" JSON file inside test dir

if os.path.exists(f"test_results_{model_type}.json") and os.path.getsize(f"test_results_{model_type}.json") > 0:
    with open(f"test_results_{model_type}.json", "r") as f:
            data1 = json.load(f)
else:
    data1 = {}  # File doesn't exist or is empty

data1.update({f"Model: uj{load_model}, Test: {tumour_types[data_id]}, Conf: {conf_threshold}" : results})

with open(f"test_results_{model_type}.json", "w") as f:
    json.dump(data1, f, indent=4)

print(f"It took {int((time.time() - t0) / 60)} minutes." )
print("Testing Done!")

experiment.end()

# def visualize_predictions(model, dataloader, device, score_threshold=0.5, max_images=10):
#     model.eval()
#     shown = 0
#
#     with torch.no_grad():
#         for images, targets in dataloader:
#             images = [img.to(device) for img in images]
#             outputs = model(images)
#
#             for img, output, target in zip(images, outputs, targets):
#                 if shown >= max_images:
#                     return
#
#                 img_uint8 = (img.cpu() * 255).to(torch.uint8)
#
#                 # --- Ground Truth ---
#                 gt_img = img_uint8.clone()
#                 if target["masks"].numel() > 0:
#                     gt_img = draw_segmentation_masks(gt_img, target["masks"].bool(), alpha=0.4, colors="green")
#                 if target["boxes"].numel() > 0:
#                     gt_labels = [str(l.item()) for l in target["labels"]]
#                     gt_img = draw_bounding_boxes(gt_img, target["boxes"], labels=gt_labels, colors="green", width=2)
#
#                 # --- Predictions ---
#                 pred_img = img_uint8.clone()
#                 keep = output["scores"] > score_threshold
#
#                 if keep.any():
#                     boxes  = output["boxes"][keep].cpu()
#                     labels = output["labels"][keep].cpu()
#                     scores = output["scores"][keep].cpu()
#
#                     if "masks" in output:
#                         masks = (output["masks"][keep, 0] > 0.5).cpu()
#                         pred_img = draw_segmentation_masks(pred_img, masks, alpha=0.4, colors="red")
#
#                     label_strs = [f"cls:{l.item()} {s:.2f}" for l, s in zip(labels, scores)]
#                     pred_img = draw_bounding_boxes(pred_img, boxes, labels=label_strs, colors="red", width=2)
#
#                 # --- Plot side by side ---
#                 fig, axes = plt.subplots(1, 2, figsize=(12, 6))
#
#                 axes[0].imshow(gt_img.permute(1, 2, 0).numpy())
#                 axes[0].set_title(f"Ground Truth | image_id: {target['image_id'].item()}")
#                 axes[0].axis("off")
#
#                 axes[1].imshow(pred_img.permute(1, 2, 0).numpy())
#                 axes[1].set_title(f"Predictions (score > {score_threshold})")
#                 axes[1].axis("off")
#
#                 plt.tight_layout()
#                 plt.savefig(f"test/pred_{target['image_id'].item()}_tile_{target['tile_x'].item()}_{target['tile_y'].item()}.png")
#                 plt.show()
#                 plt.close()
#
#                 shown += 1
#
# # Call it:
# os.makedirs("results", exist_ok=True)
# visualize_predictions(model_resNet_maskRcnn, testLoader, device, score_threshold=0.5, max_images=10)

## Visualize

# model.eval()
#
# originals = []
# masked_results = []
#
# test_dir = "plots"
# os.makedirs(test_dir, exist_ok=True)
#
# # Create a list to store indices that actually have cells
# indices_with_masks = []
# print("indices_with_masks ")
#
# # Scan the dataset until we find 3 images with annotations
# for i in range(len(test_data)):
#     _, target = test_data[i]
#     if len(target['labels']) > 0:  # Check if there are any boxes/masks
#         indices_with_masks.append(i)
#     if len(indices_with_masks) == 5:
#          break
#
# indices = indices_with_masks
# fig, axes = plt.subplots(2, 5, figsize=(20, 10))
# fig.suptitle("neuro: e200, 50% segm overlap")
# alpha = 0.4  # Transparency
#
# for fig_idx, i in enumerate(indices):
#     image, target = test_data[i]
#
#     # --- Part 1: Process Ground Truth (Top Row) ---
#     gt_img = np.array(to_pil_image(image))
#
#     # Ground truth 'masks' are usually [N, H, W]
#     if 'masks' in target:
#         for m_idx in range(len(target['masks'])):
#             mask = target['masks'][m_idx].cpu().numpy() > 0.5
#
#             # Apply a Transparent Green overlay for Ground Truth
#             roi = gt_img[mask]
#             green_overlay = np.array([0, 255, 0], dtype=np.uint8)
#             gt_img[mask] = (roi * (1 - alpha) + green_overlay * alpha).astype(np.uint8)
#
#     # --- Part 2: Process Predictions (Bottom Row) ---
#     with torch.no_grad():
#         output = model([image.to(device)])[0]
#
#         # 2. Move tensors to CPU safely
#         boxes = output["boxes"].cpu()
#         scores = output["scores"].cpu()
#
#         # 3. CRITICAL: Only analyze highly confident predictions!
#         # Early in training, the model outputs hundreds of random background boxes.
#         # We must filter those out, or your average size will be completely wrong.
#         high_conf_mask = scores > 0.25
#         confident_boxes = boxes[high_conf_mask]
#
#         widths = []
#         heights = []
#
#         # 4. Correctly loop through individual boxes
#         for box in confident_boxes:  # box format: [xmin, ymin, xmax, ymax]
#             xmin, ymin, xmax, ymax = box
#             widths.append((xmax - xmin).item())
#             heights.append((ymax - ymin).item())
#
#     # 5. Calculate statistics safely (checking if we actually found boxes)
#     if len(widths) > 0:
#         print(f"Detected {len(widths)} confident objects in this image:")
#         print(f"Average Width: {np.mean(widths):.1f}px")
#         print(f"Average Height: {np.mean(heights):.1f}px")
#         print(f"90th Percentile Size: {np.percentile(widths, 90):.1f}px")
#     else:
#         print("No objects were detected above 50% confidence in this image.")
#
#     pred_img = np.array(to_pil_image(image))
#
#     for p_idx in range(len(output["masks"])):
#         if output["scores"][p_idx] > 0.2:  # Only show confident predictions
#             mask = output["masks"][p_idx, 0].cpu().numpy() > 0.5
#
#             # Apply a Transparent Red overlay for Predictions
#             roi = pred_img[mask]
#             red_overlay = np.array([255, 0, 0], dtype=np.uint8)
#             pred_img[mask] = (roi * (1 - alpha) + red_overlay * alpha).astype(np.uint8)
#
#     #--- Part 3: Plotting ---
#     axes[0, fig_idx].imshow(gt_img)
#     axes[0, fig_idx].set_title(f"GT Index {i} (Green)")
#     axes[0, fig_idx].axis("off")
#
#     axes[1, fig_idx].imshow(pred_img)
#     axes[1, fig_idx].set_title(f"Pred Score > 0.2 (Red)")
#     axes[1, fig_idx].axis("off")
#
# plt.tight_layout()
# filename = ("test_resNet.png")
# plt.show()
# #plt.savefig(os.path.join(test_dir, filename))

