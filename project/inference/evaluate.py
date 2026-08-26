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
from datetime import datetime
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights)
from sklearn.model_selection import train_test_split
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from project.prepocess.opensltile import WSITile, get_transform
from project.training.models.convnext import *
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())

experiment = Experiment(project_name="mitodest")

## Test Parameters

# Select tumor type for model and test data: 0 - breast cancer, 1 - human melanoma, 2 - neuroendocrine tumor, 3 - general
tumour_types = ["human_breast_cancer", "human_melanoma", "human_neuroendocrine_tumor", "general"]
model_id = 0
data_id = 2

# Select model (True - ResNet, False - ConvNeXT)
resNet = False

# Test specifics
conf_threshold = 0.25
radius = 30

##-----------------------------------------------

# Setting model
model_type= "res" if resNet else "conv"
load_model=f"best_{model_type}_{tumour_types[model_id]}"
name=f"imgtest_{load_model}_data_{tumour_types[data_id]}_conf{conf_threshold}" # name in the experiment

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
        f1_score, precision, recall, cm = run_midog_evaluation(testLoader, model, device, conf_threshold=conf_threshold, radius=radius)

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

data1.update({f"Model: {load_model}, Test: {tumour_types[data_id]}, Conf: {conf_threshold}" : results})

with open(f"test_results_{model_type}.json", "w") as f:
    json.dump(data1, f, indent=4)

print(f"It took {int((time.time() - t0) / 60)} minutes." )
print("Testing Done!")

experiment.end()

## Visualize

model.eval()

test_dir = "plots"
os.makedirs(test_dir, exist_ok=True)

# Collect 5 indices that have annotations
indices = []
for i in range(len(test_data)):
    _, target = test_data[i]
    if i in [0, 1, 22]:
        continue
    if len(target.get("labels", [])) > 0:
        indices.append(i)
    if len(indices) == 3:
        break

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle(f"{name}", fontsize=16)
alpha = 0.35
mask_thresh = 0.25
box_thresh = 0.25

for fig_idx, i in enumerate(indices):
    image, target = test_data[i]

    # Convert to RGB array to safely support 3-channel color blending
    base_pil = to_pil_image(image).convert("RGB")
    gt_img = np.array(base_pil)
    pred_img = np.array(base_pil)

    # --- Part 1: Ground Truth (Green Overlay) ---
    if "masks" in target and len(target["masks"]) > 0:
        for m_idx in range(len(target["masks"])):
            mask = target["masks"][m_idx].cpu().numpy() > 0.5
            roi = gt_img[mask]
            green_overlay = np.array([0, 255, 0], dtype=np.uint8)
            gt_img[mask] = (roi * (1 - alpha) + green_overlay * alpha).astype(np.uint8)

    # --- Part 2: Predictions (Red Overlay & Stats) ---
    with torch.no_grad():
        output = model([image.to(device)])[0]

        boxes = output["boxes"].cpu()
        scores = output["scores"].cpu()
        masks = output.get("masks", torch.empty(0)).cpu()

        confident_boxes = boxes[scores > box_thresh]
        if len(confident_boxes) > 0:
            widths = (confident_boxes[:, 2] - confident_boxes[:, 0]).numpy()
            heights = (confident_boxes[:, 3] - confident_boxes[:, 1]).numpy()
            print(f"[Image {i}] Detected {len(widths)} objects (score > {box_thresh}):")
            print(f"  Avg Width: {np.mean(widths):.1f}px | Avg Height: {np.mean(heights):.1f}px | 90th %ile: {np.percentile(widths, 90):.1f}px")
        else:
            print(f"[Image {i}] No objects detected above {box_thresh:.2f} confidence.")

        # Apply Prediction Masks
        for p_idx in range(len(masks)):
            if scores[p_idx] > mask_thresh:
                mask = (masks[p_idx, 0] > 0.5).numpy()
                roi = pred_img[mask]
                red_overlay = np.array([255, 255, 0], dtype=np.uint8)
                pred_img[mask] = (roi * (1 - alpha) + red_overlay * alpha).astype(np.uint8)

    # --- Part 3: Subplot Rendering ---
    axes[0, fig_idx].imshow(gt_img)
    axes[0, fig_idx].set_title(f"GT Index {i}")
    axes[0, fig_idx].axis("off")

    axes[1, fig_idx].imshow(pred_img)
    axes[1, fig_idx].set_title(f"Pred (Score > {mask_thresh})")
    axes[1, fig_idx].axis("off")

plt.tight_layout()
image_name="Img6.png"
# Save and log figure before calling plt.show()
save_path = os.path.join(test_dir, image_name)
plt.savefig(save_path)
plt.show()
plt.close(fig)

