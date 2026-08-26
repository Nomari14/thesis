import time
import os
import sys
from comet_ml import Experiment
import torch  # pytorch basic package
import torchvision
from torch import nn  # neural net
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset  # to work with data
from torchvision.models import ConvNeXt_Small_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision import models
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import json
from train import train
from test3 import run_midog_evaluation
from torchvision.utils import draw_segmentation_masks, draw_bounding_boxes
from torchvision.io import read_image
from torchvision.transforms.functional import to_pil_image
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights)
from glob import glob
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
import torchvision.transforms as transforms
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from sklearn.model_selection import train_test_split
from torch.utils.data import WeightedRandomSampler
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from project.prepocess.opensltile_noCross import WSITile, get_transform

# Comet experiment initialization
experiment = Experiment(
    api_key="9KIYJfT2UkG4oxOeqq7FpkbId",
    project_name="mitodest"
)

# Select tumor type: 0 - breast cancer, 1 - human melanoma, 2 - neuroendocrine tumor, 3 - general
tumour_types = ["human_breast_cancer", "human_melanoma", "human_neuroendocrine_tumor", "general"]
tumour_id = 2

# Select model: True - ResNet, False - ConvNeXT
resNet = True

model_type = "res" if resNet else "conv"
model_name=f"defAnc_{model_type}_{tumour_types[tumour_id]}"
experiment.set_name(model_name)

# match tumour_id:
#     case 1:
#         tumour_type = "human_breast_cancer"
#     case 2:
#         tumour_type = "human_melanoma"
#     case 3:
#         tumour_type = "human_neuroendocrine_tumor"
#     case 4:
#         tumour_type = "general"
#     case _:
#         raise ValueError(f"Invalid tumour_id: {tumour_id}. Expected 1, 2, 3 or 4.")

# Necessary parameters
torch.manual_seed(0)
epochs = 300
logs =100
tile_size=1024
num_classes = 8  # background + your classes
ann_json = "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json" # labels
metric = MeanAveragePrecision(iou_type=["bbox", "segm"]) # metric for val and test

# Train, test and validation data splitting
#root_dir = f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/{tumour_type}" # image paths

#slide_paths = glob(os.path.join(root_dir, "*.tiff"))
#slide_paths.sort()
#
#X_train_val, X_test = train_test_split(slide_paths, test_size=0.15, random_state=42)
#val_size_relative = 0.15 / (1.0 - 0.15)
#X_train, X_val = train_test_split(X_train_val, test_size=val_size_relative, random_state=42)
X_train = []
X_val = []
general_train_val = []
for tumor in tumour_types:
    if tumor == "general":
        X_train_val = general_train_val
        val_size_relative = 0.15 / (1.0 - 0.15)
        X_train, X_val = train_test_split(X_train_val, test_size=val_size_relative, random_state=42)
        break

    root_dir = f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/{tumor}" # image paths

    # Train, test and validation data splitting
    slide_paths = glob(os.path.join(root_dir, "*.tiff"))
    slide_paths.sort()

    X_train_val, X_test = train_test_split(slide_paths, test_size=0.15, random_state=42)
    val_size_relative = 0.15 / (1.0 - 0.15)
    X_train, X_val = train_test_split(X_train_val, test_size=val_size_relative, random_state=42)

    if tumor == tumour_types[tumour_id]:
        # Checking the accuracy of the split
        print(f"Original dataset size: {len(slide_paths)}")
        print(f"Training set size: {len(X_train)}")
        print(f"Validation set size: {len(X_val)}")
        print(f"Test set size: {len(X_test)}")
        break

    general_train_val.extend(X_train_val)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())

# Custom dataset wrapper
training_data = WSITile(X_train, ann_json, tile_size=tile_size, transform=get_transform())
val_data = WSITile(X_val, ann_json, tile_size=tile_size, transform=transforms.ToTensor())

# Data wrapper for deep learning
trainLoader = DataLoader(training_data, batch_size=6, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
valLoader = DataLoader(val_data, batch_size=6, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

# Custom anchor sizes for regions proposal regions

anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)), # original/default sizes
        #sizes=((32,), (48,), (56,), (64,), (128,)), custom sizes
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
)

# def get_model():
#     if resNet:
#         ## Resnet50
#         model_res = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
#
#         # Replace the box predictor
#         in_features_box = model_res.roi_heads.box_predictor.cls_score.in_features
#         model_res.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)
#
#         # Replace the mask predictor
#         in_features_mask = model_res.roi_heads.mask_predictor.conv5_mask.in_channels
#         hidden_layer = 256
#         model_res.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
#         model_res.to(device)
#
#         return model_res
#
#     else:
#         ## ConvNext
#         backbone = convnext_fpn_backbone( 'convnext_tiny', 5 )
#         model = MaskRCNN( backbone, num_classes=8, max_size=512, min_size=512)
#         model.to(device)
#
#         return model


## Resnet50
if resNet:
    model_resNet_maskRcnn = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT, rpn_anchor_generator=anchor_generator)

    # Replace the box predictor
    in_features_box = model_resNet_maskRcnn.roi_heads.box_predictor.cls_score.in_features
    model_resNet_maskRcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # Replace the mask predictor
    in_features_mask = model_resNet_maskRcnn.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model_resNet_maskRcnn.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    model_resNet_maskRcnn = model_resNet_maskRcnn.to(device)

    # resNet Optimizer
    params_resNet = [p for p in model_resNet_maskRcnn.parameters() if p.requires_grad]
    optimizer_resNet = torch.optim.SGD(params_resNet, lr=0.001, momentum=0.9) #, weight_decay=0.0001)

    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer_resNet, step_size=80, gamma=0.1)
    #scheduler = CosineAnnealingLR(optimizer_resNet, T_max=90, eta_min=0)

    # Training
    best_f1_res = 0.0

    print("Starting ResNet...")
    for t in tqdm(range(epochs)):

        print(f'EPOCH {t + 1} --------------------')

        train_loss = train(trainLoader, model_resNet_maskRcnn, optimizer_resNet, logs, device)
        #bbox, segm = test(t, valLoader, model_resNet_maskRcnn, device, metric)
        f1_score, precision, recall, cm = run_midog_evaluation(valLoader, model_resNet_maskRcnn, device)

        experiment.log_metric("ResNet_train_loss", train_loss, epoch=t + 1)
        #experiment.log_metric("ResNet_bbox_mAP", bbox, epoch=t + 1)
        #experiment.log_metric("ResNet_segm_mAP", segm, epoch=t + 1)
        experiment.log_metric("ResNet_f1", f1_score, epoch=t + 1)
        experiment.log_metric("ResNet_precision", precision, epoch=t + 1)
        experiment.log_metric("ResNet_recall", recall, epoch=t + 1)

        # Save the best model
        if f1_score > best_f1_res:
            best_f1_res = f1_score
            print(f"New best f1 score: {best_f1_res:.4f}! Saving model...")

            best_model=f"best_{model_name}.pth"
            os.makedirs("models/resnet", exist_ok=True)
            torch.save(model_resNet_maskRcnn.state_dict(),f'models/resnet/{best_model}')

            experiment.log_metric("best_model_epoch", best_f1_res, epoch=t + 1)
            experiment.log_model(
                name=best_model,
                file_or_folder=f'models/resnet/{best_model}'
            )

            # Save best model epoch number and associated f1 score in a json file
            # val = "Epoch: " + str(t+1) + " f1:" + str(f1_score)
            # best_model_epoch_json = {best_model: val}
            # if os.path.exists("test/jsons/best_models_epoch.json") and os.path.getsize("test/jsons/best_models_epoch.json") > 0:
            #     with open("test/jsons/best_models_epoch.json", "r") as f:
            #         data1 = json.load(f)
            # else:
            #     data1 = {}  # File doesn't exist or is empty
            #
            # data1.update(best_model_epoch_json)
            #
            # with open("test/jsons/best_models_epoch.json", "w") as f:
            #     json.dump(data1, f, indent=4)

        # Save model every 50 epoch as well to be safe
        if (t+1) % 50 == 0:
            torch.save(model_resNet_maskRcnn.state_dict(), f'models/resnet/{model_name}_e{t+1}.pth')

        #scheduler.step()

    print("Mask R-CNN ResNet Done!")

else:
    ## ConvxNet

    # # This is a simplified wrapper to make ConvNeXt behave like a Torchvision backbone
    # class ConvNeXtBackbone(torch.nn.Sequential):
    #     def __init__(self, backbone_model):
    #         super().__init__(backbone_model)
    #         self.out_channels = 768
    #
    #
    # # Create the backbone
    # backbone = ConvNeXtBackbone(convNet_backbone)
    # # Define anchor generator (standard for Mask R-CNN)
    # anchor_generator = AnchorGenerator(
    #     sizes=((8, 16, 32, 64, 128),),
    #     aspect_ratios=((0.5, 1.0, 2.0),) * 5
    # )
    # # Define the ROI Pooler
    # roi_pooler = torchvision.ops.MultiScaleRoIAlign(
    #     featmap_names=['0'],  # Use the last feature map layer
    #     output_size=7,
    #     sampling_ratio=2
    # )
    # mask_roi_pooler = torchvision.ops.MultiScaleRoIAlign(
    #     featmap_names=['0'],
    #     output_size=28,
    #     sampling_ratio=2
    # )
    # # Assemble the final model
    # model_convNet_maskRcnn = MaskRCNN(
    #     convNet_backbone,
    #     num_classes=8,  # Background + Your Object
    #     rpn_anchor_generator=anchor_generator,
    #     box_roi_pool=roi_pooler,
    #     mask_roi_pool=mask_roi_pooler
    # )
    # # 1. Replace the box predictor
    # in_features_box = model_convNet_maskRcnn.roi_heads.box_predictor.cls_score.in_features
    # model_convNet_maskRcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)
    #
    # # 2. Replace the mask predictor
    # in_features_mask = model_convNet_maskRcnn.roi_heads.mask_predictor.conv5_mask.in_channels
    # print(in_features_mask)
    # hidden_layer = 256
    # model_convNet_maskRcnn.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)

    convnext = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features

    backbone = BackboneWithFPN(
        backbone=convnext,
        # Feature stages to use
        return_layers={
            "1": "0",
            "3": "1",
            "5": "2",
            "7": "3",
        },
        # Channels corresponding to stages above
        in_channels_list=[96, 192, 384, 768], # channel dimensions
        # FPN output channels
        out_channels=256,
    )

    model_convNet_maskRcnn = MaskRCNN(backbone, num_classes=num_classes, min_size=tile_size, max_size=tile_size)
    model_convNet_maskRcnn.to(device)

    # Optimizer
    params = [p for p in model_convNet_maskRcnn.parameters() if p.requires_grad]
    optimizer_conv = torch.optim.SGD(params, lr=0.001, momentum=0.9) #, weight_decay=0.0001)
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer_conv, step_size=100, gamma=0.1)

    # Training
    best_f1_conv=0.0

    print("Starting ConvNet...")
    for t in tqdm(range(epochs)):

        print(f'EPOCH {t + 1} --------------------')

        train_loss = train(trainLoader, model_convNet_maskRcnn, optimizer_conv, logs, device)
        #bbox, segm = test(t, valLoader, model_convNet_maskRcnn, device, metric)
        f1_score, precision, recall, cm = run_midog_evaluation(valLoader, model_convNet_maskRcnn, device)

        experiment.log_metric("conv_train_loss", train_loss, epoch=t + 1)
        #experiment.log_metric("conv_bbox_mAP", bbox, epoch=t + 1)
        #experiment.log_metric("conv_segm_mAP", segm, epoch=t + 1)
        experiment.log_metric("conv_f1", f1_score, epoch=t + 1)
        experiment.log_metric("conv_precision", precision, epoch=t + 1)
        experiment.log_metric("comv_recall", recall, epoch=t + 1)

        # Save the best model
        if f1_score > best_f1_conv:
            best_f1_conv = f1_score
            print(f"New best f1 score: {best_f1_conv:.4f}! Saving model...")
            best_model=f"best_{model_name}.pth"
            os.makedirs("models/convnext", exist_ok=True)
            torch.save(model_convNet_maskRcnn.state_dict(),  f'models/convnext/{best_model}')

            experiment.log_metric("best_model_epoch", best_f1_conv, epoch=t + 1)
            experiment.log_model(
                name=best_model,
                file_or_folder=f'models/convnext/{best_model}'
            )

            # Save best model epoch number in a json file
            # val = "Epoch: " + str(t + 1) + " f1:" + str(f1_score)
            # best_model_epoch_json = {best_model: val}
            # if os.path.exists("test/jsons/best_models_epoch.json") and os.path.getsize("test/jsons/best_models_epoch.json") > 0:
            #     with open("test/jsons/best_models_epoch.json", "r") as f:
            #         data1 = json.load(f)
            # else:
            #     data1 = {}  # File doesn't exist or is empty
            #
            # data1.update(best_model_epoch_json)
            #
            # with open("test/jsons/best_models_epoch.json", "w") as f:
            #     json.dump(data1, f, indent=4)

        # Save model every 50 epoch as well to be safe
        if (t + 1) % 50 == 0:
            torch.save(model_convNet_maskRcnn.state_dict(), f'models/convnext/model_{model_name}_e{t+1}.pth')

        #scheduler.step()

    print("Mask R-CNN ConvNet Done!")

experiment.end()

## Visualize

# Load a pre-trained model (COCO dataset weights)
# model = model_resNet_maskRcnn if resNet else model_convNet_maskRcnn
# model.to(device)
#
# # Load your trained weights
# model.load_state_dict(torch.load('models/models_human_melanoma/model_resNet_e100_cross1.pth')) if resNet else model.load_state_dict(
#     torch.load(f'models/model_convNet_e100_melanoma_c100.pth'))
# model.eval()
#
# originals = []
# masked_results = []
#
# test_dir = "test/plots"
# os.makedirs(test_dir, exist_ok=True)
#
# # Create a list to store indices that actually have cells
# indices_with_masks = []
#
# # Scan the dataset until we find 3 images with annotations
# for i in range(len(test_data)):
#     _, target = test_data[i]
#     if len(target['labels']) > 0:  # Check if there are any boxes/masks
#         indices_with_masks.append(i)
#     if len(indices_with_masks) == 3:
#         break
#
# indices = indices_with_masks
# fig, axes = plt.subplots(2, 3, figsize=(15, 10))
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
# filename = "test1_resNet_e10.png" if resNet else "test_convNet_e10.png"
# plt.savefig(os.path.join(test_dir, filename))
#
# plt.show()
