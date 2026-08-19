import time
import os
import sys
from comet_ml import Experiment
import torch  # pytorch basic package
import torchvision
from torch import nn  # neural net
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
from test import test
from test2 import test2
from torchvision.utils import draw_segmentation_masks, draw_bounding_boxes
from torchvision.io import read_image
from torchvision.transforms.functional import to_pil_image
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
import torchvision.models.convnext
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from glob import glob
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
import torchvision.transforms as transforms


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from project.prepocess.opensltile import WSITile, get_transform

experiment = Experiment(
    api_key="9KIYJfT2UkG4oxOeqq7FpkbId",
    project_name="mitodest"
)

cross_id= 1
tumour_id = 1

match tumour_id:
    case 1:
        tumour_type = "human_breast_cancer"
    case 2:
        tumour_type = "human_melanoma"
    case 3:
        tumour_type = "human_neuroendocrine_tumor"
    case _:
        raise ValueError(f"Invalid tumour_id: {tumour_id}. Expected 1, 2, or 3.")

print(cross_id)
experiment.set_name(f"res_{tumour_type}_e150_c{cross_id}")

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())

training_data = WSITile(f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/{tumour_type}",
                        "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json",
                        fold_json= f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/project/training/utils/{tumour_type}.json",
                        train=True,
                        cross=cross_id,
                        transform=get_transform())

test_data = WSITile(f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/{tumour_type}",
                    "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json",
                    fold_json=f"/storage02/noorimaria24/dev/Thesis_project/thesis_project/project/training/utils/{tumour_type}.json",
                    train=False,
                    cross=cross_id,
                    transform=transforms.ToTensor())

trainLoader = DataLoader(training_data, batch_size=10, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
testLoader = DataLoader(test_data, batch_size=10, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

epochs = 150
logs = 1000
loss = nn.CrossEntropyLoss()
num_classes = 8  # background + your classes
resNet = True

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
#         convNet_backbone = torchvision.models.convnext_small(weight=ConvNeXt_Small_Weights.DEFAULT).features
#         convNet_backbone.out_channels = 768
#
#         # This is a simplified wrapper to make ConvNeXt behave like a Torchvision backbone
#         # class ConvNeXtBackbone(torch.nn.Sequential):
#         #     def __init__(self, backbone_model):
#         #         super().__init__(backbone_model)
#         #         self.out_channels = 768
#
#         # Create the backbone
#         # Define anchor generator (standard for Mask R-CNN)
#         anchor_generator = AnchorGenerator(
#             sizes=((8, 16, 32, 64, 128),),
#             aspect_ratios=((0.5, 1.0, 2.0),) * 5
#         )
#         # Define the ROI Pooler
#         roi_pooler = torchvision.ops.MultiScaleRoIAlign(
#             featmap_names=['0'],  # Use the last feature map layer
#             output_size=7,
#             sampling_ratio=2
#         )
#         mask_roi_pooler = torchvision.ops.MultiScaleRoIAlign(
#             featmap_names=['0'],
#             output_size=28,
#             sampling_ratio=2
#         )
#         # Assemble the final model
#         model = MaskRCNN(
#             convNet_backbone,
#             num_classes=8,  # Background + Your Object
#             rpn_anchor_generator=anchor_generator,
#             box_roi_pool=roi_pooler,
#             mask_roi_pool=mask_roi_pooler
#         )
#         # 1. Replace the box predictor
#         in_features_box = model.roi_heads.box_predictor.cls_score.in_features
#         model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)
#
#         # 2. Replace the mask predictor
#         in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
#         print(in_features_mask)
#         hidden_layer = 256
#         model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
#         model.to(device)
#
#         return model


## Resnet50
if resNet:
    model_resNet_maskRcnn = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)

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
    optimizer_resNet = torch.optim.SGD(params_resNet, lr=0.001)

    # model_resNet_maskRcnn.load_state_dict(
    #     torch.load(
    #         f'models/models_human_melanoma/model_resNet_e100_cross{cross_id}.pth'))

    ##Training
    train_losses_resNet = []
    metric_bbox_resNet = []
    metric_segm_resNet = []
    metric_mAP_resNet = []
    t0 = time.time()

    print("Starting ResNet...")
    for t in tqdm(range(epochs)):
        print(f'EPOCH {t + 1} --------------------')

        train_loss = train(trainLoader, model_resNet_maskRcnn, loss, optimizer_resNet, logs, device)
        train_losses_resNet.append(train_loss.item() if torch.is_tensor(train_loss) else train_loss)

        metric = test(t, testLoader, model_resNet_maskRcnn, device)
        metric_mAP_resNet.append(metric.item() if torch.is_tensor(metric) else metric)

        experiment.log_metric("ResNet_train_loss", train_loss, epoch=t + 1)
        experiment.log_metric("ResNet_metric_mAP", metric, epoch=t + 1)

        if (t+1) % 5 == 0:
            torch.save(model_resNet_maskRcnn.state_dict(), f'models/model_resNet_{tumour_type}_e{t+1}_c{cross_id}.pth')
            bbox, segm = test2(t, "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json", testLoader, model_resNet_maskRcnn, device)

            metric_bbox_resNet.append(bbox.item() if torch.is_tensor(bbox) else bbox)
            metric_segm_resNet.append(segm.item() if torch.is_tensor(segm) else segm)

            experiment.log_metric("ResNet_bbox_mAP", bbox, epoch=t + 1)
            experiment.log_metric("ResNet_segm_mAP", segm, epoch=t + 1)

            # elapsed_resnet = int((time.time() - t0) / 60)
            #
            # with open(f'/storage02/noorimaria24/dev/Thesis_project/thesis_project/project/training/test/jsons/output_resNet_BreastCancer_e150_c{cross_id}.json', 'w') as f:
            #     json.dump({
            #         f"elapsed_time_min{t+1}": elapsed_resnet,
            #         f"test_mAP{t+1}": metric_test_resNet,
            #         f"test_pytorch{t+1}": metric_test2_resNet,
            #         f"train_loss{t+1}": train_losses_resNet,
            #     }, f, indent=4)

    print("Mask R-CNN ResNet Done!")

else:
    ## ConvxNet
    convNet_backbone = torchvision.models.convnext_tiny(weight=ConvNeXt_Tiny_Weights.DEFAULT).features
    convNet_backbone.out_channels = 768


    # This is a simplified wrapper to make ConvNeXt behave like a Torchvision backbone
    class ConvNeXtBackbone(torch.nn.Sequential):
        def __init__(self, backbone_model):
            super().__init__(backbone_model)
            self.out_channels = 768


    # Create the backbone
    backbone = ConvNeXtBackbone(convNet_backbone)
    # Define anchor generator (standard for Mask R-CNN)
    anchor_generator = AnchorGenerator(
        sizes=((8, 16, 32, 64, 128),),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
    )
    # Define the ROI Pooler
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],  # Use the last feature map layer
        output_size=7,
        sampling_ratio=2
    )
    mask_roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=28,
        sampling_ratio=2
    )
    # Assemble the final model
    model_convNet_maskRcnn = MaskRCNN(
        convNet_backbone,
        num_classes=8,  # Background + Your Object
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        mask_roi_pool=mask_roi_pooler
    )
    # 1. Replace the box predictor
    in_features_box = model_convNet_maskRcnn.roi_heads.box_predictor.cls_score.in_features
    model_convNet_maskRcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # 2. Replace the mask predictor
    in_features_mask = model_convNet_maskRcnn.roi_heads.mask_predictor.conv5_mask.in_channels
    print(in_features_mask)
    hidden_layer = 256
    model_convNet_maskRcnn.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    model_convNet_maskRcnn.to(device)

    # optimizer
    params = [p for p in model_convNet_maskRcnn.parameters() if p.requires_grad]
    optimizer_conv = torch.optim.SGD(params, lr=0.001, momentum=0.9)

    ## Training
    train_losses_conv = []
    metric_bbox_conv = []
    metric_segm_conv = []
    metric_mAP = []
    t0 = time.time()

    print("Starting ConvNet...")
    for t in tqdm(range(epochs)):
        print(f'EPOCH {t + 1} --------------------')

        train_loss = train(trainLoader, model_convNet_maskRcnn, loss, optimizer_conv, logs, device)
        train_losses_conv.append(train_loss.item() if torch.is_tensor(train_loss) else train_loss)

        metric = test(t, testLoader, model_convNet_maskRcnn, device)
        metric_mAP.append(metric.item() if torch.is_tensor(metric) else metric)

        experiment.log_metric("ResNet_train_loss", train_loss, epoch=t + 1)
        experiment.log_metric("ResNet_metric_mAP", metric, epoch=t + 1)

        if (t + 1) % 5 == 0:
            bbox, segm = test2(t, "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json", testLoader, model_convNet_maskRcnn, device)
            metric_bbox_conv.append(bbox.item() if torch.is_tensor(bbox) else bbox)
            metric_segm_conv.append(segm.item() if torch.is_tensor(segm) else segm)

            experiment.log_metric("ResNet_bbox_mAP", bbox, epoch=t + 1)
            experiment.log_metric("ResNet_segm_mAP", segm, epoch=t + 1)

            torch.save(model_convNet_maskRcnn.state_dict(), f'models/model_convNext_{tumour_type}_e100_c{cross_id}.pth')
        #     elapsed_conv = int((time.time() - t0) / 60)
        #
        #     with open(f'test/jsons/output_convNext_melanoma_e100_c{cross_id}.json', 'w') as f:
        #         json.dump({
        #             f"elapsed_time{t+1}": elapsed_conv,
        #             f"test_mAP{t+1}": metric_bbox_conv,
        #             f"test_pytorch{t+1}": metric_segm_conv,
        #             f"train_loss{t+1}": train_losses_conv,
        #         }, f, indent=4)

        #torch.save(model_convNet_maskRcnn.state_dict(), f'models/model_convNext_melanoma_e100_{cross_id}.pth')
        print("Mask R-CNN ConvNet Done!")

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
