import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import cv2
from pycocotools import mask as maskUtils
import torchvision.ops as ops


def apply_global_nms(results, iou_thresh=0.5):
    if not results:
        return []

    # Extract boxes, scores, and category IDs
    boxes = torch.tensor([r["bbox"] for r in results])
    # Convert [x, y, w, h] to [x1, y1, x2, y2]
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]

    scores = torch.tensor([r["score"] for r in results])
    categories = torch.tensor([r["category_id"] for r in results])

    # Use batched_nms to handle different classes separately
    keep = ops.batched_nms(boxes, scores, categories, iou_thresh)

    return [results[i] for i in keep]


def encode_mask_rle(mask, x1, y1, w, h, full_h, full_w):

    bin_mask = (mask > 0.5).astype(np.uint8)
    rescaled_mask = cv2.resize(bin_mask, (int(w), int(h)), interpolation=cv2.INTER_NEAREST)

    # Create a full-size canvas but ONLY for the area around the bbox
    full_mask = np.zeros((full_h, full_w), dtype=np.uint8, order="F")

    # Define bounds to prevent indexing errors
    y_start, x_start = int(y1), int(x1)
    y_end = min(y_start + int(h), full_h)
    x_end = min(x_start + int(w), full_w)

    # Place the resized mask onto the full canvas and slice the rescaled_mask in case the bbox goes off the edge of the slide
    full_mask[y_start:y_end, x_start:x_end] = rescaled_mask[0:(y_end - y_start), 0:(x_end - x_start)]

    # Encode the full-image mask
    rle = maskUtils.encode(full_mask)
    rle["counts"] = rle["counts"].decode("utf-8")

    return rle

    # Convert predictions to COCO format
def convert_to_coco_results(outputs, targets, coco_gt):
    results = []

    for output, target in zip(outputs, targets):

        img_id = target["image_id"].item()
        offset_x = target["tile_x"].item()
        offset_y = target["tile_y"].item()
        ds = target["ds"].item()

        # get correct size for this slide
        img_info = coco_gt.imgs[img_id]
        full_w = img_info["width"]
        full_h = img_info["height"]

        boxes = output["boxes"].cpu().numpy()
        scores = output["scores"].cpu().numpy()
        labels = output["labels"].cpu().numpy()
        masks = output["masks"].cpu().numpy()

        for i in range(len(boxes)):
            if scores[i] < 0.3: # might want to change it
                continue

            x1, y1, x2, y2 = boxes[i]

            # scale + shift
            x1 = x1 * ds + offset_x
            x2 = x2 * ds + offset_x
            y1 = y1 * ds + offset_y
            y2 = y2 * ds + offset_y

            w = x2 - x1
            h = y2 - y1

            if w < 1 or h < 1:
                continue

            rle = encode_mask_rle(masks[i, 0], x1, y1, w, h, full_h, full_w)

            if rle is None:
                continue

            # # Inside convert_to_coco_results loop
            # print(f"DEBUG: Image {img_id} | Offset: ({offset_x}, {offset_y}) | Scale: {ds}")
            # print(f"DEBUG: Pred Box (Full-Scale): [{x1}, {y1}, {w}, {h}]")
            #
            # # Check ground truth for this image
            # gt_anns = coco_gt.getAnnIds(imgIds=[img_id])
            # real_box = coco_gt.loadAnns(gt_anns)[0]['bbox']
            # print(f"DEBUG: Real Box (Full-Scale): {real_box}")

            results.append({
                "image_id": int(img_id),
                "category_id": int(labels[i]),
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(scores[i]),
                "segmentation": rle,
            })

    return results

def test2(epoch, dataset, test_dataloader, model, device):
    model.eval()
    results=[]

    final_metrics = {"bbox_mAP": 0.0, "segm_mAP": 0.0}

    coco_gt = COCO(dataset)

    with torch.no_grad():
        for X, y in test_dataloader:
            images = [img.to(device) for img in X]
            targets = [{k: v.to(device) for k, v in t.items()} for t in y]

            pred = model(images)
            image_ids = [t["image_id"].item() for t in targets]

            res = convert_to_coco_results(pred, targets, coco_gt)
            results.extend(res)

        results = apply_global_nms(results)  # Clean up overlaps

        print(f"Total detections found: {len(results)}")

        if len(results) > 0:
            coco_dt = coco_gt.loadRes(results)
            for iou_type in ["bbox", "segm"]:
                print(f"DEBUG: Starting {iou_type} evaluation...")
                coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
                coco_eval.evaluate()

                print(f"DEBUG: {iou_type} evaluate() finished.")
                coco_eval.accumulate()
                coco_eval.summarize()

                final_metrics[f"{iou_type}_mAP"] = coco_eval.stats[0]

        else:
            print("WARNING: No detections were found above the threshold. Skipping evaluation.")
            print(f"\n--- End of epoch {epoch + 1}---")
            print(f"Box  mAP: {0.0}")
            print(f"Mask mAP: {0.0}")

        print(f"\n--- End of epoch {epoch + 1}---")
        print(f"\nTest2")
        print(f"Box  mAP: {final_metrics['bbox_mAP']:.4f}")
        print(f"Mask mAP: {final_metrics['segm_mAP']:.4f}")

    return final_metrics['bbox_mAP'], final_metrics['segm_mAP']