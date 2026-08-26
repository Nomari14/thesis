import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


CLASS_NAMES = [
    "prophase", "prometaphase", "metaphase", "anaphase",
    "telophase", "non-mitotic (negative)", "atypical mitotic figures"
]

NUM_CLASSES = len(CLASS_NAMES)

# Change these if your COCO category IDs are different
CATEGORY_ID_TO_INDEX = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}


def get_centroid_from_box(box):
    xmin, ymin, xmax, ymax = box
    return [(xmin + xmax) / 2.0, (ymin + ymax) / 2.0]


def evaluate_midog2022(all_ground_truths, all_predictions, radius=30):
    """MIDOG-style centroid matching + confusion matrix."""

    bg = NUM_CLASSES
    cm = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int32)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for gt, pred in zip(all_ground_truths, all_predictions):
        gt_centroids = np.asarray(gt["centroids"], dtype=np.float32)
        pred_centroids = np.asarray(pred["centroids"], dtype=np.float32)
        gt_labels = np.asarray(gt["labels"], dtype=np.int64)
        pred_labels = np.asarray(pred["labels"], dtype=np.int64)

        num_gt = len(gt_centroids)
        num_pred = len(pred_centroids)

        if num_gt == 0:
            for label in pred_labels:
                cm[bg, CATEGORY_ID_TO_INDEX[int(label)]] += 1
            total_fp += num_pred
            continue

        if num_pred == 0:
            for label in gt_labels:
                cm[CATEGORY_ID_TO_INDEX[int(label)], bg] += 1
            total_fn += num_gt
            continue

        diff = gt_centroids[:, None, :] - pred_centroids[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        gt_indices, pred_indices = linear_sum_assignment(dist_matrix)

        matched_gt = set()
        matched_pred = set()

        for g, p in zip(gt_indices, pred_indices):
            if dist_matrix[g, p] <= radius:
                gt_cls = CATEGORY_ID_TO_INDEX[int(gt_labels[g])]
                pred_cls = CATEGORY_ID_TO_INDEX[int(pred_labels[p])]

                cm[gt_cls, pred_cls] += 1
                matched_gt.add(g)
                matched_pred.add(p)
                total_tp += 1

        for g in range(num_gt):
            if g not in matched_gt:
                gt_cls = CATEGORY_ID_TO_INDEX[int(gt_labels[g])]
                cm[gt_cls, bg] += 1
                total_fn += 1

        for p in range(num_pred):
            if p not in matched_pred:
                pred_cls = CATEGORY_ID_TO_INDEX[int(pred_labels[p])]
                cm[bg, pred_cls] += 1
                total_fp += 1

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return f1, precision, recall, cm


def run_midog_evaluation(data_loader, model, device, conf_threshold=0.25, radius=30):
    """Run Mask R-CNN inference and calculate MIDOG F1, precision, recall and CM."""

    model.eval()
    all_ground_truths = []
    all_predictions = []

    print("Extracting centroids for evaluation...")

    with torch.no_grad():
        for images, targets in data_loader:
            images_device = [img.to(device) for img in images]
            outputs = model(images_device)

            for target, output in zip(targets, outputs):
                # Ground truth
                gt_boxes = target["boxes"].cpu().numpy()
                gt_labels = target["labels"].cpu().numpy()
                gt_centroids = [get_centroid_from_box(box) for box in gt_boxes]

                all_ground_truths.append({
                    "centroids": gt_centroids,
                    "labels": gt_labels
                })

                # Predictions
                pred_boxes = output["boxes"].cpu().numpy()
                pred_scores = output["scores"].cpu().numpy()
                pred_labels = output["labels"].cpu().numpy()

                valid = pred_scores >= conf_threshold
                pred_boxes = pred_boxes[valid]
                pred_labels = pred_labels[valid]

                pred_centroids = [get_centroid_from_box(box) for box in pred_boxes]

                all_predictions.append({
                    "centroids": pred_centroids,
                    "labels": pred_labels
                })

    f1, precision, recall, cm = evaluate_midog2022(
        all_ground_truths, all_predictions, radius=radius
    )

    print(f"F1: {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
    print("Confusion matrix shape:", cm.shape)
    print(cm)

    return f1, precision, recall, cm