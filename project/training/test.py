import numpy as np
from scipy.optimize import linear_sum_assignment


# ----------------------------
# COCO category mapping (official 80 classes)
# ----------------------------
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase",
    "frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl",
    "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake",
    "chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

COCO_ID_TO_INDEX = {i + 1: i for i in range(7)}  # COCO ids are 1..90 (mapped subset)


# ----------------------------
# helper: centroid
# ----------------------------
def get_centroid_from_box(box):
    xmin, ymin, xmax, ymax = box
    return [(xmin + xmax) / 2.0, (ymin + ymax) / 2.0]


# ----------------------------
# main evaluation
# ----------------------------
def evaluate_coco_midog_style(
    all_ground_truths,
    all_predictions,
    radius=30
):
    """
    COCO-safe MIDOG-style evaluation:
    - centroid matching (Hungarian + radius)
    - classification-aware confusion matrix
    """

    num_classes = 7
    bg = num_classes

    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int32)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for gt, pred in zip(all_ground_truths, all_predictions):

        gt_centroids = np.array(gt["centroids"])
        pred_centroids = np.array(pred["centroids"])

        gt_labels = gt["labels"]
        pred_labels = pred["labels"]

        num_gt = len(gt_centroids)
        num_pred = len(pred_centroids)

        # ------------------------
        # edge cases
        # ------------------------
        if num_gt == 0:
            for p in pred_labels:
                cm[bg][COCO_ID_TO_INDEX[p]] += 1
            total_fp += num_pred
            continue

        if num_pred == 0:
            for g in gt_labels:
                cm[COCO_ID_TO_INDEX[g]][bg] += 1
            total_fn += num_gt
            continue

        # ------------------------
        # distance matrix
        # ------------------------
        diff = gt_centroids[:, None, :] - pred_centroids[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        gt_ind, pred_ind = linear_sum_assignment(dist_matrix)

        matched_gt = set()
        matched_pred = set()

        # ------------------------
        # matches
        # ------------------------
        for g, p in zip(gt_ind, pred_ind):
            if dist_matrix[g, p] <= radius:

                gt_cls = COCO_ID_TO_INDEX[gt_labels[g]]
                pr_cls = COCO_ID_TO_INDEX[pred_labels[p]]

                cm[gt_cls][pr_cls] += 1

                matched_gt.add(g)
                matched_pred.add(p)

                total_tp += 1

        # ------------------------
        # FN (missed GT)
        # ------------------------
        for g in range(num_gt):
            if g not in matched_gt:
                gt_cls = COCO_ID_TO_INDEX[gt_labels[g]]
                cm[gt_cls][bg] += 1
                total_fn += 1

        # ------------------------
        # FP (extra predictions)
        # ------------------------
        for p in range(num_pred):
            if p not in matched_pred:
                pr_cls = COCO_ID_TO_INDEX[pred_labels[p]]
                cm[bg][pr_cls] += 1
                total_fp += 1

    # ------------------------
    # final metrics
    # ------------------------
    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall = total_tp / (total_tp + total_fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return f1, precision, recall, cm