import os
import random
from glob import glob
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
import numpy as np
from pathlib import Path
import sys
import torch
from torch.utils.data import Dataset
import cv2
from numpy import asarray
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
import torchvision.transforms as transforms
import pyvips
import openslide
from PIL import Image
import shutil
from pathlib import Path
import json


def fold_id_json(root_dir, cancer):
    slide_paths = glob(os.path.join(root_dir, "*.tiff"))  # Add other extensions if needed
    slides = {}  # Cache for opened slide objects per worker

    print(f"Dataset consists of {len(slide_paths)} images.")

    # 3-fold cross validation
    slides_cross = []

    pool = [(i % 3) + 1 for i in range(len(slide_paths))]
    random.shuffle(pool)

    paths = dict(zip(slide_paths, pool))
    filename= cancer + ".json"
    with open(filename, "w") as f:
        json.dump(paths, f)

fold_id_json("/storage02/noorimaria24/dev/Thesis_project/thesis_project/data/human_breast_cancer", "human_breast_cancer")


# with open("human_melanoma.json") as f:
#     d = json.load(f)
#
# for k,v in d.items():
#     print(k)


