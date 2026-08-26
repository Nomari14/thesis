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


def convert_to_openslide_format(input_path, output_path):
    # Load the image
    image = pyvips.Image.new_from_file(input_path, access='sequential')

    # Save with parameters that OpenSlide requires
    image.tiffsave(
        output_path,
        tile=True,
        pyramid=True,
        compression="jpeg",
        tile_width=256,
        tile_height=256,
        bigtiff=True  # Use BigTIFF if your files are > 4GB
    )

class WSITile(Dataset):
    def __init__(self, root_dir, annotation_file, tile_size=1024, level=0, transform=None):
        self.slide_paths = root_dir
        self.tile_size = tile_size
        self.level = level
        self.transform = transform
        self.coco = COCO(annotation_file)

        #self.slide_paths = glob(os.path.join(root_dir, "*.tiff"))  # Add other extensions if needed
        self.slides = {}  # Cache for opened slide objects per worker

        print(f"Dataset consists of {len(self.slide_paths)} images.")

        ## If not standard tiff file then convert
        self.slides_path_tiff_convert = []

        for p in self.slide_paths:
            p_path = Path(p)

            try:
                # Try opening with OpenSlide first
                slide = openslide.OpenSlide(str(p_path))
                print(f"Success! {p_path.name} is OpenSlide compatible. Levels found: {slide.level_count}")
                self.slides_path_tiff_convert.append(str(p_path))

            except Exception:
                # If OpenSlide fails, assume it's a standard flat TIFF and attempt conversion
                print(f"OpenSlide failed for {p_path.name}. Attempting conversion to OpenSlide format...")
                temp_path = p_path.with_name(f"{p_path.stem}_temp.tiff")

                try:
                    # 1. Convert source to a temporary file
                    convert_to_openslide_format(str(p_path), str(temp_path))

                    # 2. Overwrite the original file with the converted one
                    shutil.move(str(temp_path), str(p_path))

                    self.slides_path_tiff_convert.append(str(p_path))
                    print(f"Successfully updated {p_path.name} to OpenSlide format.")

                except Exception as e:
                    print(f"Failed to convert {p_path.name}: {e}")
                    # Clean up temp file if it was created before the crash
                    if temp_path.exists():
                        temp_path.unlink()


        print(f"Dataset consists of {len(self.slides_path_tiff_convert)} images after tiff conversion.")

        # Build the Global Index Map
        self.tile_data = []

        for path in self.slides_path_tiff_convert:
            print(path)
            # We open briefly to get dimensions
            temp_slide = openslide.OpenSlide(str(path))
            w, h = temp_slide.level_dimensions[level]
            ds = int(temp_slide.level_downsamples[level])

            # Calculate grid for this specific slide
            for y in range(0, h, tile_size):
                for x in range(0, w, tile_size):
                    # Store (path, x_level0, y_level0)
                    self.tile_data.append({
                        'path': str(path),
                        'coords': (x * ds, y * ds),
                        'ds': ds,
                        'image_id': os.path.basename(path).split('.')[0]
                    })
            temp_slide.close()

        print(f"{len(self.tile_data)} tiles made from images.")

        # After building self.tile_data
        total_tiles = len(self.tile_data)

        positive_tiles = 0
        for tile in self.tile_data:
            x, y = tile['coords']
            ds = tile['ds']
            image_id = int(tile['image_id'])

            ann_ids = self.coco.getAnnIds(imgIds=image_id)
            annotations = self.coco.loadAnns(ann_ids)

            x_tile_end = x + (self.tile_size * ds)
            y_tile_end = y + (self.tile_size * ds)

            for ann in annotations:
                bx, by, bw, bh = ann['bbox']
                if bx < x_tile_end and bx + bw > x and by < y_tile_end and bh + by > y:
                    positive_tiles += 1
                    break  # only need one hit per tile

        print(f"Total tiles:    {total_tiles}")
        print(f"Positive tiles: {positive_tiles}")
        print(f"Negative tiles: {total_tiles - positive_tiles}")
        print(f"Positive ratio: {positive_tiles / total_tiles * 100:.2f}%")

    def __len__(self):
        return len(self.tile_data)

    def __getitem__(self, idx):
        tile = self.tile_data[idx]
        slide_path = tile['path']
        x_global, y_global = tile['coords']  # These are Level 0 coordinates
        ds = tile['ds']
        image_id = tile['image_id']

        # 1. Lazy Loading for OpenSlide (Worker safe)
        if slide_path not in self.slides:
            self.slides[slide_path] = openslide.OpenSlide(slide_path)
        slide = self.slides[slide_path]

        # 2. Read the Image Region
        img = slide.read_region((x_global, y_global), self.level, (self.tile_size, self.tile_size))
        img = img.convert('RGB')

        # 3. Handle Annotations
        filename = os.path.basename(slide_path)
        image_id = int(os.path.splitext(filename)[0])

        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(ann_ids)

        tile_boxes = []
        tile_labels = []
        tile_masks = []

        # Define tile boundaries in Level 0
        x_tile_start, y_tile_start = x_global, y_global
        x_tile_end = x_global + (self.tile_size * ds)
        y_tile_end = y_global + (self.tile_size * ds)

        for ann in annotations:
            # COCO bbox: [xmin, ymin, width, height] in Level 0
            x_box_start, y_box_start, width, height = ann['bbox']
            x_box_end = x_box_start + width
            y_box_end = y_box_start + height

            # Check if annotation overlaps with tile
            if x_box_start < x_tile_end and x_box_end > x_tile_start and y_box_start < y_tile_end and y_box_end > y_tile_start:

                full_mask = self.coco.annToMask(ann)

                mx = int(x_global)
                my = int(y_global)

                tile_size_L0 = int(self.tile_size * ds)

                t_mask = full_mask[my: my + tile_size_L0, mx: mx + tile_size_L0]

                # 2. Calculate pixel-level overlap percentage before resizing
                # total_pixels is the size of the whole object mask globally
                total_pixels = np.sum(full_mask)
                # inside_pixels is how many pixels of the mask made it into this tile
                inside_pixels = np.sum(t_mask)

                # Avoid division by zero for empty masks
                if total_pixels == 0:
                    continue

                # 3. STRICT FILTER: Only proceed if at least 50% of the mask is inside this tile
                if (inside_pixels / total_pixels) >= 0.5:

                    t_mask = cv2.resize(
                        t_mask.astype(np.uint8),
                        (self.tile_size, self.tile_size),
                        interpolation=cv2.INTER_NEAREST
                    )
                    # Ensure mask is exactly tile_size
                    if t_mask.shape != (self.tile_size, self.tile_size):
                        padded_t_mask = np.zeros((self.tile_size, self.tile_size), dtype=np.uint8)
                        padded_t_mask[:t_mask.shape[0], :t_mask.shape[1]] = t_mask
                        t_mask = padded_t_mask
                    tile_masks.append(torch.as_tensor(t_mask, dtype=torch.uint8))
                    # calulate local bounding box (0 to tile_size)
                    lx = max(0, (x_box_start - x_tile_start) / ds)
                    ly = max(0, (y_box_start - y_tile_start) / ds)
                    lw = min(self.tile_size, (x_box_end - x_tile_start) / ds) - lx
                    lh = min(self.tile_size, (y_box_end - y_tile_start) / ds) - ly
                    tile_boxes.append([lx, ly, lx + lw, ly + lh])
                    tile_labels.append(ann['category_id'])

        # 4. Prepare Target for torchvision/MaskRCNN
        if len(tile_boxes) == 0:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, self.tile_size, self.tile_size), dtype=torch.uint8),
                "tile_id": torch.tensor([idx]),  # Unique ID for this specific tile
                "image_id": torch.tensor([image_id]),
                "area": torch.as_tensor([], dtype=torch.float32),
                "iscrowd": torch.as_tensor([], dtype=torch.int64),
                "tile_x": torch.tensor([x_global]),  # position in WSI
                "tile_y": torch.tensor([y_global]),
                "ds": torch.tensor([ds])
            }
        else:
            target = {
                "boxes": torch.as_tensor(tile_boxes, dtype=torch.float32),
                "labels": torch.as_tensor(tile_labels, dtype=torch.int64),
                "masks": torch.stack(tile_masks),
                "tile_id": torch.tensor([idx]),
                "image_id": torch.tensor([image_id]),
                "area": (torch.as_tensor(tile_boxes)[:, 2] - torch.as_tensor(tile_boxes)[:, 0]) * (torch.as_tensor(tile_boxes)[:, 3] - torch.as_tensor(tile_boxes)[:, 1]),
                "iscrowd": torch.zeros(len(tile_boxes), dtype=torch.int64),
                "tile_x": torch.tensor([x_global]),  # position in WSI
                "tile_y": torch.tensor([y_global]),
                "ds": torch.tensor([ds])
            }

        if self.transform:
            img = self.transform(img)

        return img, target

def get_transform():
    transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=[0.5, 1.5], contrast=[0.8, 1], saturation=[0.8, 1], hue=[-0.5, 0.5]),
            transforms.ToTensor(),
        ])
    return transform_train

# ds_train = WSITile("data/human_melanoma", "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json", train=True, transform=get_transform())
# ds_test = WSITile("data/human_melanoma", "/storage02/noorimaria24/dev/Thesis_project/thesis_project/MIDOGpp_subtyping.json", train=False, transform=get_transform())
#
#
# def visualize_wsi_tiles(dataset, num_samples=10, show_masks=True, show_boxes=True):
#     import matplotlib.pyplot as plt
#     import torchvision.transforms.functional as F
#     from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
#
#     for i in range(min(num_samples, len(dataset))):
#         img, target = dataset[i]
#
#         # --- 1. Ensure tensor ---
#         if not isinstance(img, torch.Tensor):
#             img = F.to_tensor(img)
#
#         # --- 2. Convert to uint8 (required for drawing) ---
#         if img.dtype != torch.uint8:
#             img = (img * 255).clamp(0, 255).to(torch.uint8)
#
#         # --- 3. Clone for drawing ---
#         vis_img = img.clone()
#
#         # --- 4. Debug info ---
#         print(f"\nSample {i}")
#         print(f"Boxes: {target['boxes'].shape}")
#         print(f"Masks: {target['masks'].shape if 'masks' in target else 'None'}")
#
#         # --- 5. Draw masks FIRST (so boxes appear on top) ---
#         if show_masks and "masks" in target and target["masks"].numel() > 0:
#             masks = target["masks"]
#
#             # Ensure shape is (N, H, W)
#             if masks.ndim == 2:
#                 masks = masks.unsqueeze(0)
#
#             masks = masks.to(torch.bool)
#
#             # Check size match
#             if masks.shape[-2:] == vis_img.shape[-2:]:
#                 vis_img = draw_segmentation_masks(
#                     vis_img,
#                     masks,
#                     alpha=0.4
#                 )
#             else:
#                 print(f"⚠️ Skipping masks (size mismatch): {masks.shape[-2:]} vs {vis_img.shape[-2:]}")
#
#         labels = target["labels"].tolist()
#         labels = [str(l) for l in labels]
#
#         vis_img = draw_bounding_boxes(
#             vis_img,
#             target["boxes"],
#             labels=labels,
#             width=2
#         )
#         # --- 6. Draw boxes ---
#         if show_boxes and target["boxes"].shape[0] > 0:
#             vis_img = draw_bounding_boxes(
#                 vis_img,
#                 target["boxes"],
#                 width=2
#             )
#
#         # --- 7. Show ---
#         plt.figure(figsize=(6, 6))
#         plt.imshow(vis_img.permute(1, 2, 0).cpu().numpy())
#         plt.title(f"Tile {i}")
#         plt.axis("off")
#         if target["boxes"].shape[0] == 0:
#             continue
#         plt.show()
#
# visualize_wsi_tiles(ds_train, 500)
