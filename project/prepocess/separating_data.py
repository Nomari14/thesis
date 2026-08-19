import json
import os
import shutil

json_file = 'MIDOGpp_subtyping.json'
source_dir = '/NAS/_Biomag_repository/Datasets/MIDOGpp/images'
output_dir = 'project/data'

with open(json_file, 'r') as f:
    data = json.load(f)

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for image_entry in data['images']:
    file_name = image_entry['file_name']
    tumor_type = image_entry['tumor_type']

    folder_name = tumor_type.replace(" ", "_")
    target_folder = os.path.join(output_dir, folder_name)

    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"Created folder: {target_folder}")

    src_path = os.path.join(source_dir, file_name)
    dst_path = os.path.join(target_folder, file_name)

    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)  # copy2 preserves metadata
    else:
        print(f"Warning: {file_name} not found in {source_dir}")

print("Organization complete!")