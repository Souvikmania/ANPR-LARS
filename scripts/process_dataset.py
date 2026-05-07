import os
import xml.etree.ElementTree as ET
import shutil
import random
from pathlib import Path

# Paths
SOURCE_IMAGES = r"C:\Users\souvi\Downloads\archive\images"
SOURCE_XML = r"C:\Users\souvi\Downloads\archive\annotations"
PROJECT_ROOT = r"c:\Users\souvi\Downloads\ANPR-LARS"
DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset")

def convert_xml_to_yolo(xml_path, output_txt_path, width, height):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    with open(output_txt_path, "w") as f:
        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            xmax = int(bbox.find("xmax").text)
            ymin = int(bbox.find("ymin").text)
            ymax = int(bbox.find("ymax").text)
            
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height
            
            # Class 0: license_plate
            f.write(f"0 {x_center} {y_center} {box_width} {box_height}\n")

def process_dataset(split_ratio=0.8):
    # Create structure
    for folder in ['train', 'valid']:
        os.makedirs(os.path.join(DATASET_ROOT, folder, 'images'), exist_ok=True)
        os.makedirs(os.path.join(DATASET_ROOT, folder, 'labels'), exist_ok=True)
    
    # Get all XML files
    xml_files = [f for f in os.listdir(SOURCE_XML) if f.endswith('.xml')]
    random.shuffle(xml_files)
    
    split_idx = int(len(xml_files) * split_ratio)
    train_xmls = xml_files[:split_idx]
    valid_xmls = xml_files[split_idx:]
    
    sets = [('train', train_xmls), ('valid', valid_xmls)]
    
    for set_name, xml_list in sets:
        print(f"Processing {set_name} set ({len(xml_list)} samples)...")
        for xml_file in xml_list:
            base_name = os.path.splitext(xml_file)[0]
            xml_path = os.path.join(SOURCE_XML, xml_file)
            
            # Find image (can be .png or .jpg)
            image_file = None
            for ext in ['.png', '.jpg', '.jpeg']:
                if os.path.exists(os.path.join(SOURCE_IMAGES, base_name + ext)):
                    image_file = base_name + ext
                    break
            
            if not image_file:
                print(f"Warning: Image for {xml_file} not found. Skipping.")
                continue
                
            img_src = os.path.join(SOURCE_IMAGES, image_file)
            img_dest = os.path.join(DATASET_ROOT, set_name, "images", image_file)
            
            # Copy image
            shutil.copy(img_src, img_dest)
            
            # Get dimensions for conversion
            tree = ET.parse(xml_path)
            root = tree.getroot()
            size = root.find("size")
            width = int(size.find("width").text)
            height = int(size.find("height").text)
            
            # Convert and save label
            txt_dest = os.path.join(DATASET_ROOT, set_name, "labels", base_name + ".txt")
            convert_xml_to_yolo(xml_path, txt_dest, width, height)

    # Update plate_dataset.yaml
    yaml_content = f"""path: {DATASET_ROOT}
train: train/images
val: valid/images
nc: 1
names: ['license_plate']
"""
    with open(os.path.join(PROJECT_ROOT, "plate_dataset.yaml"), "w") as f:
        f.write(yaml_content)
        
    print("✅ Dataset processing complete.")
    print(f"✅ Updated {os.path.join(PROJECT_ROOT, 'plate_dataset.yaml')}")

if __name__ == "__main__":
    process_dataset()
