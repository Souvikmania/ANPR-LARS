import os
import shutil
import xml.etree.ElementTree as ET
from tqdm import tqdm

# Source paths (from external_repo/huge_dataset)
BASE_DIR = os.path.join(os.getcwd(), "external_repo", "huge_dataset")
MAX_IMAGES = 2500 # User requested to limit for speed if the 15k set is too large
DET_IMG_SRC = os.path.join(BASE_DIR, "Indian_Number_Plates", "Images")
DET_XML_SRC = os.path.join(BASE_DIR, "Indian_Number_Plates", "Annotations")
OCR_IMG_SRC = os.path.join(BASE_DIR, "number_plate_images_ocr", "number_plate_images_ocr")
OCR_XML_SRC = os.path.join(BASE_DIR, "number_plate_annos_ocr", "number_plate_annos_ocr")

# Destination paths (Project root)
WORK_ROOT = os.getcwd()
DET_ROOT = os.path.join(WORK_ROOT, "datasets", "plate_detection")
OCR_ROOT = os.path.join(WORK_ROOT, "datasets", "ocr_data")

def prepare_detection_data():
    print("[1/2] Preparing Detection Data (YOLO format)...")
    img_dst = os.path.join(DET_ROOT, "train", "images")
    lbl_dst = os.path.join(DET_ROOT, "train", "labels")
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)

    xml_files = [f for f in os.listdir(DET_XML_SRC) if f.endswith('.xml')]
    if MAX_IMAGES: xml_files = xml_files[:MAX_IMAGES]
    count = 0
    for xml_file in tqdm(xml_files):
        tree = ET.parse(os.path.join(DET_XML_SRC, xml_file))
        root = tree.getroot()
        
        # Get image dimensions
        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)
        
        yolo_labels = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            if 'plate' in name.lower() or 'number' in name.lower():
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                # Convert to YOLO relative format
                cx = (xmin + xmax) / 2.0 / w
                cy = (ymin + ymax) / 2.0 / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                
                # Class 0: license_plate
                yolo_labels.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if yolo_labels:
            # Match image
            img_file = xml_file.replace('.xml', '.jpg')
            src_img_path = os.path.join(DET_IMG_SRC, img_file)
            if os.path.exists(src_img_path):
                shutil.copy(src_img_path, os.path.join(img_dst, img_file))
                with open(os.path.join(lbl_dst, xml_file.replace('.xml', '.txt')), 'w') as f:
                    f.write("\n".join(yolo_labels))
                count += 1
    
    print(f"Done! Processed {count} detection images.")

def prepare_ocr_data():
    print("[2/2] Preparing OCR Data (Filename-based labels)...")
    train_dst = os.path.join(OCR_ROOT, "train")
    os.makedirs(train_dst, exist_ok=True)

    xml_files = [f for f in os.listdir(OCR_XML_SRC) if f.endswith('.xml')]
    if MAX_IMAGES: xml_files = xml_files[:MAX_IMAGES]
    count = 0
    for xml_file in tqdm(xml_files):
        try:
            tree = ET.parse(os.path.join(OCR_XML_SRC, xml_file))
            root = tree.getroot()
            
            # Find the plate text
            plate_text = ""
            for obj in root.findall('object'):
                full_text = obj.find('name').text
                # Some datasets prefix the text
                plate_text = "".join(c for c in full_text if c.isalnum()).upper()
            
            if plate_text:
                img_file = xml_file.replace('.xml', '.jpg')
                src_img_path = os.path.join(OCR_IMG_SRC, img_file)
                if os.path.exists(src_img_path):
                    # New name: TEXT_SEQUENCE.jpg
                    new_name = f"{plate_text}_{count}.jpg"
                    shutil.copy(src_img_path, os.path.join(train_dst, new_name))
                    count += 1
        except Exception as e:
            print(f"Error processing {xml_file}: {e}")
            
    print(f"Done! Processed {count} OCR images.")

if __name__ == "__main__":
    prepare_detection_data()
    prepare_ocr_data()
    
    # Create data.yaml for YOLOv8
    yaml_content = f"""
path: {DET_ROOT}
train: train/images
val: train/images  # Using same for val in tiny sample
names:
  0: license_plate
    """
    with open(os.path.join(DET_ROOT, "data.yaml"), 'w') as f:
        f.write(yaml_content)
    print(f"Created {os.path.join(DET_ROOT, 'data.yaml')}")
