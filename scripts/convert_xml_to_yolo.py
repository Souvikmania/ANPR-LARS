import os
import xml.etree.ElementTree as ET
import argparse

def convert_xml_to_yolo(xml_folder, image_folder, output_folder):
    """
    Convert Pascal VOC XML annotations to YOLO format.
    Assumes class 'license_plate' (class 0).
    """
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(xml_folder):
        print(f"Error: XML folder {xml_folder} does not exist.")
        return

    if not os.path.exists(image_folder):
        print(f"Error: Image folder {image_folder} does not exist.")
        return

    xml_files = [f for f in os.listdir(xml_folder) if f.endswith('.xml')]
    print(f"Found {len(xml_files)} XML files.")

    for xml_file in xml_files:
        xml_path = os.path.join(xml_folder, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        if size is None:
            print(f"Warning: No size info in {xml_file}, skipping.")
            continue

        width = int(size.find("width").text)
        height = int(size.find("height").text)

        txt_filename = xml_file.replace(".xml", ".txt")
        txt_path = os.path.join(output_folder, txt_filename)

        with open(txt_path, "w") as f:
            objects = root.findall("object")
            if not objects:
                print(f"Warning: No objects in {xml_file}.")
                continue

            for obj in objects:
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue

                xmin = int(bbox.find("xmin").text)
                xmax = int(bbox.find("xmax").text)
                ymin = int(bbox.find("ymin").text)
                ymax = int(bbox.find("ymax").text)

                x_center = ((xmin + xmax) / 2) / width
                y_center = ((ymin + ymax) / 2) / height
                box_width = (xmax - xmin) / width
                box_height = (ymax - ymin) / height

                # Class 0 for license_plate
                f.write(f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")

    print(f"✅ Conversion complete. YOLO labels saved to {output_folder}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert XML annotations to YOLO format.")
    parser.add_argument("--xml-folder", type=str, default="archive/annotations", help="Path to XML annotations folder")
    parser.add_argument("--image-folder", type=str, default="archive/images", help="Path to images folder (for reference)")
    parser.add_argument("--output-folder", type=str, default="dataset/train/labels", help="Output folder for YOLO labels")

    args = parser.parse_args()
    convert_xml_to_yolo(args.xml_folder, args.image_folder, args.output_folder)
