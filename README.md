# ANPR-LARS

Deep learning Automatic Number Plate Recognition pipeline with LARS ambiguity resolution.

## Final pipeline

Input image  
-> YOLO plate detection  
-> Plate crop  
-> CRNN OCR prediction  
-> LARS ambiguity resolution  
-> Final corrected plate number

## Project structure

```text
ANPR-LARS/
|-- dataset/
|   |-- train/images
|   |-- train/labels
|   |-- valid/images
|   |-- valid/labels
|   `-- crnn_data_final/
|       |-- train
|       `-- val
|-- detection/
|   |-- detect_plate.py
|   `-- train_yolo.py
|-- recognition/
|   |-- recognize_characters.py
|   `-- train_crnn.py
|-- lars/
|   |-- lars_scoring.py
|   |-- similarity_matrix.py
|   `-- frequency_table.py
|-- training/
|   |-- augmentation.py
|   `-- dataset_loader.py
|-- utils/
|   `-- image_processing.py
|-- main_pipeline.py
`-- plate_dataset.yaml
```

## Inference

```bash
python main_pipeline.py --image test.jpg
```

Expected output:

- Detected Plate Bounding Box
- Raw OCR Prediction
- LARS Corrected Plate
- Confidence Score

## Train YOLO plate detector

Dataset layout:

```text
dataset/
|-- train/images
|-- train/labels
|-- valid/images
`-- valid/labels
```

Training command:

```bash
python detection/train_yolo.py --data-dir dataset --yaml-path plate_dataset.yaml --epochs 50 --imgsz 640 --batch 8 --device 0
```

The best detector weights are copied to `models/plate_detector.pt`.

## Train CRNN OCR

CRNN training data is expected under `dataset/crnn_data_final/train` and `dataset/crnn_data_final/val`, with labels encoded in the filenames.

Training command:

```bash
python recognition/train_crnn.py --train-dir dataset/crnn_data_final/train --val-dir dataset/crnn_data_final/val --epochs 30 --batch-size 32 --lr 0.002 --save-path models/crnn_ocr.pt
```

## LARS ambiguity resolution

LARS runs after OCR and:

- compares OCR characters against the similarity matrix
- boosts likely ambiguous substitutions such as `0/O`, `1/I`, `5/S`, and `8/B`
- penalizes substitutions that conflict with likely plate formats
- combines OCR confidence, similarity score, and character frequency priors
- outputs the most probable corrected plate string plus a confidence score

## GitHub repo integration note

The provided `ANPRwithPython-main.zip` was a notebook-based ANPR flow using contour detection and EasyOCR. Its crop-and-read sequence has been merged conceptually into this project, but the final integrated system remains fully modular and uses:

- Ultralytics YOLO for detection
- PyTorch CRNN for OCR
- LARS for ambiguity resolution

## Requirements

```bash
pip install -r requirements.txt
```
