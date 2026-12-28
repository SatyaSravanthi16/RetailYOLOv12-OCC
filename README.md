# RetailYOLOv12-OCC

### YOLOv12-Based Occlusion-Aware Retail Product Detection

RetailYOLOv12-OCC is a computer vision project designed to detect retail products in supermarket shelf images using an enhanced YOLOv12 architecture.

The project focuses on improving object detection under varying lighting conditions and challenging occlusion scenarios commonly found in retail environments.

Two enhancement approaches, OAFusion and LiteDetect, were implemented and experimentally evaluated.

## 1. Key Features

- **CLAHE Preprocessing:** Enhances image contrast and improves visibility under varying lighting conditions.
- **OAFusion:** An occlusion-aware feature fusion approach designed to improve feature representation for overlapping and partially occluded retail products.
- **LiteDetect:** A lightweight detection head explored to improve detection efficiency.
- **YOLOv12n:** Uses a lightweight YOLOv12 architecture for retail product detection.
- **Streamlit Web Application:** Provides an interactive interface for uploading images and viewing detection results.
- **GPU/CPU Support:** Automatically uses CUDA GPU when available, otherwise performs inference using CPU.

## 2. Experimental Approaches

Two enhancement approaches were implemented and evaluated during the project.

### A. CLAHE + OAFusion

- Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) for contrast enhancement.
- Uses OAFusion to improve feature representation in crowded and overlapping retail scenes.
- Achieved the best validation mAP50 among the two evaluated enhancement variants.

### B. CLAHE + LiteDetect

- Applies CLAHE preprocessing.
- Implements a lightweight detection head called LiteDetect.
- Explores a more efficient detection architecture for retail object detection.
- Evaluated experimentally against the OAFusion approach.

## 3. Experimental Comparison

| Model Variant | Validation mAP50 |
|---|---:|
| CLAHE + OAFusion | 77.626% |
| CLAHE + LiteDetect | 77.014% |

Based on the validation results, CLAHE + OAFusion was selected as the final model for the Streamlit application.

LiteDetect was also successfully implemented and evaluated as an alternative architectural approach.

## 4. Technologies Used

- Python
- PyTorch
- YOLOv12
- OpenCV
- CLAHE
- Streamlit
- NumPy
- Pillow
- CUDA

## 5. Dataset

The project uses the **SKU-110K dataset**, which contains retail shelf images with densely packed and overlapping products.

Dataset images and generated training files are not included in this repository.

## 6. Project Structure

```text
RetailYOLOv12-OCC/
│
├── configs/
│   ├── sku110k_clahe.yaml
│   ├── sku110k_clahe_matched.yaml
│   ├── sku110k_local.yaml
│   └── sku110k_rehearsal.yaml
│
├── scripts/
│   └── convert_sku110k_to_yolo.py
│
├── src/
│   └── app.py
│
├── weights/
│   ├── yolov12n.pt
│   └── best.pt
│
├── yolov12/
│
├── .gitignore
└── README.md
```

## 7. Model Configuration

- Base Architecture: YOLOv12n
- Input Image Size: 320 × 320
- Default Confidence Threshold: 0.35
- Default IoU Threshold: 0.70
- Final Selected Variant: CLAHE + OAFusion
- Dataset: SKU-110K

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/SatyaSravanthi16/RetailYOLOv12-OCC.git
cd RetailYOLOv12-OCC
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install Dependencies

### Step 3: Install Dependencies

Install the project dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The project was developed and tested using Python 3.11 and CUDA 12.1. For GPU acceleration, install the compatible CUDA-enabled PyTorch and Torchvision builds separately:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

A result of `True` indicates that CUDA is available.

### Step 4: Add the Trained Model

Place the final trained model checkpoint inside:

```text
weights/best.pt
```

The pretrained YOLOv12n checkpoint should be placed inside the same folder if required.

**Note:** Model weights and dataset files are excluded from this GitHub repository. They must be obtained separately.

## 9. Running the Application

Run the following command from the project root directory:

```bash
python -m streamlit run src/app.py
```

The Streamlit application will open in your browser.

## 10. Application Workflow

1. Launch the Streamlit application.
2. Upload a supermarket or retail shelf image.
3. Adjust the confidence threshold if required.
4. Adjust the IoU threshold if required.
5. Click **Detect Products**.
6. View the original image and annotated detection result.
7. View the detection summary, including:
   - Number of detected objects.
   - Average confidence.
   - Processing device (GPU or CPU).
   - Individual detection confidence values.

## 11. Limitations

- Detection performance may vary depending on image quality, lighting conditions, product density, and occlusion.
- LiteDetect achieved a slightly lower validation mAP50 than OAFusion in the conducted experiments.
- The current experiments do not establish a comprehensive comparison of inference speed, computational cost, or deployment efficiency between OAFusion and LiteDetect.
- The final application uses the CLAHE + OAFusion model; LiteDetect is retained as an experimentally evaluated alternative.
- Dataset and trained model weights are not included in the repository.

## 12. Future Enhancements

- Further optimization of lightweight detection architectures.
- Improved detection of heavily occluded retail products.
- Evaluation on additional retail datasets.
- Optimization for real-time edge deployment.
- Further analysis of inference speed and computational efficiency.

## 13. Project Status

**Final-Year Academic Project**

Implementation, experimental evaluation, model selection, and Streamlit application testing completed.

## 14. Author

**Satya Sravanthi**

GitHub: [@SatyaSravanthi16](https://github.com/SatyaSravanthi16)