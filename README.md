# SOYADEFT - Soybean Defect Detection System

A deep learning-based web application for classifying soybean seed defects using transfer learning with MobileNetV2. Built with TensorFlow/Keras and deployed via Streamlit.

## Overview

This project classifies soybean seed images into **7 defect categories**:

| Code | Class | Description |
|------|-------|-------------|
| 01 | Intact | Healthy seed with no defects |
| 02 | Cercospora | Fungal infection (Cercospora kikuchii) |
| 03 | Greenish | Immature/greenish discoloration |
| 04 | Mechanical | Physical damage from harvesting/handling |
| 05 | Bug | Insect bite/laceration damage |
| 06 | Dirty | Surface contamination |
| 07 | Humidity | Moisture/humidity damage |

## Dataset

The dataset (SOYPR) contains **4830 images** of 1610 soybean seeds collected from three regions in Parana, Brazil. Each seed has 3 images captured with random rotations. Images are organized into 3 folds by collection region:

- **Fold1/** - 1653 images
- **Fold2/** - 1650 images
- **Fold3/** - 1527 images


## Project Structure

```
SOYADEFT/
├── app.py                        # Streamlit web application
├── train_model.py                # Model training script (MobileNetV2 transfer learning)
├── predict.py                    # Command-line prediction script
├── soybean_defect_model.keras    # Pre-trained model weights
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── Fold1/                        # Dataset fold 1
│   ├── 01_intact/
│   ├── 02_cercospora/
│   ├── 03_greenish/
│   ├── 04_mechanical/
│   ├── 05_bug/
│   ├── 06_dirty/
│   └── 07_humidity/
├── Fold2/                        # Dataset fold 2 (same structure)
└── Fold3/                        # Dataset fold 3 (same structure)
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd SOYADEFT
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   ```

   Activate it:
   - **Windows:** `.venv\Scripts\activate`
   - **Linux/macOS:** `source .venv/bin/activate`

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset and model:**
   - Place the `Fold1/`, `Fold2/`, `Fold3/` directories in the project root.
   - Place `soybean_defect_model.keras` in the project root.

## Usage

### 1. Web Application (Recommended)

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

This opens a browser window where you can:
- Upload a soybean seed image (PNG, JPG, or JPEG)
- View the predicted defect class and confidence score

### 2. Command-Line Prediction

For batch or scripted predictions:

```bash
python predict.py --image path/to/soybean_image.png
```

**Example:**
```bash
python predict.py --image Fold1/02_cercospora/0002_0001_0005_0001.png
```

**Output:**
```
--- Prediction Result ---
The model predicts that this soybean is: '02_cercospora'
Confidence: 97.45%
```

### 3. Training the Model (Optional)

To retrain the model from scratch on the dataset:

```bash
python train_model.py
```

Training runs in two phases:
1. **Phase 1** - Transfer learning with frozen MobileNetV2 base (20 epochs)
2. **Phase 2** - Fine-tuning top layers of MobileNetV2 (up to 50 epochs)

The script includes early stopping and learning rate reduction. The best model is saved as `soybean_defect_model.keras`.

## Model Architecture

- **Base Model:** MobileNetV2 (pre-trained on ImageNet)
- **Input Size:** 128 x 128 x 3 (RGB)
- **Data Augmentation:** Random flip, rotation, zoom
- **Classifier Head:** GlobalAveragePooling2D → Dropout(0.2) → Dense(7, softmax)
- **Optimizer:** Adam (lr=0.001 for Phase 1, lr=0.0001 for fine-tuning)
- **Loss:** Sparse Categorical Crossentropy

## Technologies Used

| Technology | Purpose |
|------------|---------|
| TensorFlow / Keras | Deep learning framework |
| MobileNetV2 | Pre-trained CNN for transfer learning |
| Streamlit | Web application framework |
| NumPy | Numerical computation |
| Matplotlib | Training visualization |
| Pillow | Image processing |

## Author

Developed by **Archana Patil-GCEK** as part of PhD research.

## License

This project is for academic/research purposes.
