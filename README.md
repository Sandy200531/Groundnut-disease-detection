# 🌿 Groundnut Disease Detection Using DCNN

A Deep Convolutional Neural Network (DCNN) that detects and classifies groundnut
leaf diseases from images, with real-time webcam support and a Streamlit web app.

## 📁 Project Structure
```
groundnut_disease/
├── data/
│   └── dataset/          ← Put your images here (one sub-folder per class)
│       ├── Healthy/
│       ├── Leaf_Spot/
│       ├── Rust/
│       └── Early_Leaf_Blight/
├── outputs/              ← Saved model, plots, reports (auto-created)
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app.py                ← Streamlit web app
├── main.py               ← Pipeline runner
├── setup_dataset.py      ← Dataset download / organise helper
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up dataset

**Option A – Dummy data (test pipeline instantly):**
```bash
python setup_dataset.py --mode dummy
```

**Option B – Real PlantVillage dataset from Kaggle:**
```bash
# Place kaggle.json in ~/.kaggle/ first
python setup_dataset.py --mode kaggle
```

**Option C – Manual:** Drop your images into `data/dataset/<ClassName>/`.

### 3. Run the full pipeline
```bash
python main.py --step all
```

### 4. Or run steps individually
```bash
python main.py --step data       # preprocessing & plots
python main.py --step train      # model training
python main.py --step evaluate   # confusion matrix, report
python main.py --step predict --path data/test/leaf.jpg
python main.py --step webcam     # live camera (press Q to quit)
```

### 5. Launch Streamlit web app
```bash
streamlit run app.py
```

## 🎯 Disease Classes
| Class              | Description                          |
|--------------------|--------------------------------------|
| Healthy            | No disease detected                  |
| Leaf Spot          | Cercospora leaf spot (early/late)     |
| Rust               | Puccinia arachidis rust disease      |
| Early Leaf Blight  | Cercospora arachidicola blight       |

## 📊 Model Architectures
- **Custom DCNN** – 4 Conv blocks + GlobalAvgPool + Dense head
- **MobileNetV2** – Transfer learning (recommended, faster convergence)

Switch between them in `src/train.py` → `USE_TRANSFER = True/False`

## 🗂️ Outputs Generated
| File                          | Description                   |
|-------------------------------|-------------------------------|
| `outputs/best_model.keras`    | Best saved model checkpoint   |
| `outputs/training_curves.png` | Accuracy & loss plots         |
| `outputs/confusion_matrix.png`| Confusion matrix heatmap      |
| `outputs/per_class_accuracy.png` | Per-class accuracy bars    |
| `outputs/classification_report.txt` | Precision/Recall/F1   |
| `outputs/gradcam.png`         | Grad-CAM explainability map   |
| `outputs/class_names.json`    | Class label list               |

## 📋 Resume / LinkedIn Description
> Built an end-to-end **Groundnut Leaf Disease Detection system** using a Deep
> Convolutional Neural Network (DCNN) in Python with TensorFlow/Keras. Implemented
> MobileNetV2 transfer learning achieving high classification accuracy across 4
> disease categories. Developed a real-time OpenCV prediction pipeline and a
> Streamlit web app with confidence score visualisation and disease treatment
> recommendations. Applied data augmentation, early stopping, and Grad-CAM
> explainability techniques.

## 🛠 Tech Stack
Python · TensorFlow · Keras · OpenCV · NumPy · Pandas · Matplotlib · Seaborn · Streamlit · scikit-learn
