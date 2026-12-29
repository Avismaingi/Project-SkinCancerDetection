# On-Device Skin Lesion Classifier

A small device that photographs a skin lesion and classifies it as **benign** or **malignant**. The model runs on the hardware itself: a Raspberry Pi 3B+ with an Intel Neural Compute Stick 2 (NCS2).

> **Not a medical device.** This is a student prototype. Do not use it to diagnose or rule out skin cancer.

## How it works

```
Camera photo  ->  Raspberry Pi 3B+  ->  Intel NCS2 (OpenVINO model)  ->  Benign / Malignant
```

1. **Train** a classifier in TensorFlow and Keras, using transfer learning on MobileNetV2.
2. **Freeze** the trained model to a TensorFlow graph (`Frozen Model/`).
3. **Convert** the frozen graph to OpenVINO's IR format (`.xml` and `.bin`).
4. **Run** the converted model on the NCS2, attached to the Raspberry Pi.

## Model

| | |
|---|---|
| Base network | MobileNetV2 (frozen feature extractor, 224 x 224 input) |
| Added layers | Dense 512 (ReLU), Dropout 0.2, Dense 2 (softmax) |
| Parameters | 2,914,882 total, 656,898 trainable |
| Training | 15 epochs, Adam, learning rate 0.001 |
| Augmentation | Rotation, shift, shear, zoom, horizontal flip |
| Dataset | [Skin Cancer: Malignant vs. Benign](https://www.kaggle.com/fanconic/skin-cancer-malignant-vs-benign) (Kaggle) |

## Results

Measured on 664 validation images, from `SKIN_CANCER_DETECTION_CAPSTONE_CNN.ipynb`:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Benign | 0.79 | 0.89 | 0.84 |
| Malignant | 0.85 | 0.72 | 0.78 |
| **Accuracy** | | | **0.81** |

![Training and validation curves](Capstone/SkinCancerDetection/projectImages/Screenshot_2.png)

**Limitations**

- Malignant recall is 0.72, so the model missed about 28% of malignant cases. For a screening tool, this is the most important number to improve.
- Training accuracy kept rising while validation accuracy stayed near 0.80, which points to overfitting.
- `FinalModelCode.ipynb` is a later run with a different data split. It reached 0.73.

## Hardware

- Raspberry Pi 3B+
- Intel Neural Compute Stick 2
- Raspberry Pi camera module

The hardest part was getting the NCS2 to work with the Raspberry Pi, which meant finding a compatible Python version.

## Repository

| Path | Contents |
|---|---|
| `Capstone/SkinCancerDetection/projectCode/` | Training notebook for the results above |
| `FinalModel.ipynb`, `FinalModelCode.ipynb` | Later training run and model export |
| `Frozen Model/` | Exported TensorFlow graph |
| `Dataset/` | Training and test images |

The Raspberry Pi inference script and the converted OpenVINO files are not in this repository.

## Run the training notebook

```bash
pip install tensorflow tensorflow_hub scikit-learn pandas seaborn matplotlib opencv-python
jupyter notebook "Capstone/SkinCancerDetection/projectCode/SKIN_CANCER_DETECTION_CAPSTONE_CNN.ipynb"
```

Set `train_dir` in the notebook to your local `Dataset/train` folder. The notebooks were written in 2022, so newer TensorFlow versions may need small changes.

## Credits

Final-year capstone (2022), Electronics and Computer Engineering, Thapar Institute of Engineering & Technology. Team project, Group 9.

**Avneet Singh Maingi:** model training, OpenVINO deployment on the NCS2, and hardware setup.
