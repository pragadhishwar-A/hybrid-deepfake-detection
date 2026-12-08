# Hybrid Deepfake Detection

A comparative deep learning system for detecting real and manipulated facial images, developed as an MCA academic project at SASTRA Deemed University.

The application combines five CNN classifiers with automatic face detection, image upload and real-time webcam inference through Streamlit and WebRTC.

## Results

Reported evaluation on a balanced held-out test split of 1,000 images:

| Model | Test accuracy | Checkpoint size |
|---|---:|---:|
| CMNV2 (MobileNetV2-based) | 86.90% | 22.40 MiB |
| DenseNet121 | 92.50% | 33.91 MiB |
| ResNet50V2 | 89.50% | 203.37 MiB |
| InceptionV3 | 87.90% | 126.08 MiB |
| Xception | 93.00% | 151.03 MiB |

Xception achieved the highest recorded test accuracy. DenseNet121 achieved accuracy within 0.5 percentage points of Xception with a roughly 78% smaller checkpoint.

![Model accuracy](results/plots/accuracy_comparison.png)

![Confusion matrices](results/plots/confusion_matrices.png)

## Features

- Live webcam inference using a selected classifier
- Image upload and multi-model comparison
- Haar cascade face detection and model-specific preprocessing
- Real/fake probabilities, prediction confidence and inference latency
- Majority voting for image predictions (ensemble accuracy has not been established)
- Adjustable webcam detection settings

## Architecture

```mermaid
flowchart TD
    A[Image or webcam frame] --> B[Face detection and cropping]
    B --> C[Model-specific resizing and preprocessing]
    C --> D[CNN classifier]
    D --> E[Real or fake probabilities]
    E --> F[Streamlit interface]
```

CMNV2, DenseNet121 and ResNet50V2 use 224 x 224 inputs; InceptionV3 and Xception use 299 x 299 inputs. Class mapping: 0 = fake, 1 = real.

## Dataset

The selected RVF10K experimental dataset contains 10,000 images.

| Split | Real | Fake | Total |
|---|---:|---:|---:|
| Training | 3,500 | 3,500 | 7,000 |
| Validation | 1,000 | 1,000 | 2,000 |
| Testing | 500 | 500 | 1,000 |
| Total | 5,000 | 5,000 | 10,000 |

The original images and local dataset manifest are not distributed. The exact sampling procedure and split leakage audit have not been independently verified. Training scripts are provided for reference; exact reproduction requires the original data selection and manifest.

## Getting started

Python 3.10 is recommended for the TensorFlow 2.10 environment. The dependency specification should be validated on the target machine.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

### Model checkpoints

The checkpoints are stored separately in a [Hugging Face repository](https://huggingface.co/pragadhishwar/hybrid-deepfake-detection). Access is restricted pending verification of redistribution permissions. Authorized users can authenticate and download the checkpoints:

```powershell
hf auth login
python download_models.py
```

Alternatively, authorized users can place the five checkpoints in `models/` using the filenames expected by the application.

```powershell
python -m streamlit run app.py
```

## Screenshots

![Dashboard](assets/screenshots/dashboard.png)

![Image detection](assets/screenshots/image_detection.png)


## Repository layout

```text
app.py                  Interactive application
download_models.py      Checkpoint download utility
requirements.txt        Application dependencies
requirements-training.txt Training dependencies
training/               Five RVF10K training scripts
evaluation/             Performance visualization script
results/metrics/        Recorded evaluation metrics
results/history/        Four available training histories
results/plots/          Evaluation figures
assets/screenshots/     Application screenshots
```

To regenerate the evaluation figures from the recorded results:

```powershell
python -m pip install matplotlib
python evaluation/plot_results.py
```

## Technology stack

Python, TensorFlow, Keras, OpenCV, NumPy, Pandas, Streamlit, WebRTC and Hugging Face Hub.

## Limitations

- Reported results apply to the selected test split, not arbitrary real-world images.
- Generalization to unseen manipulation techniques and independent datasets has not been established.
- Confidence scores are not proof of authenticity.
- This is a research demonstration, not a forensic verification tool.
- Model redistribution permissions remain under review.

## Research inspiration

*Hybrid CMNV2: DeepFake faces classification and recognition using deep learning methods.* This project is an inspired implementation and comparative evaluation, not a claim of exact reproduction of the paper.

## Author

Pragadhishwar A | Master of Computer Applications | SASTRA Deemed University

