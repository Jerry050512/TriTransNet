# TriTransNet Training and Testing Instructions

This document provides instructions on how to set up the environment, and how to run the training and testing scripts for the TriTransNet model on the NEU-RSDDS-AUG dataset.

## 1. Environment Setup

It is recommended to use a virtual environment to manage dependencies.

### 1.1. Create and Activate a Virtual Environment (Optional but Recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 1.2. Install Dependencies

Install the required Python libraries using pip:

```bash
pip install torch torchvision numpy Pillow opencv-python ml_collections scipy
```

## 2. Prerequisites: Pretrained Weights

This model uses pretrained weights for its Vision Transformer (ViT) backbone. You must download the `ViT-B_16.npz` file and place it in the `./pretrained/` directory.

The project should have the following structure:

```
.
├── pretrained/
│   └── ViT-B_16.npz
├── TriTransNet_train.py
├── TriTransNet_test.py
... (rest of the project files)
```

**Note:** The `ViT-B_16.npz` file is not included in this repository. You will need to obtain it from the original authors or a trusted source for Vision Transformer weights.

## 3. Dataset Preparation

The model is configured to train and test on the **NEU-RSDDS-AUG** dataset. Ensure the dataset is structured as follows, relative to the project directory:

```
../datasets/
└── NEU-RSDDS-AUG/
    ├── Image_train/      # .bmp images
    ├── Depth_train/      # .tiff depth maps
    ├── GT_train/         # .png ground truth masks
    ├── Image_test/       # .bmp images
    └── Depth_test/       # .tiff depth maps
```

## 4. Training

To start the training process, run the `TriTransNet_train.py` script:

```bash
python3 TriTransNet_train.py
```

- The script will train the model on the `NEU-RSDDS-AUG` training set.
- A log file will be created at `/hy-tmp/output/result.log`.
- A checkpoint file will be saved and overwritten at `/hy-tmp/output/checkpoint.pth` every 5 epochs.

**Note:** The script is configured to run on a CPU if a CUDA-enabled GPU is not available. Training on a CPU may be very slow.

## 5. Testing

To test the trained model and generate prediction masks, run the `TriTransNet_test.py` script:

```bash
python3 TriTransNet_test.py
```

- The script will load the trained model from `/hy-tmp/output/checkpoint.pth`.
- It will process the test images from `../datasets/NEU-RSDDS-AUG/Image_test` and `../datasets/NEU-RSDDS-AUG/Depth_test`.
- The predicted masks will be saved as `.png` files in `/hy-tmp/output/predictions/`. The output images will be resized to match the original input dimensions.