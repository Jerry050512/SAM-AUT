# Instructions for Training and Testing SAM on the NEU-RSSDDS-AUG Dataset

This document provides instructions on how to set up the environment, prepare the data, and run the training and testing script for segmenting defects on the NEU-RSDDS-AUG dataset using a modified Segment Anything Model (SAM).

## 1. Environment Setup

### Prerequisites
- Python 3.8+
- PyTorch
- Other dependencies listed in `requirements.txt`

### Installation
1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install the required libraries:**
    It is recommended to use a virtual environment.
    ```bash
    pip install torch torchvision torchaudio
    pip install -r requirements.txt
    ```
    *(Note: If a `requirements.txt` is not provided, please install the following libraries: `torch`, `torchvision`, `Pillow`, `numpy`, `monai`, `tqdm`)*

## 2. Data and Model Preparation

### a. Dataset
1.  **Download the NEU-RSSDDS-AUG dataset.**
2.  Organize the dataset with the following structure. The root directory should be placed at `../datasets/NEU-RSDDS-AUG` relative to the project's root, or you can modify the path in the `run.sh` script.

    ```
    ../datasets/
    └── NEU-RSDDS-AUG/
        ├── Image_train/      # (.bmp format)
        ├── Depth_train/      # (.tiff format)
        ├── GT_train/         # (.png format)
        ├── Image_test/       # (.bmp format)
        └── Depth_test/       # (.tiff format)
    ```

### b. Pre-trained SAM Checkpoint
1.  **Create a `checkpoints` directory** in the root of the project:
    ```bash
    mkdir -p checkpoints
    ```
2.  **Download the pre-trained SAM ViT-B checkpoint** from the official source:
    [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)
3.  **Place the downloaded file** (`sam_vit_b_01ec64.pth`) into the `checkpoints` directory.

## 3. Training and Testing

The `run.sh` script is configured to execute the entire workflow. It will first train the model on the NEU-RSSDDS-AUG training set and then perform inference on the test set.

### How to Run
1.  Make the script executable:
    ```bash
    chmod +x run.sh
    ```
2.  Execute the script:
    ```bash
    ./run.sh
    ```

### Important Notes:
-   **Device Configuration**: The script is configured to run on a CUDA device by default (`--device "cuda:0"`). If you need to run on a CPU, you can change this to `"cpu"` in the `run.sh` script.
-   **Paths**: All output paths are configured to use the `/hy-tmp/` directory as required.
-   **Hyperparameters**: Key hyperparameters such as the number of epochs, batch size, and learning rate can be adjusted directly within the `run.sh` script.

## 4. Outputs

After the script finishes, the following outputs will be generated:

-   **Log File**: A detailed log of the training and testing process will be saved to:
    `/hy-tmp/output/result.log`

-   **Trained Model**: The final trained model checkpoint will be saved to:
    `/hy-tmp/output/checkpoint.pth`
    *(This file is overwritten at each save interval specified by `--val_epoch_duration`)*

-   **Predictions**: The segmentation masks for the test images will be saved as PNG files in:
    `/hy-tmp/output/predictions/`