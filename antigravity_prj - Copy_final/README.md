# Multi-Stage CCTV Video Analytics Framework

This project implements an end-to-end system for identifying missing persons in CCTV footage using FaceNet, OSNet, and DeepSORT.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    -   Place your CCTV video file in the project folder (e.g., `input_video.mp4`).
    -   Place the clear reference image of the missing person (e.g., `reference_image.jpg`).

3.  **Configure**:
    -   Open `config.py` and update `VIDEO_PATH` and `REF_IMAGE_PATH` to match your filenames.
    -   Adjust `TARGET_FPS` if you want to process faster or slower.

4.  **Run**:
    ```bash
    python main.py
    ```

## Project Structure

-   `main.py`: The entry point. Handles the video loop, logic, and timeline generation.
-   `detection.py`: YOLOv8 wrapper for detecting people/faces.
-   `recognition.py`: FaceNet wrapper for extracting face embeddings and checking quality.
-   `tracker_module.py`: Handles Body Re-ID (OSNet) and Tracking (DeepSORT).
-   `video_loader.py`: Efficient frame extraction utility.
-   `config.py`: Global settings.

## How it Works

1.  **Ingestion**: Reads video at low FPS (e.g., 2 FPS) for efficiency.
2.  **Detection**: Finds people in each frame.
3.  **Tracking**: Assigns IDs to people. Uses **OSNet** to keep IDs consistent even if they turn around.
4.  **Identification**:
    -   If a face is visible and clear -> Checks against **Reference Image** using **FaceNet**.
    -   If a match is found -> Tags that `Track ID` as the Missing Person.
    -   If the person turns away -> The `Track ID` persists, maintaining the identification.
5.  **Output**: detailed timeline of when the person appeared.

## Troubleshooting

-   **Model Downloads**: First run might be slow as YOLO and FaceNet weights are downloaded.
-   **TorchReid**: If you see errors about `torchreid`, ensure it is installed correctly. You may need to clone the repository if pip install fails for your specific OS.
