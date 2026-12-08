# YOLO Pose webcam snapshot

From this directory in PowerShell, position the laptop webcam about one foot above the floor. Keep it level and aim across the person so their shoulders and hips are visible. Run:

```powershell
.\.venv\Scripts\python.exe .\detect_lying.py
```

The script captures a single frame after the webcam exposure settles. It closes the camera, draws green boxes around people whose poses appear to be lying down, and displays the image. Press any key in the window or close it to exit. The terminal reports the inference device and the number of people marked. It selects NVIDIA CUDA when PyTorch can use it and otherwise runs on the CPU.

YOLO26s Pose supplies person boxes and body keypoints. The lying-down check looks for a mostly horizontal shoulder-to-hip axis in a person box that is roughly as wide as it is tall or wider. Detection can miss people viewed head-on, heavily occluded, or curled tightly. Similar-looking poses can be marked because a single image provides no measurement of floor contact.

Use `--camera 1` to select a different webcam. To try an existing photo and save the result, run:

```powershell
.\.venv\Scripts\python.exe .\detect_lying.py --image .\photo.jpg --output .\annotated.jpg
```

## Live webcam and video files

Run the separate video script from this directory:

```powershell
.\.venv\Scripts\python.exe .\detect_lying_video.py
.\.venv\Scripts\python.exe .\detect_lying_video.py --video .\clip.mp4
```

The window updates as frames are processed. Video files play as fast as inference allows. Press `Q` or `Esc`, or close the window to stop. The script loads the model once and uses FP16 on NVIDIA CUDA. You can try `--imgsz 512` for higher throughput, with a possible loss of accuracy on smaller people.

## Recreate the Windows environment

Run the CUDA install before installing Ultralytics. The CUDA 12.4 build matches this laptop's NVIDIA driver. Ultralytics downloads the model weights into this directory the first time it runs if they are missing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
