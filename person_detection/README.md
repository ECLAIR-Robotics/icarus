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

## MARS Jetson Orin Nano 8 GB

Run these commands on the robot from `person_detection`. Check the installed Jetson Linux and JetPack versions before choosing the matching NVIDIA PyTorch and TorchVision builds.

```bash
cat /etc/nv_tegra_release
dpkg-query -W nvidia-jetpack nvidia-l4t-core
python3 -m venv --system-site-packages .venv-jetson
source .venv-jetson/bin/activate
```

For JetPack 6.2.2 with CUDA 12.6, NVIDIA's [Orin Nano installation instructions](https://forums.developer.nvidia.com/t/jetson-orin-nano-issues-running-yolo-ultralytics-due-to-pytorch-torchvision-compatibility-jetpack-6-x-cuda-12-6/365683/9) provide the PyTorch 2.8 and TorchVision 0.23 wheels and their cuSPARSELt dependency. For JetPack 6.1, use the wheels and prerequisites in the [Ultralytics JetPack 6.1 instructions](https://docs.ultralytics.com/guides/nvidia-jetson/#run-on-jetpack-61). Install those wheels in the activated environment before installing `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.ones(1, device="cuda")); print(torch.cuda.get_device_name(0))'
python detect_lying_video.py --camera 0 --require-cuda
```

If the JetPack PyTorch wheel reports that it was compiled with NumPy 1.x, install a compatible NumPy and OpenCV pair in the same virtual environment:

```bash
python -m pip install 'numpy==1.26.4' 'opencv-python==4.11.0.86'
python -c 'import cv2, torch, torchvision; print(torch.ones(1, device="cuda").cpu().numpy())'
```

Use the camera index corresponding to the robot's V4L2 device, such as `--camera 0` for `/dev/video0`. With an attached desktop the script shows a live window. Over SSH, save an annotated MP4 and stop webcam recording with `Ctrl+C`.

```bash
python detect_lying_video.py --camera 0 --require-cuda --output mars-annotated.mp4
```

For TensorRT, use the Python bindings supplied by JetPack. If they are missing, install `python3-libnvinfer` from the configured JetPack APT repository. Build the engine once on the Orin Nano, then pass it to the same video script. The run size must match the size used to export the engine.

```bash
python -c 'import tensorrt; print(tensorrt.__version__)'
yolo export model=yolo26s-pose.pt format=engine device=0 quantize=16 imgsz=640
python detect_lying_video.py --weights yolo26s-pose.engine --camera 0 --output mars-annotated.mp4
```

### Watch the live Jetson stream over SSH

From your laptop, replace `USER@JETSON_HOST` with your SSH login and adjust the checkout path if needed:

```bash
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:127.0.0.1:8766 USER@JETSON_HOST 'cd ~/icarus/person_detection && bash stream_jetson.sh --camera 0'
```

Open [http://127.0.0.1:8766/](http://127.0.0.1:8766/) on the laptop. The Jetson draws the boxes and sends video through the SSH tunnel. Leave the SSH session open while watching and press `Ctrl+C` there to stop. If you built a TensorRT engine, add `--weights yolo26s-pose.engine` to the script arguments. If the laptop port is busy, change the first `8766` in `-L` and open that port in your browser.

### Watch directly on the local network

If your laptop can reach the Jetson's local IP address, start the stream from the Jetson shell:

```bash
hostname -I
bash stream_jetson.sh --camera 0 --stream-host 0.0.0.0
```

Open `http://JETSON_LAN_IP:8766/` on your laptop. Use the Jetson's Wi-Fi or Ethernet IP from `hostname -I`. The feed accepts connections from any device that can reach that address and port.

### Use the built-in MARS camera

In the Jetson shell where `ros2 topic list` sees the robot's topics, activate your detector environment and use the existing left-camera compressed image topic:

```bash
python detect_lying_video.py --ros-topic /mars/main_camera/left/image_rect_color/compressed \
    --require-cuda --stream-host 0.0.0.0 --stream-port 8766
```

Open `http://JETSON_LAN_IP:8766/` from the laptop. `--ros-topic` accepts a `sensor_msgs/msg/CompressedImage` topic.

## Recreate the Windows environment

Run the CUDA install before installing Ultralytics. The CUDA 12.4 build matches this laptop's NVIDIA driver. Ultralytics downloads the model weights into this directory the first time it runs if they are missing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
