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

### Stream the MARS stereo camera with distances

In the Jetson shell with the robot's ROS 2 and Zenoh environment loaded, use the built-in rectified color and depth topics:

```bash
bash stream_jetson.sh --stereo --stream-host 0.0.0.0
```

Open `http://JETSON_LAN_IP:8766/` from the laptop. With an SSH tunnel, omit `--stream-host 0.0.0.0` and open `http://127.0.0.1:8766/` instead.

The page lists the depth in meters alongside the video for each numbered lying-person box. It estimates depth along the camera's optical axis using the median of valid stereo pixels around the detected torso. If the matching depth frame is missing or too few torso pixels have valid depth, the page shows **Distance unavailable** for that detection.

`--stereo` uses `/mars/main_camera/left/image_rect_color/compressed` and `/mars/main_camera/depth/image_rect_raw`. The existing `--ros-topic /mars/main_camera/left/image_rect_color/compressed` command also picks up depth automatically. For another rectified ROS color stream, pass its `sensor_msgs/msg/CompressedImage` topic with `--ros-topic` and its aligned `sensor_msgs/msg/Image` topic with `--depth-topic`. The images need matching capture timestamps, optical frames, and dimensions.

### Locate and approach a lying person with Nav2

From `~/icarus`, in the robot's ROS 2 and Zenoh shell, run the script with the same Python environment used by the stream (`person_detection/.venv-jetson/bin/python` if installed there):

```bash
person_detection/.venv/bin/python mvp/approach_person.py --stream-host 0.0.0.0
```

Open `http://JETSON_LAN_IP:8766/` for live video, numbered boxes, camera depth per box, the active state, and the selected target's horizontal distance and XYZ in `odom`. The script tilts the head to −5° and publishes torso XYZ and stand-off proposals on `/icarus/mvp/person_xyz` and `/icarus/mvp/approach_goal`. Observation mode previews detections and goals without moving the base. Stop any separate video detector first to free port 8766 and run a single YOLO model.

With an operator at the Stop control and Innate in map-free or navigation mode, add `--drive`. In **Detection**, the robot scans in 12° Nav2 turns with pauses between turns. When it finds an eligible target, it stops scanning, confirms the target in three consistent observations, and enters **Approach**. The approach keeps the head at −5° and plays the steam-train sound. The default target leaves 0.05 m between the front of the base footprint and the detected torso, placing the base origin 0.30 m from the torso. The 0.05 m target is smaller than Nav2's configured position tolerances, so the physical stopping distance can vary. The goal must be within 2 m of the robot.

During approach, the script keeps the chosen target in `odom` and updates distance using the base pose. When Nav2 finishes, the script returns to **Detection**. It skips a target near the last approach position while that target remains visible and re-arms that position after three seconds without a matching observation. In-place scans use the local `odom` pose. With `--drive`, a confirmed target and saved-map localization status `lost` trigger a request to switch Innate to Map-Free when Nav2 is idle. The script waits for confirmation and reacquires the target before moving. Innate saves the mode change. The dashboard shows switch progress, motion blockers, and Nav2 failures. A navigation mode change, stale base transform, or approach timeout cancels the active motion. Press `Ctrl+C` to stop the loop.

## Recreate the Windows environment

Run the CUDA install before installing Ultralytics. The CUDA 12.4 build matches this laptop's NVIDIA driver. Ultralytics downloads the model weights into this directory the first time it runs if they are missing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
