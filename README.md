# FPD Component Detection

This repository contains the architecture, API specification and project structure for our Applied Data Science for Engineering project on detecting components in flat-panel displays (FPDs) for robotic disassembly.

## System overview

The detection pipeline processes an image of an FPD and returns information that can be used for component recognition, manual review and robot planning:

1. **Capture:** Intel RealSense colour/depth input or an uploaded image.
2. **Pre-processing:** Region-of-interest selection and reflection reduction using a CPL filter.
3. **Model selection:** Automatic selection of the small or large YOLO26 model based on hardware performance.
4. **Inference:** Segmentation of the project's 21 component classes.
5. **Post-processing:** Estimation of 3D centroids and principal axes using segmentation masks and depth.
6. **Output:** Component list, confidence values, available 3D poses and hazard warnings.

The operator workflow includes reviewing predictions, correcting annotations and collecting validated examples for later retraining. The service is designed to keep robot control separate from AI inference and to stop safely whenever detection information is missing or a potential hazard requires review.

## Repository structure

```text
src/
  inference/      # Image processing and model inference
  3d/             # Depth processing and pose estimation
  app/            # Application and operator interface
benchmark/        # Model runtime and performance comparisons
scripts/
  training/       # Training utilities
  evaluation/     # Evaluation utilities
docs/
  diagram/        # System architecture (B1)
  api/            # OpenAPI specification (B5)
  report/         # Component descriptions (B2)
  licensing/      # Licensing reference material
data/             # Dataset information and links only
```

The repository also includes a `.gitignore` to keep training artifacts, model weights, raw image data and generated logs out of version control.

## Project documentation

| Section | Document |
| --- | --- |
| B1: Architecture diagram | [System architecture](docs/diagram/System_Architecture.md) |
| B2: Component descriptions | [Architecture components](docs/report/B2_Component_Descriptions.md) |
| B3: Repository organisation | Folder structure shown above |
| B4: Licence and repository exclusions | [Licence information](LICENSE-STATUS.md) and [.gitignore](.gitignore) |
| B5: API specification | [OpenAPI YAML](docs/api/openapi.yaml) and [API documentation](docs/api/README.md) |

The B1 diagram is available as an editable Canva design. The B2 descriptions are also maintained in GitHub so they can be reused in the technical report.

## System Architecture & API Overview

The system operates locally over an internal network and is decoupled into a FastAPI backend and a native desktop operator application that communicate via a synchronous REST API (`/v1/...`).

* **`POST /v1/detect`**: Runs segmentation (21 classes), computes 3D pose (centroid and principal axes in metres) from aligned depth maps, and flags hazards (`backlight_strip`, `led_strip`). Supports live camera capture (requires table corner markers) as well as 2D and RGB-D image uploads.
* **`GET /v1/health`**: Reports station hardware, available models, measured inference times, camera status and active input modes.
* **`POST /v1/hazard/confirm`**: Logs operator confirmation or false-alarm decisions on detected hazards.
* **`POST /v1/problem`**: Queues images and predictions for engineer review when issues occur (e.g., `missed_lamp` triggers an immediate alert).
* **`POST /v1/dataset/add`**: Saves uncropped images, corrected YOLO segmentation labels, and `monitor_id` to `dataset_log/metadata.csv` for engineer review prior to retraining.


---

## Hardware & OS Requirements

Only **x86-64 Linux** systems with AVX2 support are supported (Windows and ARM architectures are not supported). The system automatically selects between the small (`s`) and full/large (`x`) models at runtime based on station hardware and a default 5.5-second inference time limit.

### Client (Operator Station)

#### Small Model (`yolo26s-seg`)
| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | x86-64 with AVX2 (at least 2 threads) | Intel Core i3-4005U (2 cores / 4 threads) or better |
| **RAM** | 4 GB (Linux) | 4 GB (Linux) |
| **GPU** | Not required | Not required |
| **Storage** | 10 GB free space | 30 GB free space |
| **OS** | x86-64 Linux distro | x86-64 Ubuntu distro |
| **Camera** | RGB-D camera (≥ 1280×720 colour, aligned depth, USB 3.0) | Intel RealSense or better |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

#### Full Model (`yolo26x-seg`)
| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i3-4005U (2 cores) or better | AMD Ryzen 5 5600H / Ryzen 7 5700U or better |
| **RAM** | 8 GB (Linux) | 8 GB (Linux) |
| **GPU** | Not required | Not required |
| **Storage** | 10 GB free space | 30 GB free space |
| **OS** | x86-64 Linux distro | x86-64 Ubuntu distro |
| **Camera** | RGB-D camera (≥ 1280×720 colour, aligned depth, USB 3.0) | Intel RealSense or better |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

---

### Server (Central Machine for Training & Admin Dashboard)

#### Small Model (`yolo26s-seg`)
| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i3-12100 (4 cores) | Intel Core i5-12400 (6 cores) |
| **RAM** | 16 GB | 32 GB |
| **GPU** | NVIDIA GTX 1650 (4 GB VRAM) | NVIDIA RTX 3050 (6 GB VRAM) or better *(NVIDIA GPUs only)* |
| **Storage** | 200 GB free space (SSD) | 1 TB free space (SSD) |
| **OS** | Linux x86-64 (with NVIDIA driver installed) | Ubuntu Server LTS (with NVIDIA driver installed) or similar |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

#### Full Model (`yolo26x-seg`)
| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-12400 (6 cores) | Intel Core i5-13400 (10 cores) |
| **RAM** | 16 GB | 32 GB |
| **GPU** | NVIDIA RTX 4060 (8 GB VRAM) | NVIDIA RTX 4070 (12 GB VRAM) or better *(NVIDIA GPUs only)* |
| **Storage** | 200 GB free space (SSD) | 1 TB free space (SSD) |
| **OS** | Linux x86-64 (with NVIDIA driver installed) | Ubuntu Server LTS (with NVIDIA driver installed) or similar |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

---

## Dataset & Privacy Policy

### Overview
This dataset consists of RGB and depth images of disassembled LCD computer monitors and display components captured for automated component detection and hazard identification (mercury-containing backlights). The dataset covers **21 component classes** (including `main_board`, `power_board`, `backlight_strip`, `led_strip`, `adhesive_tape`, and connectors) across multiple display models (D1–D6), including challenging cases such as tilted or overlapping parts.

### Privacy & Data Retention
* **Dataset Filtering:** All images in the dataset have been manually reviewed to remove any identifiable personal data (such as faces, people, or hands with tattoos/identifying marks) in compliance with GDPR.
* **Capture Gate:** During live operation, a pre-capture hand/person detector acts as a **privacy layer** (not a certified safety function) to prevent capture while an operator's hands are in the work area.
* **Retention:** Raw images received by the API are retained locally for **14 days** (unless flagged for review), after which they are automatically deleted.

### Access and Download
* **Dataset:** To keep the repository lightweight, image files are not stored in the source tree. Download the dataset from **[Insert GitHub Release / External Link here]** and extract it into the local `data/` directory.
* **Model Weights:** Pre-trained/fine-tuned model weights (`*.pt`) are **not** published publicly; train your own weights locally using the instructions below.

### License
Both the source code and the dataset are distributed under the **AGPL-3.0** license (matching Ultralytics YOLO). See the `LICENSE` file for full terms.

---

## Installation

# 4. Installation on Linux

Run all commands from the `fpd-pipeline` folder.

**4.1 System packages (needs administrator rights).**
```bash
# Fedora
sudo dnf install python3 python3-pip mesa-libGL
# Ubuntu / Debian (package names not tested)
sudo apt install python3 python3-pip python3-venv libgl1
```

**4.2 Python environment.**
```bash
python3 -m venv .venv && source .venv/bin/activate
# PyTorch first, from the index that matches the machine:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu      # station, CPU only
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # server with an NVIDIA GPU
pip install -r server/requirements.txt
```
`requirements.txt` has **not yet been tried on a clean machine**.

## 5. Installation on Windows

In PowerShell, in the project folder. No administrator rights were needed.
```powershell
winget install -e --id Python.Python.3.12 --source winget --scope user     # then open a NEW terminal
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r server/requirements.txt
```
- Without `--source winget`, `winget` failed on the test PC (a Microsoft Store certificate error).
- If `import torch` fails with a DLL error, install the Visual C++ runtime: `winget install -e --id Microsoft.VCRedist.2015+.x64` (it was not needed on the test PC).
- Call `.venv\Scripts\python.exe` directly (as above): you do not need to change the execution policy.
- The `.bat` helper files of the Windows package were **never run [not tested]**.
- On Windows, the camera and the Intel RealSense with the L515 are **[not tested]**.

## 6. The camera

**Only one program can use the camera at a time** (the detection service, the Intel viewer, and test pages share it).

### 6.1 Intel RealSense L515 on Linux
The standard `pyrealsense2` from `pip` (version 2.57 or newer) **does not see the L515**: Intel stopped supporting it after librealsense 2.54.2. Build that version from source. Administrator rights are needed only for the packages and the permission rules.

```bash
sudo dnf install cmake gcc-c++ libusb1-devel systemd-devel mesa-libGL-devel libX11-devel libXrandr-devel libXinerama-devel libXcursor-devel libXi-devel gtk3-devel   # Fedora; other systems: the same -dev packages
mkdir -p ~/rs_old && cd ~/rs_old
git clone --depth 1 --branch v2.54.2 https://github.com/IntelRealSense/librealsense.git && cd librealsense && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE=$(which python3) -DFORCE_RSUSB_BACKEND=ON \
      -DBUILD_EXAMPLES=ON -DBUILD_GRAPHICAL_EXAMPLES=ON -DBUILD_GLSL_EXTENSIONS=ON -DBUILD_TOOLS=ON -DBUILD_UNIT_TESTS=OFF \
      -DCMAKE_CXX_FLAGS="-include cstdint"
make -j6
```
The flag `-include cstdint` is needed because this old code does not compile with a recent GCC without it. The build takes several minutes. It produces `build/Release/pyrealsense2*.so`, `rs-enumerate-devices` and `realsense-viewer`.

**Permissions (once, administrator rights).** The USB device is otherwise not accessible to a normal user (error `RS2_USB_STATUS_ACCESS`). The rules of the SDK mention the group `plugdev`, which Fedora does not have, so they are ignored. Fix:
```bash
sudo cp ~/rs_old/librealsense/config/99-realsense-libusb.rules /etc/udev/rules.d/
sudo groupadd plugdev      # only if the group does not exist
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="8086", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/98-realsense-uaccess.rules
sudo systemctl restart systemd-udevd && sudo udevadm control --reload-rules && sudo udevadm trigger
```
Unplug and plug the camera. Check: `~/rs_old/librealsense/build/Release/rs-enumerate-devices -s` must list the camera.

**USB speed.** Check with `lsusb -t`: `480M` is USB 2 (a USB 2.0 cable or port), `5000M` or `10000M` is USB 3. On USB 2 the L515 gives colour up to 640x480 and depth only 320x240, and the image quality is clearly lower. Use a USB 3 cable and a USB 3 port when you can.

**Camera settings** in `server/config.yaml`, section `camera:` (the values for USB 2):
```yaml
camera:
  type: realsense
  width: 640
  height: 360
  depth_width: 320
  depth_height: 240
  fps: 30
  sdk_path: /home/<user>/rs_old/librealsense/build/Release    # this build is used instead of the pip package
```
With a USB 3.0 connection try colour 1280x720 and depth 640x480 **[not tested]**. Do not update the camera firmware from the viewer: version 1.5.8.1 is the one this SDK recommends.

### 6.2 Other RealSense cameras (D4xx) and other depth cameras
- A D4xx camera normally works with `pip install pyrealsense2` and no `sdk_path` **[not tested]**.
- A depth camera from another maker needs a small adapter (three functions). See `server/cameras/README.md`; check it with `python server/tools/check_camera.py --module <file> --class <name>`.
- For tests without a depth camera, a normal webcam can be used (colour only, so no 3D): `type: webcam` and `device:` the name (Linux) or the number (Windows).

### 6.3 Check the camera
```bash
python server/tools/check_camera.py --type realsense --options '{"width":640,"height":360,"depth_width":320,"depth_height":240,"fps":30,"sdk_path":"/path/to/build/Release"}'
```
It prints `OK` lines and saves `colour.png` and `depth.png`. Look at both: colours must look natural and the depth must follow the objects.



## Development roadmap

The initial API integration focuses on 2D/3D image uploads, component detection, pose output, hazard reporting and traceability. Further stages connect the live camera, table-marker checks, hand-detection gate, annotation review, central model training and model distribution.

This repository provides the project structure and interface documentation. Application modules, model integration and end-to-end tests are added as the system is developed.

**Data management:** Raw photographs, original datasets, `.pt` weights, `runs/`, `folds/` and `dataset_log/` should not be committed to GitHub.
