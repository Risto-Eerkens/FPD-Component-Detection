# FADA Flat Panel Display Disassembly Automation

Software that detects the components of flat-panel displays (FPDs) in camera images, to support robotic disassembly. It segments the parts, estimates their 3D position and orientation when depth is available, and warns about backlight lamps that may contain mercury. Project of the Applied Data Science for Engineering course (MADS4Engineering), with INESC TEC.

**The dataset and the model weights are not distributed.** To use the detection you train your own models (see [training](training/README.md)).

## Parts of the system

| Part | Where it runs | What it does |
|---|---|---|
| `client/` | operator station (CPU is enough) | operator window and local detection API: camera or uploaded image, hazard alert, review, "add to dataset". Works without a network. |
| `server/` | central server (NVIDIA GPU for training) | administration site: stations and tokens, sample review (export to CVAT), training, model distribution |
| `common/` | both | detection, 3D pose, cameras, API, class list |

For the rectangular parts (`box_classes` in `config.yaml`: monitor assembly, LCD glass, front bezel, rear cover, light guide plate, optical films) the detection also returns a rotated bounding box, for tools that cut straight lines such as a saw; with depth, its corners are also given in metres in the camera frame. The other parts are described by their outline only.

The software **never commands a robot**: it reports what it sees, where, and how confident it is. Any error or missing hazard information must be treated as not safe.

## Repository structure

```text
client/      station application (config.yaml, operator window)
server/      central server (config.yaml, administration site)
common/      shared code and the class list (fada_common/classes.yaml)
training/    training and evaluation scripts
hands/       scripts of the hand detector (privacy filter)
docs/        API specification, architecture, component descriptions, credits
data/        notes about the dataset (no data)
run_tests.py runs every test
```

## Installation

The **station** (where the operator works) and the **central server** (training and administration) are installed separately, usually on different machines. Follow only the part you need. In both, PyTorch is installed first, from the index that matches the machine.

### Station (operator PC)

The station can be installed from a ready-made package (below) or from the source code (Linux and Windows sections).

#### Install from the packages (no Python needed)
Download from the [Releases page](https://github.com/Risto-Eerkens/FPD-Component-Detection/releases):

| System | CPU only | NVIDIA GPU (driver 580 or newer) |
|---|---|---|
| Windows | `FADA-Station-Setup.exe` | `FADA-Station-GPU-Setup.exe` |
| Linux x86-64 | `FADA-Station-x86_64.AppImage` | `FADA-Station-GPU-x86_64.AppImage` |

On Linux make the file executable and run it (`chmod +x FADA-Station-*.AppImage`); without FUSE add `--appimage-extract-and-run`. The packages contain no screen-detection weights: load them as described in [Run the station](#run-the-station). The central server is installed from the source code only.

#### Install on Linux
```bash
# system packages
#   Ubuntu:  sudo apt install git python3 python3-venv libgl1 libxcb-cursor0
#   Fedora:  sudo dnf install git python3 python3-pip mesa-libGL xcb-util-cursor
git clone https://github.com/Risto-Eerkens/FPD-Component-Detection.git
cd FPD-Component-Detection
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r client/requirements.txt
pip install "pywebview[qt]"          # the operator window (Qt); without it the window does not open
```
Optional, to use an NVIDIA GPU on the station (GTX 16 series up to RTX 50, driver 580 or newer): install PyTorch from `https://download.pytorch.org/whl/cu130` instead of the `cpu` index.

#### Install on Windows
```powershell
winget install -e --id Python.Python.3.12 --source winget --scope user     # then open a NEW terminal
git clone https://github.com/Risto-Eerkens/FPD-Component-Detection.git     # without git: download the ZIP from the repository page
cd FPD-Component-Detection
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r client/requirements.txt
```
Optional, to use an NVIDIA GPU: use the `cu130` index instead of `cpu`.
Optional, for an Intel RealSense camera (D4xx): `.\.venv\Scripts\python.exe -m pip install pyrealsense2`. The installers (`.exe`) include it from version 1.0.2 on; with the first Windows installers install it by hand into their Python.

Install under your user folder: on Windows the files with password hashes, tokens and the TLS key are protected only by the permissions of the folder. What was tested on Windows is listed in [docs/WINDOWS_INSTALL.md](docs/WINDOWS_INSTALL.md).

#### Run the station
```bash
source .venv/bin/activate                    # Linux
python client/run_window.py --start-api      # Windows: .\.venv\Scripts\python.exe client/run_window.py --start-api
```
The station starts without the screen-detection weights (only `hands.pt` is needed, for the privacy filter and automatic capture). Load the weights in one of two ways:
- In the window: the red **Models** button (visible while a model is missing) opens a dialog where you choose the size (small or large) and load a `.pt` file in YOLO format. The file is checked before use (it must open as a YOLO model, have the station's class list and pass a test run) and is kept after a restart. Load only `.pt` files from a source you trust: a YOLO `.pt` file can run code when it is opened.
- Or put `yolo26s-seg.pt` and/or `yolo26x-seg.pt` in `client/models/`, or let the central server send them.

With only one model installed, the station uses it and shows a warning that the recommended model for this computer is missing.

### Central server

An NVIDIA GPU is needed for training (see [Hardware & OS Requirements](#hardware--os-requirements)); the administration site also starts without one.

#### Install on Ubuntu Server 24.04
1. NVIDIA driver, version 580 or newer:
```bash
sudo apt update
sudo apt install ubuntu-drivers-common
ubuntu-drivers list --gpgpu              # the available versions
sudo apt install nvidia-driver-580       # or a newer one from the list
sudo reboot
nvidia-smi                               # must show the GPU
```
With Secure Boot enabled, follow the on-screen password and **Enroll MOK** steps at the reboot.

2. The software:
```bash
sudo apt install git python3 python3-venv libgl1
git clone https://github.com/Risto-Eerkens/FPD-Component-Detection.git
cd FPD-Component-Detection
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r server/requirements.txt
```
On Windows, the same steps as for the station, with the `cu130` index and `server/requirements.txt`.

**Windows limitations (server):** installing SAM in CVAT from the site works only on Linux; the program does not restrict the permissions of the files with password hashes, tokens and the TLS key, so install under your user folder (what was tested: [docs/WINDOWS_INSTALL.md](docs/WINDOWS_INSTALL.md)).

The first training of each size downloads the public Ultralytics starting weights (`yolo26s-seg.pt`, `yolo26x-seg.pt`) into `training/`; a server without internet needs these files copied there.

#### Run the server
```bash
source .venv/bin/activate
python server/run_server.py --host 0.0.0.0
```
At the first start the account `root` is created with a temporary password shown once in the terminal; it must be changed at the first sign-in. Another way: `python server/make_admin.py root --root`. The site is at `https://<server address>:8000/admin` (own certificate). Station tokens are created on the site or with `python server/make_token.py <station_id>`.

**Optional: start the server with the system (Linux).** Start it once by hand first (to see the temporary password), stop it with Ctrl+C, then run this **inside the repository folder** (the service takes its paths from the current folder):
```bash
cd ~/FPD-Component-Detection     # change if you cloned it elsewhere
sudo tee /etc/systemd/system/fada.service <<EOF
[Unit]
Description=FADA central server
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$PWD
ExecStart=$PWD/.venv/bin/python -u server/run_server.py --host 0.0.0.0
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now fada
```
Check it with `systemctl status fada`, read its messages with `journalctl -u fada -f`, and turn it off with `sudo systemctl disable --now fada`.

#### Optional: CVAT for the review of samples (needs Docker)
Docker is installed by hand (it needs `sudo`); CVAT is then downloaded and started from the site. Keep at least 15 GB of disk free.

1. Install Docker and the compose plugin (Ubuntu 24.04 packages):
```bash
sudo apt update
sudo apt install docker.io docker-compose-v2 docker-buildx     # buildx is needed to build SAM
sudo usermod -aG docker $USER     # this user then has rights equivalent to administrator
sudo reboot
```
2. Check it, without `sudo`:
```bash
docker compose version
docker buildx version
docker ps
```
3. Start the server, open your profile on the site and press **Install CVAT** in the CVAT card (the first start downloads several GB). The site shows the CVAT account once: write it down. CVAT is installed on the network address of the server (`http://<server address>:8080`) and answers only to it, so give the server a fixed IP address; to use another name, set `CVAT_URL` in `.env` before installing.
4. Optional, SAM for assisted annotation in CVAT (Linux only): after CVAT is installed, download `nuctl` once into its folder (the version must match the one CVAT uses):
```bash
cd ~/cvat
V=$(grep -oP 'nuclio/dashboard:\K[0-9]+\.[0-9]+\.[0-9]+' components/serverless/docker-compose.serverless.yml)
curl -L -o nuctl-$V-linux-amd64 https://github.com/nuclio/nuclio/releases/download/$V/nuctl-$V-linux-amd64
chmod +x nuctl-$V-linux-amd64
```
Then press **Install SAM** in the SAM card of the site. SAM runs on the CPU with the ViT-H model (the only one the SAM tool of CVAT works with), so the first click on a photo takes tens of seconds.

## Tests
```bash
python run_tests.py
```
Tests that need dataset photos or model weights report `SKIP`.

## API

Local network only, one token per station. Full specification: [docs/api/openapi.yaml](docs/api/openapi.yaml), examples: [docs/api/CURL_EXAMPLES.md](docs/api/CURL_EXAMPLES.md), summary: [docs/api/README.md](docs/api/README.md).

## Classes

The default list has 21 classes: `monitor_assembly`, `stand`, `front_bezel`, `rear_cover`, `metal_shield`, `main_board`, `power_board`, `button_board`, `cable`, `lcd_metal_frame`, `lcd_glass`, `optical_films`, `light_guide_plate`, `reflector_sheet`, `backlight_strip`, `panel_chassis`, `led_strip`, `inner_frame`, `driver_board`, `adhesive_tape`, `connector`.

The list can be changed: edit `common/fada_common/classes.yaml` and `hazard_classes` in `client/config.yaml` and `server/config.yaml`. Do it **before** annotating and training: a model only works with the list it was trained with. A different list has not been tested.

## Dataset and results

The models of this project were trained on 438 photos of disassembled LCD monitors, grouped by display (D1 to D9). D6 holds loose parts and an empty table and is used only for training. All photos were reviewed by hand to remove identifiable personal data. The photos are not distributed.

The delivered models were trained on D1 to D6 and D9 (365 photos), with D8 (33 photos) for validation and early stopping. They were tested once on D7 (40 photos), a display never used for training or tuning.

Mask mAP50 (image size 640, Ultralytics):

| Model | Cross-validation, new displays (mean of 7 folds) | Final test on D7 |
|---|---|---|
| YOLO26s-seg | 0.715 | 0.831 |
| YOLO26x-seg | 0.763 | 0.934 |

Mercury lamps found at confidence 0.10: 4 of 6 on D7 for both models; 11 (s) and 17 (x) of 21 in the cross-validation folds with lamps. The lamp target (recall 0.90) is not reached yet. D7 is a single display and appears to be an easy one for segmentation, so the cross-validation value is the better estimate for a new display. YOLO26 was chosen after a comparison with other segmentation model families.

## Hardware & OS Requirements

**x86-64** systems with AVX2 are required (Linux or Windows; ARM is not supported). The tables below were measured or estimated on Linux. The system automatically selects between the small (`s`) and full/large (`x`) models at runtime based on station hardware and a default 5.5-second inference time limit.

### Client (Operator Station)

<details>
<summary>Client: Small Model (`yolo26s-seg`)</summary>

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core M-5Y10 | Intel Core i3-4005U (2 cores / 4 threads) or better |
| **RAM** | 4 GB (Linux) 8 GB (Windows) | 4 GB (Linux) 12 GB (Windows) |
| **GPU** | Not required | Not required |
| **Storage** | 10 GB free space | 30 GB free space |
| **OS** | x86-64 Fedora 43, Windows 11 Home | x86-64 Ubuntu 24.04.5 LTS, Windows 11 Home|
| **Camera** | RGB-D camera (≥ 1280×720 colour, aligned depth, USB 3.0) | Intel RealSense L515 or better |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

</details>

<details>
<summary>Client: Full Model (`yolo26x-seg`)</summary>

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i3-4005U (2 cores) or better | Ryzen 7 5700U or better |
| **RAM** | 8 GB (Linux) 12 GB (Windows) | 8 GB (Linux) 16 GB (Windows) |
| **GPU** | Not required | Optional: NVIDIA GTX 1630 4 GB or newer (GTX 16 series up to RTX 50, driver 580 or newer) |
| **Storage** | 10 GB free space | 30 GB free space |
| **OS** | x86-64 Fedora 43, Windows 11 Home| x86-64 Ubuntu 24.04.5 LTS, Windows 11 Home |
| **Camera** | RGB-D camera (≥ 1280×720 colour, aligned depth, USB 3.0) | Intel RealSense L515 or better |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

</details>

### Server (Central Machine for Training & Admin Dashboard)

<details>
<summary>Server: Small Model (`yolo26s-seg`)</summary>

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i3-12100 (4 cores) | Intel Core i5-12400 (6 cores) |
| **RAM** | 16 GB | 32 GB |
| **GPU** | NVIDIA GTX 1650 (4 GB VRAM) | NVIDIA RTX 3050 (6 GB VRAM) or better *(NVIDIA GPUs only)* |
| **Storage** | 200 GB free space (SSD) | 1 TB free space (SSD) |
| **OS** | Ubuntu Server 24.04 LTS (with NVIDIA driver installed) or similar | Ubuntu Server 24.04 LTS (with NVIDIA driver installed) or similar |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

</details>

<details>
<summary>Server: Full Model (`yolo26x-seg`)</summary>

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-12400 (6 cores) | Intel Core i5-13400 (10 cores) |
| **RAM** | 16 GB | 32 GB |
| **GPU** | NVIDIA RTX 4060 (8 GB VRAM) | NVIDIA RTX 4070 (12 GB VRAM) or better *(NVIDIA GPUs only)* |
| **Storage** | 200 GB free space (SSD) | 1 TB free space (SSD) |
| **OS** | Ubuntu Server 24.04 LTS (with NVIDIA driver installed) or similar  | Ubuntu Server 24.04 LTS (with NVIDIA driver installed) or similar |
| **Network** | 100 Mbit/s (Ethernet) | 1 Gbit/s (Ethernet) |

</details>

**Optional on the server:** sample review with CVAT also needs Docker (Engine, compose plugin and buildx) and at least 15 GB of free disk space; see [CVAT for the review of samples](#optional-cvat-for-the-review-of-samples-needs-docker).

## Privacy and data retention

- The hand detector blocks "add to dataset" when a hand is visible and delays the automatic capture. It is a **privacy layer, not a certified safety function**.

## Licence and credits

GNU Affero General Public License v3.0 (AGPL-3.0), see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party software and data: [docs/CREDITS.md](docs/CREDITS.md).

## Project documents

| Topic | Document |
|---|---|
| Architecture diagram | [System architecture](docs/diagram/System_Architecture.md) |
| Component descriptions | [Architecture components](docs/report/Component_Descriptions.md) |
| API specification | [OpenAPI YAML](docs/api/openapi.yaml) and [API documentation](docs/api/README.md) |
