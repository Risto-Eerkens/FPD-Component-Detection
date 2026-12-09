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

Install under your user folder: on Windows the files with password hashes, tokens and the TLS key are protected only by the permissions of the folder. What was tested on Windows is listed in [docs/WINDOWS_INSTALL.md](docs/WINDOWS_INSTALL.md).

#### Run the station
```bash
source .venv/bin/activate                    # Linux
python client/run_window.py --start-api      # Windows: .\.venv\Scripts\python.exe client/run_window.py --start-api
```
The station starts without the screen-detection weights (only `hands.pt` is needed, for the privacy filter and automatic capture). Load the weights in one of two ways:
- In the window: the red **Models** button (visible while a model is missing) opens a dialog where you choose the size (small or large) and load a `.pt` file in YOLO format. The file is checked before use (it must open as a YOLO model, have the station's class list and pass a test run) and is kept after a restart.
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

# FADA Operator Manual
## Workstation / Client

### 1. Overview

#### 1.1 What is FADA?

FADA is a desktop application used by the operator at the work station. It uses a camera to capture images of displays during disassembly and automatically detects the parts visible in the image.

The application shows:

- which parts have been detected
- where the parts are located
- the confidence level of each detection
- 3D position and size when depth data is available

The system recognises 21 different part classes, including backlight lamps, the main board, cables and connectors.

#### 1.2 What FADA does not do

FADA does **not** control the robot.

FADA is not error-free. A detection can be incorrect or a part can be missed. Low-confidence detections are marked for review and the operator must always verify the result against the physical display.

FADA does not provide 3D positions without depth data, 3D information is only available when depth data is provided.

FADA does not guarantee correct detections it can miss parts or classify them incorrectly.

FADA does not guarantee that no lamp is present a lamp can be missed or hidden underneath other components.

FADA does not replace the operator's physical inspection the operator must always verify the detected parts and lamp status.

FADA does not automatically make safety decisions an error or missing detection must not be interpreted as “safe.”

FADA does not operate independently of the rest of the system. Some functions, such as token management, reporting, model management and training, are handled through the central server.

**Important:** An error, missing detection or absence of a lamp detection must never be interpreted as proof that the display is safe.

---

## 2. Before You Start

Before starting the application, make sure that:

1. The workstation has FADA installed and the required model files are not available.
2. A supported camera is connected, preferably a depth camera such as Intel RealSense or OAK-D.
3. Four printed black-and-white corner markers are placed around the work area.
4. All four markers are clearly visible and are not covered or cut off at the edge of the image.
5. The display is positioned inside the four markers.
6. The work area has good, even lighting without strong reflections on the display.
7. You have a valid station token.

If you do not have a station token, contact an administrator.

---

## 3. Starting FADA

### 3.1 Starting from the desktop

On a normal workstation, start FADA using the desktop shortcut:

- **Linux:** Double-click **FADA Operator**.
- **Windows:** Double-click the shortcut to **start_operator.bat**.

A blue screen with the FADA logo and **"Loading..."** appears.

Wait until loading is complete and the operator window opens. Loading the models may take some time.

When you close the application window, FADA stops automatically.

### 3.2 Starting from a terminal

If required, FADA can also be started from the project folder using:

```bash
python client/run_window.py --start-api
```

The application normally performs detection locally on the workstation. The central server does not need to be running just to capture images and perform detection.

If the application does not start, check `FADA_operator.log` in your home folder and provide the error message to the technical person in charge.

---

## 4. Connecting the Workstation

The station only needs to be connected the first time or when the saved token has been removed.

When the **"Connect this station"** window appears:

1. Enter the station token.
2. Click **Connect**.

The token is saved locally and normally does not need to be entered again.

If you do not have a token, select **Ask for a token**. If the application asks you to contact an administrator, contact the person responsible for the FADA system.

To remove the saved token, use **Forget token** under the connection settings.

The connection status is shown in the application. Normal operation should only continue when the station is connected.

---

# 5. Using the FADA Interface

The FADA window contains three main tabs:

- **Camera**
- **Upload**
- **Settings**

## 5.1 Camera tab

The Camera tab contains the live camera view.

### Capture now

Takes a photo immediately and starts detection.

### Automatic capture

When enabled, FADA automatically captures an image when:

- your hands have left the camera view
- the image is stable
- the required time without hands has passed

Only one photo is taken for each hand entry/exit cycle.

### Restart live view

Appears when the camera stream has stopped because of an error. Click it to restart the live view.

---

# 6. Making a Detection

Follow these steps for each detection:

### Step 1 – Position the display

Place the display you are going to disassemble inside the four corner markers.

Make sure all four markers are visible.

### Step 2 – Remove your hands

Move your hands completely out of the camera's view.

### Step 3 – Capture the image

You can capture the image in two ways:

**Automatic capture**

If Automatic capture is enabled, FADA captures the image automatically when the work area is clear of hands and the image is stable.

**Manual capture**

Click **Capture now** to take a photo immediately.

If your hands remain in the camera view for too long, FADA displays:

> "Take your hands away from the camera view."

### Step 4 – Wait for processing

While the image is being processed, FADA displays:

**"Capturing and analysing..."**

After processing, the live camera view is replaced by the detection result.

---

# 7. Understanding the Detection Result

The result screen contains an annotated image and an object table.

## 7.1 Summary information

The result includes information such as:

- **Mode** – `camera_3d` when depth data is available, or `camera_2d` for colour-only images
- **Model** – model used for the detection
- **Timing** – processing time
- **Objects** – total number of detected parts and number marked for review

## 7.2 Detection image

Each detected part is shown with a coloured outline.

A dashed outline means that the detection has been marked **for review**, normally because the confidence is low.

Clicking an object in the table highlights the corresponding part in the image.

## 7.3 Object table

Each detected part can include:

- object index
- class name
- confidence score
- review status
- bounding size

Depth quality can be reported as:

- `ok`
- `unstable_axes`
- `low_points`
- `no_depth`

Warnings are displayed separately when necessary.

---

# 8. Lamp Hazard Alert

## Important safety information

Older displays may contain backlight lamps containing mercury. Mercury is toxic.

If FADA detects a lamp, a red **HAZARD** alert appears.

The system remains stopped until the operator responds to the alert.

Choose one of the following:

| Button | Meaning |
|---|---|
| **Lamp visible** | The lamp is physically present. |
| **Lamp covered** | The lamp is present but is still covered by other parts at this stage of disassembly. |
| **False alarm** | No lamp is physically present. |

### Always verify the display physically

FADA can miss lamps. A lamp may also be hidden underneath other components and only become visible during a later stage of disassembly.

Therefore:

**No lamp detection does not mean that no lamp is present.**

The operator must always inspect the physical display directly.

If no response is provided, the system remains stopped.

The lamp detection threshold is intentionally low and cannot be changed by the operator.

---

# 9. Correcting and Reporting Results

After reviewing a detection, the operator can report problems or submit verified results.

## 9.1 Report a problem

Select **Report a problem** and choose the appropriate type:

- `lamp_not_detected` – a lamp was present but not detected
- `wrong_class` – the detected part has the wrong class
- `wrong_pose` – the detected position or pose is incorrect
- `other` – another type of problem

Enter additional information in **Note** and click **Send**.

For `lamp_not_detected`, also inform the technical person in charge because automatic real-time notification is not currently available.

---

## 9.2 Confirm and send for review

This option sends the original photo and the parts checked by the operator for engineering review and future model training.

Before sending:

1. Select only the parts you have personally verified as correct.
2. Confirm the submission.

Photos containing hands are rejected and are not saved. If hands are visible, take a new photo without hands.

---

## 9.3 Export coordinates

When depth data is available, detected coordinates can be exported to a `.json` file.

The coordinates are expressed in the **camera coordinate frame**, not the robot coordinate frame.

The file is saved locally in the folder configured under **Settings → Export**.

Coordinate export is unavailable when no depth data is present.

---

# 10. Using an Existing Photo

FADA can detect parts from an existing image instead of using the live camera.

1. Open the **Upload** tab.
2. Select a **Colour photo**.
3. If available, select a **Depth** file.
4. Click **Detect uploaded photo**.

Supported depth data includes:

- 16-bit PNG depth maps in millimetres
- RealSense `.ply` files

### Advanced camera intrinsics

The **Advanced: camera intrinsics** section contains:

- `fx`
- `fy`
- `cx`
- `cy`

Only enter these values when using depth data captured with another camera.

If no depth data is provided, FADA produces only 2D results and no 3D positions are available.

---

# 11. Settings

## 11.1 Live view

**Frames per second**

Controls the smoothness of the live camera view.

Available values include:

- 16 fps
- 24 fps
- 25 fps
- 30 fps

Lower values reduce system load.

## 11.2 Detection

**Model**

- `auto` – automatically selects the appropriate model
- `s` – smaller and faster
- `x` – larger and slower

When the workstation is too slow, `auto` can automatically switch to the smaller model.

**conf**

Sets the minimum confidence threshold for detections.

If left empty, the default value of 0.5 is used.

This setting does not change the lamp detection threshold.

## 11.3 Automatic capture

Controls automatic image capture.

The settings include:

- **On when the app starts**
- **Hand check every (seconds)**
- **Seconds without hands before the photo**

The default values are 0.25 seconds for hand checking and 1 second without hands before capture.

## 11.4 Export

Specifies the folder where exported coordinate files are saved.

Click **Save** to apply the selected folder.

## 11.5 Connection

Shows the current connection status and allows the station token to be updated.

## 11.6 This station

Displays technical information about the workstation, including:

- CPU
- RAM
- GPU
- VRAM
- detected camera
- inference location
- model availability
- approximate inference time

## 11.7 Reset to defaults

Restores all settings to their default values.

---

# 12. Troubleshooting

| Problem | What to do |
|---|---|
| **No camera image** | Check the camera connection. If the camera is unavailable, use the Upload tab. |
| **Live view stopped** | Click **Restart live view**. |
| **"Limits not detected"** | Make sure all four corner markers are visible. Clear the table, improve lighting, and check that no marker is covered or cropped. |
| **Model unavailable or very slow** | FADA may automatically switch to the smaller model (`s`). |
| **Invalid token** | Open Settings → Connection and enter a valid token. |
| **"Something went wrong"** | Read the error message, click **Close**, and try again. |
| **Problem keeps occurring** | Report the time of the error and the Request ID to the technical person in charge. |

### Important

An error does **not** mean that the display is safe.

Always treat an error as:

**No result — not "no lamps".**

---

# 13. Finishing

When you are finished, close the FADA window.

The application exits automatically.

For standard webcams, the camera device may remain occupied for approximately 10 seconds after image requests stop.

# FADA Server & Administration Manual

## 1. Overview

The FADA server runs on a separate host computer and provides central services for the operator stations.

Operator stations connect to the server over the local network using the server's IP address and a station token.

The server is responsible for functions such as:

- station management
- user management
- model distribution
- hazard and operator reports
- sample review
- CVAT export
- model training
- model performance tracking
- administration logs

**Security:** The FADA server must remain on an internal network and must not be exposed directly to the public internet.

---

# 2. Starting the Server

## 2.1 Find the server IP address

Identify the IP address of the server computer, for example:

`192.168.1.10`

## 2.2 Start the server

From the project folder, run:

```bash
nohup python server/run.py --host 0.0.0.0 > server/api_live.log 2>&1 &
```

The `--host 0.0.0.0` option allows stations on the local network to connect to the server.

Without this option, the server only accepts connections from localhost (`127.0.0.1`).

## 2.3 Firewall

If a firewall is enabled on the server, port **8000** must be accessible from the local network.

This requires administrator privileges.

---

# 3. Administration Interface

Open the administration interface in a browser:

```text
http://SERVER-IP:8000/admin
```

For example:

```text
http://192.168.1.10:8000/admin
```

On the server itself, the following address can also be used:

```text
http://127.0.0.1:8000/admin
```

---

# 4. Initial Administrator Setup

When the server is started for the first time and no accounts exist, a root account is created.

The temporary password is displayed once and written on the screen:

```text
server/api_live.log
```

Check the log before restarting the server because redirecting output using `>` overwrites the previous log file.

If the root password is forgotten, run:

```bash
python server/make_admin.py root
```

If `/admin` only returns raw JSON instead of the administration interface, check that:

```yaml
admin:
  enabled: true
```

is enabled in `config.yaml`, then restart the server.

---

# 5. Station Tokens

Each operator station requires a unique station token.

Tokens are created from the **Users** page using the root account.

The token is displayed only once.

After creating the token:

1. Give the token to the relevant workstation operator.
2. Enter it in the FADA client.
3. The workstation can then connect to the server.

The server URL used by the workstation is configured in the client's `.env` file or configuration.

---

# 6. Stopping the Server

First identify the server process:

```bash
ss -ltnp | grep :8000
```

Locate the process ID (PID).

Stop the process using:

```bash
kill <PID>
```

Do **not** use:

```bash
pkill -f
```

---

# 7. Administration Interface

The administration interface contains a common header with:

- **Menu** – opens and closes the navigation drawer
- **Bell** – opens notifications
- **User menu** – account settings and logout
- **Time-range selector** – controls the reporting period
- **Updated** – shows the most recent refresh time

---

# 8. Dashboard

The Dashboard provides a high-level overview of the FADA system.

It includes:

### Displays disassembled per station

Shows the number of displays processed per hour, grouped by station.

### Errors reported

Shows the percentage of operator-reported errors compared with total activity.

### Stations

Shows which stations are online or offline and when they were last seen.

### Models running

Shows which model version is currently running on each station.

### Top models running

Shows hit-rate percentages for the most frequently used models.

### Samples to review

Shows the status of the review workflow:

- Done
- In CVAT
- To do

### Models pending training

Shows scheduled training jobs and their target dates.

An **overdue** status means that the scheduled date has passed.

---

# 9. Stations

The Stations page provides information about connected workstations.

The station table can show:

- station status
- last-seen time
- active model
- previous model
- number of disassembled displays
- number of requests
- reported problems
- lamp alerts

Lamp alerts are divided into:

- Lamp visible
- Lamp covered
- False alarm

## Revoke a station

Use **Revoke a station** to immediately block a station by revoking its token.

1. Select the station.
2. Enter your password.
3. Click **Revoke station**.

## Models per station

Shows the current and previous model assigned to each station.

## Send new model

Pushes a new model to an online station.

## Roll back

Restores the previous model.

This option is unavailable if no previous model exists.

## Schedule send

Schedules a model deployment for a station that is currently offline.

---

# 10. Hazard Alerts and Operator Reports

## 10.1 Hazard alerts

The Hazard alerts page lists lamp alerts generated by the operator stations.

The table includes information such as:

- timestamp
- station
- detected class
- confidence
- operator response
- note
- capture image

Operator responses include:

- Lamp onfirmed
- Lamp covered
- False alarm
- Unanswered

Summary counters show the number of alerts in each category.

## 10.2 Reports from operators

This section lists problems reported by operators:

- Lamp not detected
- Wrong class
- Wrong pose
- Other

Each report has a status, such as open or closed, and may contain a link to the associated image.

---

# 11. Samples to Review

The Samples to review page manages images submitted by operator stations for engineering review and model training.

The table can show:

- selection checkbox
- station
- monitor/display
- object count
- status

## Open

Opens the selected sample image.

## Task name in CVAT

Defines the name of the CVAT task to be created.

## Export selected to CVAT

Exports only the selected samples to CVAT.

## Export all pending

Exports all pending samples to CVAT.

If the warning **"No CVAT token saved"** appears, the user's CVAT token must be added under **Edit profile**.

---

# 12. Reviewed Samples

The Samples reviewed section contains samples that have already been annotated or reviewed in CVAT.

These samples can be prepared for training.

### Export selected to training

Moves selected samples into the training set.

### Export all ready

Moves all samples marked as ready into the training set.

---

# 13. Training

The Training page controls the model training workflow.

## New photos from the review

Shows newly submitted photos from the review process.

## Data for the next training

Shows information for each monitor, including:

- total photo count
- number of new photos
- lamp count

## Dataset split

Assign each monitor to:

- Train
- Validation
- Test

Click **Confirm** to save the dataset split.

---

# 14. Training Parameters

Training parameters include settings such as:

- image size
- epochs
- batch size
- seed
- rotation
- copy-paste
- mosaic

The system provides default values for these parameters.

Use the default values unless there is a specific reason to change them.

---

# 15. Starting Training

The **Trainings on this server** section shows active and scheduled training jobs.

The **This server** section displays GPU information and an estimated training time.

## GPU selector

Select which graphics card should be used.

## Model to train

Select:

- `yolo26s-seg`
- `yolo26x-seg`

The required GPU memory differs between the models.

## Train now

Starts training immediately when the selected GPU is available.

## Schedule training

Schedules training to start at a later time.

---

# 16. Models

The Models page provides information about trained and deployed models.

## Models in use

Shows the models currently active on the stations.

## Training runs

Lists completed training runs, including:

- model name
- mAP50
- approval status

## Performance

Displays detailed performance metrics for a selected training run.

## Log

Displays the training log.

## Model ranking

Compares models using information such as:

- number of photos
- reported problems
- hit rate
- mAP50

## Details

Opens detailed information about the selected model.

## Models available

Lists model weights stored on the server, including:

- version
- mAP50
- last-used time
- file size

---

# 17. Model Deployment and Deletion

## Send new models

Distributes an updated model to operator stations.

## Delete weights

Deletes older model weights after password confirmation.

The newest models and models used within the previous seven days cannot be deleted.

## Add a training log

Use this function to register a training run performed on another computer.

Enter:

- Log
- Name
- Validation set, if applicable
- Weights

Then click **Add training**.

---

# 18. Administration Log

The Admin log is a read-only audit log of administrator actions.

It records:

- timestamp
- user
- IP address
- action
- details
- result

Results may include:

- ok
- failed
- blocked

An orange indicator identifies higher-sensitivity actions.

The log can be filtered by:

- time period
- user
- action type

---

# 19. About

The About page provides system information.

## Version

Shows:

- system version
- API version
- class-list version
- active models

## Server system

Shows:

- operating system
- CPU
- RAM
- GPU
- disk information

## Licences

Lists licences for open-source and third-party libraries.

## Help

Provides links to:

- API documentation
- README
- user manual

---

# 20. Account Settings

The Edit profile page allows administrators to manage their account.

## Profile

Update:

- display name
- avatar

Click **Save** to apply changes.

## Change password

Enter:

1. Current password
2. New password
3. New password again

The new password must contain at least 10 characters.

## Two-factor authentication

Use **Set up 2FA** to enable two-factor authentication.

Password confirmation is required.

## CVAT token

Save the personal CVAT token required for exporting samples to CVAT.

Password confirmation is required.

---

# 21. SAM / CVAT

The **SAM (CVAT)** section is available to the root user.

It allows annotation-assistance support to be installed in CVAT.

Select:

- Hardware
- Model

Then click **Save and install**.

Once configured, the hardware and model selection cannot be changed.

---

# 22. User Management

The Users page is available to the root user.

The user table shows:

- account name
- role
- 2FA status
- account status

## Revoke

Disables or blocks an account.

## Reset password

Resets the user's password.

## Create an admin or station

To create a new account:

1. Enter the user's **Name**.
2. Select the **Role**.
3. Enter a temporary password of at least 10 characters.
4. Confirm using your own password.
5. Click **Create**.

Users who sign in with a temporary password must change it immediately.


# 23. Basic Security Rules

The following rules should always be followed:

- Keep the FADA server on an internal network.
- Do not expose the server directly to the public internet.
- Keep administrator passwords secure.
- Treat station tokens as credentials.
- Do not share administrator credentials.
- Revoke tokens or accounts that should no longer have access.
- Keep track of model deployments and training runs through the administration interface.
- Use the Admin log when investigating unexpected changes.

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

Fluorescent lamps found at confidence 0.10: 4 of 6 on D7 for both models; 11 (s) and 17 (x) of 21 in the cross-validation folds with lamps. The lamp target (recall 0.90) is not reached yet. D7 is a single display and appears to be an easy one for segmentation, so the cross-validation value is the better estimate for a new display. YOLO26 was chosen after a comparison with other segmentation model families.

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
