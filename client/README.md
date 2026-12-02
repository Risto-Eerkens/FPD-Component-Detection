# Station (client)

Start the operator window from the repository root: `python client/run_window.py --start-api`. Settings: `client/config.yaml`; the server address can be set in `.env` (see `.env.example`).

## Cameras

**Only one program can use the camera at a time** (the detection service, the Intel viewer, and test pages share it).

### Intel RealSense L515 on Linux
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

**Camera settings** in `client/config.yaml`, section `camera:` (the values for USB 2):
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

### Other RealSense cameras (D4xx) and other depth cameras
- A D4xx camera normally works with `pip install pyrealsense2` and no `sdk_path` **[not tested]**.
- A depth camera from another maker needs a small adapter (three functions). See `common/fada_common/cameras/README.md`; check it with `python common/tools/check_camera.py --module <file> --class <name>`.
- For tests without a depth camera, a normal webcam can be used (colour only, so no 3D): `type: webcam` and `device:` the name (Linux) or the number (Windows).

### Check the camera
```bash
python common/tools/check_camera.py --type realsense --options '{"width":640,"height":360,"depth_width":320,"depth_height":240,"fps":30,"sdk_path":"/path/to/build/Release"}'
```
It prints `OK` lines and saves `colour.png` and `depth.png`. Look at both: colours must look natural and the depth must follow the objects.
