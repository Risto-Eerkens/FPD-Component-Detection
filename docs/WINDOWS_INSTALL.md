# Windows

Installation steps: see the main [README](../README.md#install-on-windows). `winget` needs `--source winget` on some PCs. If `import torch` fails with a DLL error, install the Visual C++ runtime: `winget install -e --id Microsoft.VCRedist.2015+.x64`.

## Tested
- 2026-11-17, Windows 11, Ryzen 5 5600H, CPU only: installation without administrator rights, 2D and 2D+depth detection through the API.
- 2026-12-01, Windows 11, Ryzen 7 5700X, RTX 4070: installation of the server with CUDA PyTorch; installation from the README steps in a new environment (PyTorch CPU); all automated tests (those that need photos or weights are skipped); the central server starts with HTTPS (certificate made in Python) and answers the sign-in page, without model weights.

## Not tested
- A station connected to the central server, real training, the operator window on screen, the `.bat` files, the camera (Intel RealSense).

## Limitations
- Installing SAM in CVAT from the site works only on Linux.
- File permissions of password hashes, tokens and the TLS key are not restricted by the program: install under your user folder.
