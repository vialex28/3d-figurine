# 3D Figurine

Turn photos into a **3D-printable bust or full-body figurine**. Start with a front-facing portrait. Add left and right profiles for more views of the head, and a full-body photo to include the body. Rotate the result in your browser and download a **3MF** file for your slicer.

**Start with v2** · [Windows](#windows) · [Linux](#linux) · [macOS](#macos) · [Build](#build) · [Your first figurine](#first) · [Troubleshooting](#help)

> This is an experimental project. The model estimates surfaces hidden from the camera. Likeness and fine detail vary with the photos and generation settings. Check the sliced layers before printing. The sports jersey example is specific to one pose.

## Platform support

| Platform | How to run it | Test status |
| --- | --- | --- |
| Windows x64 with NVIDIA | Docker Desktop with Linux containers on WSL 2 | Tested on an RTX 4060 Laptop GPU with 8 GB of VRAM |
| Linux x86-64 with NVIDIA | Docker Engine, Compose v2 and NVIDIA Container Toolkit | Ubuntu instructions provided. A standalone Linux host has not been tested. |
| macOS on Intel or Apple Silicon | Browser and SSH tunnel to an NVIDIA host | No local CUDA generation. The Mac tunnel has not been tested. |

### Generation host requirements

| Resource | Guidance |
| --- | --- |
| GPU | Use an NVIDIA driver compatible with CUDA 12.4. Plan for 8 GB of VRAM for single-color portraits. In one test, PyTorch allocated about 6.5 GiB during shape generation alone. Texture generation may need more. |
| CPU and RAM | Start with 4 CPU cores and 16 GB of system RAM. With 32 GB, you can allocate 12–16 GB to Docker. System RAM and GPU memory are separate. |
| Storage | Allow at least 80 GB of free SSD space for images, build cache, weights and jobs. The tested Docker image occupied about 13.5 GB. Keep extra space for repeated runs. |
| Software | Install Git, Docker with `docker compose`, and a WebGL-capable browser. Docker handles Python, PyTorch and the CUDA build tools. Install the NVIDIA driver on the host. |
| Network | The build and initial runs download files from Docker Hub, GitHub, PyPI, Hugging Face and MediaPipe model storage. The browser loads Three.js from jsDelivr for the 3D viewer. |

The [Dockerfile](Dockerfile) pins PyTorch 2.5.1 and CUDA 12.4. It builds the texture rasterizer for NVIDIA compute capability **8.9**. If your GPU uses a different architecture, test single-color generation first. For color output, you may need to set `TORCH_CUDA_ARCH_LIST` to your [GPU’s compute capability](https://developer.nvidia.com/cuda-gpus) and rebuild. Newer GPUs may also require newer PyTorch and CUDA versions. This pipeline does not support CPU-only generation, AMD GPUs or Apple Metal.

<a id="windows"></a>
## 1A. Set up Windows

1. Install [Git for Windows](https://git-scm.com/download/win), update your [NVIDIA driver](https://www.nvidia.com/en-us/drivers/) and make sure hardware virtualization is enabled.
2. If WSL is missing, open PowerShell as administrator, run `wsl --install` and restart when prompted. Run `wsl --update` and `wsl --status`. See [Microsoft’s WSL guide](https://learn.microsoft.com/windows/wsl/install).
3. Install and start [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/). Select Linux containers and enable **Settings → General → Use the WSL 2 based engine**. See [Docker’s GPU requirements](https://docs.docker.com/desktop/features/gpu/).
4. Run these checks in a regular PowerShell window. If Docker cannot connect to the engine, wait for Docker Desktop to finish starting.

```powershell
nvidia-smi
git --version
docker version
docker compose version
```

Continue to [build v2](#build). You can use PowerShell throughout without installing Python on Windows.

<a id="linux"></a>
## 1B. Set up Linux

These steps assume Ubuntu x86-64 with a system-wide Docker Engine. For rootless Docker, use the rootless configuration in NVIDIA’s guide.

1. Install the NVIDIA driver and run `nvidia-smi`. Confirm that it lists your GPU.
2. Install Git with `sudo apt update && sudo apt install -y git`. Follow [Docker’s Ubuntu guide](https://docs.docker.com/engine/install/ubuntu/) to add the official apt repository and install Docker Engine with the Buildx and Compose plugins.
3. Follow [NVIDIA’s installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) to add the NVIDIA repository and install `nvidia-container-toolkit`. Configure the runtime below. Restarting Docker may interrupt other containers.

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker version
docker compose version
```

If your account cannot access Docker, prefix the `docker` commands with `sudo`. Files in mounted directories may belong to root. Continue to [build v2](#build).

<a id="macos"></a>
## 1C. Connect from macOS

The generator calls CUDA directly. Docker Desktop on macOS cannot provide the NVIDIA GPU it needs. You can use a Mac to control a second computer that has a compatible GPU.

1. On the GPU host, follow the Windows or Linux instructions and complete steps 2 and 3 below. Confirm that the app opens on port 8012 and that the host accepts SSH connections.
2. Open Terminal on your Mac. Replace `user@gpu-host` with your username and the address of the GPU host.

```bash
ssh -N -L 127.0.0.1:8012:127.0.0.1:8012 user@gpu-host
```

3. Leave Terminal open. On your Mac, visit [127.0.0.1:8012](http://127.0.0.1:8012) and [upload your photos](#first). The GPU host stores and processes them. You can download the finished 3MF to your Mac.
4. Press Ctrl+C in Terminal to close the tunnel. The app keeps running on the host. If the local port is busy, change the first `8012` to `8013` and use that port in your browser.

<a id="build"></a>
## 2. Clone and build v2

Run these commands on the NVIDIA host in PowerShell or Bash. **Stay in the `v2` directory** for the remaining commands. The repository root contains a separate Compose file for the older v1 application.

```bash
git clone https://github.com/vialex28/3d-figurine.git
cd 3d-figurine/v2
docker compose -p figurinev2 config --quiet
docker compose -p figurinev2 build portrait
```

The first build downloads large base images and compiles a CUDA extension. The image retains the tag `figurine3d:v1` for compatibility. The `portrait` service mounts the current code from `v2/app` into `/app`.

Check GPU access **inside the container** before uploading photos.

```bash
docker compose -p figurinev2 run --rm --no-deps portrait python -c "import torch, mediapipe, pymeshlab; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
```

You should see your GPU’s name. If the check fails, see [Troubleshooting](#help).

### Download and verify all v2 models

From `v2`, run this command once after building the image. Review the [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) and [3DDFA V2](https://github.com/cleardusk/3DDFA_V2) terms before downloading.

```bash
docker compose -p figurinev2 run --rm --no-deps portrait python weights.py
```

Allow about **34 GB for weights** in addition to the Docker build. The [loader](v2/app/weights.py) checks SHA-256 digests, reuses verified files and downloads missing files. It covers single-view, multiview and turbo geometry, FlashVDM, Paint, Delight, MediaPipe, ISNet and 3DDFA. The [lock file](v2/app/weights.lock.json) records exact revisions and checksums. The [3DDFA converter](v2/app/setup_face.py) also pins its source files.

To audit an existing installation without fetching missing files, run the following command. It reads every model in full, which can take several minutes on Windows.

```bash
docker compose -p figurinev2 run --rm --no-deps portrait python weights.py --check
```

If a digest differs, move the reported file to a backup location, then run the download command again. For 3DDFA, back up both `models/tddfa/face.npz` and `models/tddfa/mb.onnx` together. Keep each pair from the same installation.

You can skip the full download for a small first test. The app fetches the models needed for each job on demand. Facial refinement with 3DDFA remains optional and requires the full setup command or the [converter](v2/app/setup_face.py). The browser viewer still needs access to jsDelivr.

## 3. Start the app

```bash
docker compose -p figurinev2 up -d portrait
docker compose -p figurinev2 ps
docker compose -p figurinev2 exec -T portrait python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/api/jobs').status)"
```

The last command should print `200`. If the connection fails during startup, wait a few seconds and retry that command. Open **[http://127.0.0.1:8012](http://127.0.0.1:8012)** or explore the [interactive API docs](http://127.0.0.1:8012/docs).

<a id="first"></a>
## 4. Make your first figurine

The web interface is in Russian. The labels below match the controls you’ll see.

1. **Try a bust first.** Upload a clear front-facing portrait, select one color and Portrait 512 (**Портрет 512**), then click **Сделать модель** (Create model). The first run verifies the required weights and downloads any missing ones.
2. **For a full-body figurine**, start a new job and add a photo showing the entire person from head to soles. Keep the arms slightly away from the torso and leave space between the legs. Check the mirror selfie option if applicable.
3. **For side views**, photograph both profiles at about 90° in even light. Remove headphones and stand at least a meter from the camera to avoid wide-angle distortion. Check for warnings about skipped views. If the app accepts only one profile, it mirrors that view for the opposite side.
4. Start with 150 mm, one color and a base. The default head scale of 112% applies to an estimate from each photo. If the head looks too large, lower the percentage and click **Пересчитать** (Recalculate) to reuse the existing geometry. For color textures, select multiple colors when creating a new job.
5. Once the job finishes, inspect the face, neck, fingers and base from several angles. Click **Скачать 3MF** (Download 3MF). Check dimensions, overhangs, supports and fine details in your slicer’s layer preview. The base affects total height. A 150 mm setting produced a 151.6 mm model in one test.

Jobs run sequentially on one GPU. See the [v2 guide](v2/README.md) for pipeline stages, mesh checks and experimental settings.

### Choose a preset

Use **Пресет** at the top of the form. The standard option keeps the default pipeline. Choosing a preset fills in its settings. You can then adjust the visible fields before submitting.

| Preset | Intended input | What it changes |
| --- | --- | --- |
| [scale112](v2/app/presets/scale112.json) · Анфас | Front portrait, optionally a full-body photo | Single-view head, beard and ear detail, 112% head scale and slightly narrower shoulders |
| [true20](v2/app/presets/true20.json) · Портрет | Front portrait, two profiles and full-body photo | Multiview head, facial refinement, beard detail and a calibrated head-to-body ratio |
| [jersey20](v2/app/presets/jersey20.json) · Спортивная форма №9 | Same views as true20, with a full-body photo required | Adds raised jersey numbers, seams, watch and shoe details to the true20 settings |

For the two multiview presets, the nose should point left in profile 1 and right in profile 2. Adjust the direction field if needed. These presets come from one bearded subject. **The jersey relief uses fixed coordinates** and may miss the clothing on another pose. Start with true20 for a new subject. The presets reproduce settings, not the original subject or a guaranteed likeness.

## Files and privacy

Paths are relative to the repository root. Each job has a separate directory.

| Path | Contents |
| --- | --- |
| `models/` | Model weights shared by v1 and v2 |
| `v2/data/jobs/<id>/input/` | Uploaded photos |
| `v2/data/jobs/<id>/params.json` | Generation settings |
| `v2/data/jobs/<id>/logs/` | Logs for each stage |
| `v2/data/jobs/<id>/figure/figure.ply` | Assembled mesh before export |
| `v2/data/jobs/<id>/out/figure.3mf` | Model in millimeters for your slicer |
| `v2/data/jobs/<id>/out/preview.glb` | Browser preview |

The GPU host retains photos and results after shutdown. **The app has no built-in authentication.** Keep it bound to `127.0.0.1` and avoid exposing the port to the internet. Git ignores weights and user data. Back up any results you want to keep before deleting a job.

## Manage the service from `v2`

| Action | Command |
| --- | --- |
| Follow server logs | `docker compose -p figurinev2 logs -f --tail 60 portrait` |
| Stop and keep files | `docker compose -p figurinev2 down` |
| Start again | `docker compose -p figurinev2 up -d portrait` |
| Update once the queue is empty | `git pull --ff-only` followed by `docker compose -p figurinev2 up -d --build portrait` |

<a id="help"></a>
## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `could not select device driver` or `CUDA unavailable` | Run `nvidia-smi` and repeat the GPU check in step 2. On Windows, check WSL 2 and Linux containers. On Linux, check NVIDIA Container Toolkit configuration. |
| `CUDA out of memory` | Close other apps using VRAM and try one color. If decoding fails, lower `NUM_CHUNKS` to 3000. The weights still require the same amount of memory. |
| Container exits with code 137 | Check available RAM, WSL 2 or Docker limits, kernel logs and disk space. |
| Weight downloads fail | Check access to Hugging Face and GitHub, free disk space and write permissions for `models/`. Open the failed stage’s log in the job history. |
| Blank 3D viewer | Check WebGL and access to `cdn.jsdelivr.net`. You can still check job status at `/api/jobs`. |
| Port 8012 is busy | Change `FIGURINE_PORT` and recreate the service. |
| Empty history after cloning | A fresh clone contains no photos, jobs or generated results. |

To change the port or decoding chunk size, create `v2/.env` with either or both lines below.

```dotenv
FIGURINE_PORT=8013
NUM_CHUNKS=3000
```

Wait for active jobs to finish, then run `docker compose -p figurinev2 up -d --force-recreate portrait`. If you changed the port, use the new address in your browser.

## Components

[Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) and [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) generate the geometry. MediaPipe detects landmarks, rembg removes backgrounds, and trimesh, Manifold and MeshLab process meshes. FastAPI serves the web app and Three.js renders the preview. Third-party components and models have their own terms of use. The repository excludes model weights.
