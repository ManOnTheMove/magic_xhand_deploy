# Magic XHand Deploy (Bimanual Ready)

This repository contains all files needed for XHand real-hardware deployment, including:
- Deployment runtime (`xhand-deploy/`)
- Left-hand URDF + meshes (`assets/xhand_left/`)
- Mirrored right-hand URDF + meshes (`assets/xhand_right/`)
- Right-hand asset generation script (`scripts/generate_xhand_right_assets.py`)
- Isaac exported data closed-loop replay support in deploy runtime

## 1. Directory Layout

```text
magic_xhand_deploy/
├── README.md
├── xhand-deploy/
│   ├── xhand_deploy.py
│   ├── checkpoints/
│   ├── wheels/
│   └── requirements.txt
├── assets/
│   ├── xhand_left/
│   └── xhand_right/
└── scripts/
    └── generate_xhand_right_assets.py
```

## 2. Runtime Requirements

Target runtime is Linux x86_64 (for provided wheel files):
- `xhand_controller-*-linux_x86_64.whl`
- Python 3.10 or 3.12
- EtherCAT or RS485 connection to XHand hardware

Install system dependencies:

```bash
sudo apt update && sudo apt install -y \
  cmake g++ libcurl4-openssl-dev libssl-dev nlohmann-json3-dev
```

Create environment and install Python dependencies:

```bash
cd xhand-deploy
conda create -n xhand python=3.10 -y
conda activate xhand
pip install -r requirements.txt
pip install wheels/xhand_controller-*-cp310-cp310-*.whl
```

If using EtherCAT in conda env:

```bash
sudo setcap cap_net_raw+ep $(readlink -f $(which python3))
```

## 3. Single-Hand Real Deployment

Example: deploy right hand only (hand_id=1):

```bash
cd xhand-deploy
python3 xhand_deploy.py \
  --left-hand-id 1 \
  --left-policy ./checkpoints/nut_bolt.pt \
  --left-task nutbolt
```

Example: deploy left hand only (hand_id=0):

```bash
cd xhand-deploy
python3 xhand_deploy.py \
  --left-hand-id 0 \
  --left-policy ./checkpoints/screwdriver.pt \
  --left-task screwdriver
```

## 4. Bimanual Real Deployment

Run both hands in one process:

```bash
cd xhand-deploy
python3 xhand_deploy.py \
  --bimanual \
  --left-hand-id 0 \
  --right-hand-id 1 \
  --left-policy ./checkpoints/screwdriver.pt \
  --right-policy ./checkpoints/nut_bolt.pt \
  --left-task screwdriver \
  --right-task nutbolt
```

If `--right-policy` is omitted in bimanual mode, the script reuses `--left-policy`.

## 5. Common Flags

```bash
--protocol EtherCAT            # or RS485
--serial-port /dev/ttyUSB0     # RS485 only
--baud-rate 115200             # RS485 only
--action-scale 0.04167
--inference-stride 10
--loop-dt 0.005
--max-steps 2000               # <0 means run forever
```

## 6. URDF / Mesh Assets

- Left-hand URDF:
  - `assets/xhand_left/urdf/xhand_left.urdf`
- Right-hand URDF:
  - `assets/xhand_right/urdf/xhand_right.urdf`

Regenerate right-hand mirrored assets:

```bash
python3 scripts/generate_xhand_right_assets.py
```

## 7. Pre-Run Checklist (Hardware)

1. Confirm hand IDs (`0` / `1`) match physical devices.
2. Confirm communication protocol (EtherCAT/RS485).
3. Verify policy checkpoint path and task type are consistent.
4. Start with small runtime (`--max-steps 200`) for safety checks.
5. Keep emergency stop available during first motion tests.

## 8. Notes

- This deployment script supports bimanual runtime by running two single-hand policies concurrently.
- For a true joint 24-DoF bimanual policy, training/inference models must be upgraded accordingly.
