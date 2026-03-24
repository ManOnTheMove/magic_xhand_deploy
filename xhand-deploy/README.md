# XHandControl Python SDK Usage (For Python 3.10 and 3.12)

## Official Document for XHand
https://di6kz6gamrw.feishu.cn/drive/folder/WGyhflqb1lRu9ddtc0scjDhwngg

## Install Dependencies
The XHandControl Python SDK is a software development kit for communication with the XHand robotic hand, allowing control of the hand's joints and reading sensor data.

## Installation 
```bash
sudo apt update && sudo apt install -y \
    cmake \
    g++ \
    libcurl4-openssl-dev \
    libssl-dev \
    nlohmann-json3-dev
```

## Run
### Hardware Serial Port Permission Settings
Before using serial communication, you need to set the serial port permissions, otherwise, you may encounter an error when trying to open it:
```bash
# The serial port ID should be modified based on the actual situation
sudo chmod 666 /dev/ttyUSB0
```

### [Recommended] Execute within a conda environment
```bash
# ❗❗Note: Due to EtherCAT communication requirements, the Python interpreter permissions in the conda environment need to be set.
# ❗❗Note: This setting grants the Python process in the current conda environment access to raw network sockets.

# Create a conda environment (optional)
conda create -n xhand python=3.10.12 -y

# Activate the conda environment
conda activate xhand

# Install xhand_controller
# Enter the xhand_control_sdk_py/ directory.
pip install -r requirements.txt
pip install wheels/xhand_controller-*-cp310-cp310-*.whl

# Set permissions for the conda interpreter
sudo setcap cap_net_raw+ep $(readlink -f $(which python3))
```

### Run in the native environment (requires Python 3.10 system installation; Ubuntu 24 LTS ships with Python 3.12 by default)
```bash
# Enter the xhand_control_sdk_py/ directory.
pip install --user -r requirements.txt

# ❗❗Note: Please make sure to check your Python 3 version before installation
python3 --version

# ❗❗Note: Choose one of the following options based on your local Python environment: 
# ❗❗Note: Option 1: If your local Python environment is Python 3.10, use the following command
pip install --user wheels/xhand_controller-*-cp310-cp310-*.whl

# ❗❗Note: Option 2: If your local Python environment is Python 3.12, use the following command
pip install --user wheels/xhand_controller-*-cp312-cp312-*.whl

# Add library path
echo "$(python3 -c 'import os, sys; from importlib import util; spec = util.find_spec("xhand_controller"); print(os.path.dirname(spec.origin) if spec else "")')" | sudo tee /etc/ld.so.conf.d/xhand.conf
sudo ldconfig
```

### Deploy RL policy on xhand hardware (single hand)
```bash
python3 xhand_deploy.py \
  --left-hand-id 0 \
  --left-policy ./checkpoints/screwdriver.pt \
  --left-task screwdriver
```

### Deploy RL policy on xhand hardware (bimanual)
The deployment script now supports two hands in one process.  
By default, the left hand uses `--left-hand-id` and the right hand uses `--right-hand-id`.

```bash
python3 xhand_deploy.py \
  --bimanual \
  --left-hand-id 0 \
  --right-hand-id 1 \
  --left-policy ./checkpoints/screwdriver.pt \
  --right-policy ./checkpoints/nut_bolt.pt \
  --left-task screwdriver \
  --right-task nutbolt
```

If `--right-policy` is omitted in bimanual mode, it reuses `--left-policy`.

### Common optional flags
```bash
--protocol EtherCAT            # or RS485
--serial-port /dev/ttyUSB0     # RS485 only
--baud-rate 115200             # RS485 only
--action-scale 0.04167
--inference-stride 10
--loop-dt 0.005
--max-steps 2000               # <0 means run forever
```

### Isaac data closed-loop replay (single hand)
The same deploy script supports replaying Isaac-exported `.npz` data on hardware in a closed loop.

```bash
python3 xhand_deploy.py \
  --left-control-mode replay \
  --left-replay-file ./replay/left_hand_rollout.npz \
  --left-replay-action-key action_raw \
  --left-replay-action-kind delta_raw \
  --left-replay-index-mode nearest_obs \
  --left-task screwdriver
```

### Isaac data closed-loop replay (bimanual)
```bash
python3 xhand_deploy.py \
  --bimanual \
  --left-control-mode replay \
  --right-control-mode replay \
  --left-replay-file ./replay/left_hand_rollout.npz \
  --right-replay-file ./replay/right_hand_rollout.npz \
  --left-replay-action-key action_raw \
  --right-replay-action-key action_raw \
  --left-replay-action-kind delta_raw \
  --right-replay-action-kind delta_raw \
  --left-replay-index-mode nearest_obs \
  --right-replay-index-mode nearest_obs \
  --left-task screwdriver \
  --right-task nutbolt
```

### Replay file format (.npz)
Required:
- action data key (auto-detected if not set): one of
  - `action_raw` / `actions_raw` / `action` / `actions` / `mu` (delta in [-1,1])
  - `action_scaled` (already scaled delta)
  - `q_target_next` / `target_q` / `target_policy` (absolute target position in policy order)

Optional for closed-loop indexing:
- `obs` (for `--*-replay-index-mode nearest_obs`)
- `q_hand` (for `--*-replay-index-mode nearest_q`)

Shape expectation:
- action array: `(T, 12)` (or `(T, >=12)`, script uses first 12 dims)
- index array:
  - `obs`: `(T, 96)` (or flattenable to same runtime feature dim)
  - `q_hand`: `(T, 12)`

Replay options:
- `--*-replay-index-mode sequential|nearest_obs|nearest_q`
- `--*-replay-action-kind auto|delta_raw|delta_scaled|target_policy`
- `--no-replay-loop` to stop at the final replay frame instead of looping

## Fingure Joint Mode
- In the **FingerCommand_t** class, the **mode** parameter is used to control the mode of finger joints.
- The modes of finger joints and the meanings of the parameters are shown in the table below:

| Name   | Value   | Notes        |
|--------|:--------:|-------------|
| Passive Mode  | 0    |    |
| POSIPosition Control ModeTION  | 3    |    |
| Force Control Mode  | 5    |    |
