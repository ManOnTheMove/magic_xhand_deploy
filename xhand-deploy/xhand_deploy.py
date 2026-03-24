from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from xhand_controller import xhand_control as xh


# =========================
# Constants
# =========================

DEVICE = torch.device("cpu")
XHAND_DOF = 12
OBS_DIM = 96
PROPRIO_HIST_LEN = 30
PROPRIO_DIM = 24

XHAND_TO_POLICY_IDX = [3, 4, 5, 6, 7, 10, 11, 8, 9, 0, 1, 2]
POLICY_TO_XHAND_IDX = [0] * len(XHAND_TO_POLICY_IDX)
for i, idx in enumerate(XHAND_TO_POLICY_IDX):
    POLICY_TO_XHAND_IDX[idx] = i

TASK_INIT_POSE = {
    "screwdriver": np.array(
        [-0.17, 1.2, 0.4, 1.2, 0.4, 0.0, 0.0, 0.0, 0.0, 1.15, 0.6, 0.1],
        dtype=np.double,
    ),
    "nutbolt": np.array(
        [-0.17, 1.1, 0.4, 1.1, 0.4, 0.0, 0.0, 0.0, 0.0, 1.3, 0.6, 0.45],
        dtype=np.double,
    ),
}

AUTO_ACTION_KEYS = [
    "action_raw",
    "actions_raw",
    "action",
    "actions",
    "mu",
    "action_scaled",
    "q_target_next",
    "target_q",
    "target_policy",
]
AUTO_INDEX_KEYS_OBS = ["obs", "obs_buf", "observation", "observations"]
AUTO_INDEX_KEYS_Q = ["q_hand", "hand_q", "joint_pos", "dof_pos", "q_policy"]


def convert_xhand_to_policy_order(vec: np.ndarray | Sequence[float]) -> np.ndarray:
    vec = np.asarray(vec)
    return vec[XHAND_TO_POLICY_IDX]


def convert_policy_to_xhand_order(vec: np.ndarray | Sequence[float]) -> np.ndarray:
    vec = np.asarray(vec)
    return vec[POLICY_TO_XHAND_IDX]


def build_joint_limits(clip_thumb_range: bool = True) -> tuple[np.ndarray, np.ndarray]:
    lower = np.array(
        [-0.1750, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 0.0000, 0.0000, -1.0500, -0.1700],
        dtype=np.double,
    )
    upper = np.array(
        [0.1750, 1.9200, 1.9200, 1.9200, 1.9200, 1.9200,
         1.9200, 1.9200, 1.9200, 1.8300, 1.5700, 1.8300],
        dtype=np.double,
    )
    if clip_thumb_range:
        lower[9] = 0.6
        upper[9] = 1.73
    return lower, upper


def _as_2d(data: np.ndarray, dof: int = XHAND_DOF) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != dof:
            raise ValueError(f"Expected shape ({dof},) for 1D action, got {arr.shape}")
        arr = arr.reshape(1, dof)
    if arr.ndim != 2 or arr.shape[1] < dof:
        raise ValueError(f"Expected action array with shape (T,{dof}) or (T,>= {dof}), got {arr.shape}")
    if arr.shape[1] > dof:
        arr = arr[:, :dof]
    return arr


class ReplaySource:
    """Load Isaac-exported data (.npz) and provide replay actions."""

    def __init__(
        self,
        file_path: str,
        action_key: str = "auto",
        action_kind: str = "auto",
        index_mode: str = "sequential",
        index_key: str = "auto",
        loop: bool = True,
    ):
        self.file_path = file_path
        self.action_key = action_key
        self.action_kind = action_kind
        self.index_mode = index_mode
        self.index_key = index_key
        self.loop = loop

        data_file = Path(file_path)
        if not data_file.exists():
            raise FileNotFoundError(f"Replay file not found: {file_path}")
        if data_file.suffix.lower() != ".npz":
            raise ValueError(f"Replay file must be .npz, got: {data_file.suffix}")

        blob = np.load(str(data_file), allow_pickle=False)
        self.keys = list(blob.keys())

        self.resolved_action_key = self._resolve_key(self.action_key, AUTO_ACTION_KEYS, required=True)
        self.actions = _as_2d(blob[self.resolved_action_key])
        self.length = int(self.actions.shape[0])

        self.resolved_action_kind = self._resolve_action_kind(self.action_kind, self.resolved_action_key)
        self.cursor = 0

        self.index_features = None
        self.resolved_index_key = ""
        if self.index_mode != "sequential":
            defaults = AUTO_INDEX_KEYS_OBS if self.index_mode == "nearest_obs" else AUTO_INDEX_KEYS_Q
            self.resolved_index_key = self._resolve_key(self.index_key, defaults, required=True)
            idx_arr = np.asarray(blob[self.resolved_index_key], dtype=np.float64)
            idx_arr = idx_arr.reshape(idx_arr.shape[0], -1)
            if idx_arr.shape[0] != self.length:
                raise ValueError(
                    f"Index feature length mismatch: {idx_arr.shape[0]} vs actions {self.length} "
                    f"(key={self.resolved_index_key})"
                )
            self.index_features = idx_arr

        print(
            f"[replay] loaded {file_path}, action_key={self.resolved_action_key}, "
            f"action_kind={self.resolved_action_kind}, steps={self.length}, "
            f"index_mode={self.index_mode}, index_key={self.resolved_index_key or '-'}"
        )

    def _resolve_key(self, key: str, defaults: list[str], required: bool = True) -> str:
        if key != "auto":
            if key in self.keys:
                return key
            raise KeyError(f"Replay key '{key}' not found in {self.file_path}. keys={self.keys}")
        for k in defaults:
            if k in self.keys:
                return k
        if required:
            raise KeyError(
                f"No suitable key found in {self.file_path}. tried={defaults}, available={self.keys}"
            )
        return ""

    @staticmethod
    def _resolve_action_kind(action_kind: str, action_key: str) -> str:
        if action_kind != "auto":
            return action_kind
        key = action_key.lower()
        if "target" in key:
            return "target_policy"
        if "scaled" in key:
            return "delta_scaled"
        return "delta_raw"

    def _next_index(self, q_policy: np.ndarray, obs: np.ndarray) -> int:
        if self.index_mode == "sequential":
            idx = self.cursor
            if self.loop:
                self.cursor = (self.cursor + 1) % self.length
            else:
                self.cursor = min(self.cursor + 1, self.length - 1)
            return int(idx)

        if self.index_mode == "nearest_q":
            feature = np.asarray(q_policy, dtype=np.float64).reshape(1, -1)
        elif self.index_mode == "nearest_obs":
            feature = np.asarray(obs, dtype=np.float64).reshape(1, -1)
        else:
            raise ValueError(f"Unsupported replay index mode: {self.index_mode}")

        assert self.index_features is not None
        if feature.shape[1] != self.index_features.shape[1]:
            raise ValueError(
                f"Replay feature dim mismatch in mode={self.index_mode}: "
                f"runtime={feature.shape[1]} dataset={self.index_features.shape[1]} "
                f"(index_key={self.resolved_index_key})"
            )
        d2 = np.sum((self.index_features - feature) ** 2, axis=1)
        return int(np.argmin(d2))

    def get_action(self, q_policy: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, int]:
        idx = self._next_index(q_policy=q_policy, obs=obs)
        return self.actions[idx].copy(), idx


@dataclass
class HandConfig:
    hand_id: int
    task: str
    policy_path: str
    control_mode: str
    action_scale: float
    inference_stride: int
    clip_thumb_range: bool
    point_cloud_dim: int
    command_mode: int
    init_position: float
    replay_file: str
    replay_action_key: str
    replay_action_kind: str
    replay_index_mode: str
    replay_index_key: str
    replay_loop: bool


class BaseHandRunner:
    def __init__(self, cfg: HandConfig):
        self.cfg = cfg
        self.lower_limits, self.upper_limits = build_joint_limits(cfg.clip_thumb_range)
        self.prev_target_policy = TASK_INIT_POSE[cfg.task].copy()
        self.target_policy = self.prev_target_policy.copy()
        self.last_q_xhand: Optional[np.ndarray] = None

        base = torch.tensor(
            np.concatenate([self.prev_target_policy, self.prev_target_policy]),
            dtype=torch.float32,
            device=DEVICE,
        )
        self.proprio_hist_buffer = base.view(1, 1, PROPRIO_DIM).repeat(1, PROPRIO_HIST_LEN, 1)
        self.obs = torch.zeros(1, OBS_DIM, device=DEVICE, dtype=torch.float32)
        self.last_replay_index: int = -1

    def update_proprio_hist(self, q_policy: np.ndarray, target_q: np.ndarray) -> None:
        current_dof = torch.from_numpy(q_policy).float().to(DEVICE)
        target_dof = torch.from_numpy(target_q).float().to(DEVICE)
        current_proprio = torch.cat([current_dof, target_dof], dim=0).unsqueeze(0).unsqueeze(0)
        prev_buf = self.proprio_hist_buffer[:, 1:].clone()
        self.proprio_hist_buffer.copy_(torch.cat([prev_buf, current_proprio], dim=1))

    def apply_task_action_mask(self, action: np.ndarray) -> np.ndarray:
        out = action.copy()
        if self.cfg.task == "screwdriver":
            out[5:7] = 0.0
        else:
            out[5:9] = 0.0
        return out

    def compute_obs_for_index(self) -> np.ndarray:
        return self.obs.detach().cpu().numpy().reshape(-1)

    def pre_step(self, q_xhand: np.ndarray) -> np.ndarray:
        q_policy = convert_xhand_to_policy_order(q_xhand)
        self.last_q_xhand = np.asarray(q_xhand, dtype=np.double)
        return q_policy

    def post_action_update(self, q_policy: np.ndarray, target_q: np.ndarray) -> None:
        self.prev_target_policy = target_q.copy()
        self.target_policy = target_q.copy()
        self.obs = self.proprio_hist_buffer[:, -3:, :].reshape(1, -1).clone()
        self.update_proprio_hist(q_policy, self.prev_target_policy)

    def step(self, q_xhand: np.ndarray, step_idx: int) -> np.ndarray:
        raise NotImplementedError


class HandPolicyRunner(BaseHandRunner):
    """Stateful policy runner for one hand."""

    def __init__(self, cfg: HandConfig):
        super().__init__(cfg)
        self.model = torch.jit.load(cfg.policy_path, map_location=DEVICE)
        self.model.eval()
        print(f"[hand {cfg.hand_id}] control=policy loaded JIT: {cfg.policy_path}")

        self.obs_mean = self.model.running_mean.unsqueeze(0)
        self.obs_var = self.model.running_var.unsqueeze(0)
        self.sa_mean = self.model.sa_mean.unsqueeze(0)
        self.sa_var = self.model.sa_var.unsqueeze(0)

    def infer_action(self) -> np.ndarray:
        with torch.no_grad():
            self.obs = torch.clamp(self.obs, -5.0, 5.0)
            self.obs = F.pad(self.obs, (0, OBS_DIM - self.obs.shape[1]))
            norm_obs = (self.obs - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5)
            norm_obs = torch.clamp(norm_obs, -5.0, 5.0)

            norm_proprio = (self.proprio_hist_buffer - self.sa_mean) / torch.sqrt(self.sa_var + 1e-5)
            norm_proprio = torch.clamp(norm_proprio, -5.0, 5.0)

            point_cloud_info = torch.zeros((1, self.cfg.point_cloud_dim, 3), device=DEVICE)
            input_dict = {
                "obs": norm_obs,
                "proprio_hist": norm_proprio,
                "point_cloud_info": point_cloud_info,
            }

            mu, _, _ = self.model(input_dict)
            mu = torch.clamp(mu, -1.0, 1.0)
            action = mu.cpu().numpy().flatten()
            return self.apply_task_action_mask(action)

    def step(self, q_xhand: np.ndarray, step_idx: int) -> np.ndarray:
        q_policy = self.pre_step(q_xhand)

        if step_idx % self.cfg.inference_stride == 0:
            jit_action = self.infer_action()
            target_q = jit_action * self.cfg.action_scale + self.prev_target_policy
            target_q = np.clip(target_q, self.lower_limits, self.upper_limits)
            self.post_action_update(q_policy, target_q)

        return self.target_policy


class HandReplayRunner(BaseHandRunner):
    """Closed-loop replay runner from Isaac-exported .npz data."""

    def __init__(self, cfg: HandConfig):
        super().__init__(cfg)
        self.replay = ReplaySource(
            file_path=cfg.replay_file,
            action_key=cfg.replay_action_key,
            action_kind=cfg.replay_action_kind,
            index_mode=cfg.replay_index_mode,
            index_key=cfg.replay_index_key,
            loop=cfg.replay_loop,
        )
        print(
            f"[hand {cfg.hand_id}] control=replay file={cfg.replay_file} "
            f"mode={cfg.replay_index_mode}"
        )

    def _action_to_target(self, replay_action: np.ndarray) -> np.ndarray:
        action = replay_action.copy()
        if self.replay.resolved_action_kind in {"delta_raw", "delta_scaled"}:
            action = self.apply_task_action_mask(action)

        if self.replay.resolved_action_kind == "delta_raw":
            target_q = action * self.cfg.action_scale + self.prev_target_policy
        elif self.replay.resolved_action_kind == "delta_scaled":
            target_q = action + self.prev_target_policy
        elif self.replay.resolved_action_kind == "target_policy":
            target_q = action
        else:
            raise ValueError(f"Unsupported replay action kind: {self.replay.resolved_action_kind}")

        target_q = np.clip(target_q, self.lower_limits, self.upper_limits)
        return target_q

    def step(self, q_xhand: np.ndarray, step_idx: int) -> np.ndarray:
        q_policy = self.pre_step(q_xhand)

        if step_idx % self.cfg.inference_stride == 0:
            replay_action, replay_idx = self.replay.get_action(
                q_policy=q_policy,
                obs=self.compute_obs_for_index(),
            )
            target_q = self._action_to_target(replay_action)
            self.last_replay_index = replay_idx
            self.post_action_update(q_policy, target_q)

        return self.target_policy


class MultiXHandController:
    """One xhand device object that controls multiple hand IDs."""

    def __init__(self, hand_cfgs: Dict[int, HandConfig]):
        self._device = xh.XHandControl()
        self._commands: Dict[int, xh.HandCommand_t] = {}

        for hand_id, cfg in hand_cfgs.items():
            command = xh.HandCommand_t()
            for i in range(XHAND_DOF):
                finger_cmd = command.finger_command[i]
                finger_cmd.id = i
                finger_cmd.kp = 100
                finger_cmd.ki = 0
                finger_cmd.kd = 1
                finger_cmd.position = cfg.init_position
                finger_cmd.tor_max = 100
                finger_cmd.mode = cfg.command_mode
            self._commands[hand_id] = command

    def _enumerate_devices(self, protocol: str):
        ports = self._device.enumerate_devices(protocol)
        print(f"=@= xhand devices ({protocol}): {ports}")
        return ports

    def open_device(self, protocol: str, serial_port: Optional[str], baud_rate: int) -> bool:
        print("//================================")
        print("// Open hand device")
        print("//================================")

        rsp = None
        if protocol == "RS485":
            if not serial_port:
                print("RS485 requires --serial-port")
                return False
            rsp = self._device.open_serial(serial_port, int(baud_rate))
            print(f"=@= open RS485 result: {rsp.error_code == 0}")
        elif protocol == "EtherCAT":
            ports = self._enumerate_devices("EtherCAT")
            if not ports:
                print("No EtherCAT adapter found")
                return False
            rsp = self._device.open_ethercat(ports[0])
            print(f"=@= open EtherCAT result: {rsp.error_code == 0}")
        else:
            print(f"Unsupported protocol: {protocol}")
            return False

        if rsp is None or rsp.error_code != 0:
            error_msg = getattr(rsp, "error_message", "Unknown error")
            print(f"=@= open device error: {error_msg}")
            return False
        return True

    def set_target(self, hand_id: int, target_xhand: np.ndarray) -> None:
        cmd = self._commands[hand_id]
        for i in range(XHAND_DOF):
            cmd.finger_command[i].position = float(target_xhand[i])

    def send_command(self, hand_id: int) -> None:
        _ = self._device.send_command(hand_id, self._commands[hand_id])

    def send_all(self, hand_ids: List[int]) -> None:
        for hand_id in hand_ids:
            self.send_command(hand_id)

    def read_joint_positions(self, hand_id: int, force_update: bool = True) -> Optional[np.ndarray]:
        error_struct, state = self._device.read_state(hand_id, force_update)
        if error_struct.error_code != 0:
            print(f"=@= read_state error (hand {hand_id}): {error_struct.error_message}")
            return None
        q = [state.finger_state[i].position for i in range(XHAND_DOF)]
        return np.asarray(q, dtype=np.double)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Deploy xhand in policy mode or Isaac replay mode "
            "(single-hand or bimanual)."
        )
    )
    parser.add_argument("--bimanual", action="store_true", help="Enable two-hand deployment.")
    parser.add_argument("--left-hand-id", type=int, default=0)
    parser.add_argument("--right-hand-id", type=int, default=1)

    parser.add_argument("--left-task", choices=["screwdriver", "nutbolt"], default="screwdriver")
    parser.add_argument("--right-task", choices=["screwdriver", "nutbolt"], default="screwdriver")

    parser.add_argument("--left-control-mode", choices=["policy", "replay"], default="policy")
    parser.add_argument("--right-control-mode", choices=["policy", "replay"], default="policy")

    parser.add_argument("--left-policy", type=str, default="./checkpoints/screwdriver.pt")
    parser.add_argument("--right-policy", type=str, default="")

    parser.add_argument("--left-replay-file", type=str, default="")
    parser.add_argument("--right-replay-file", type=str, default="")
    parser.add_argument("--left-replay-action-key", type=str, default="auto")
    parser.add_argument("--right-replay-action-key", type=str, default="auto")
    parser.add_argument(
        "--left-replay-action-kind",
        choices=["auto", "delta_raw", "delta_scaled", "target_policy"],
        default="auto",
    )
    parser.add_argument(
        "--right-replay-action-kind",
        choices=["auto", "delta_raw", "delta_scaled", "target_policy"],
        default="auto",
    )
    parser.add_argument(
        "--left-replay-index-mode",
        choices=["sequential", "nearest_obs", "nearest_q"],
        default="sequential",
    )
    parser.add_argument(
        "--right-replay-index-mode",
        choices=["sequential", "nearest_obs", "nearest_q"],
        default="sequential",
    )
    parser.add_argument("--left-replay-index-key", type=str, default="auto")
    parser.add_argument("--right-replay-index-key", type=str, default="auto")

    parser.add_argument("--no-replay-loop", dest="replay_loop", action="store_false")
    parser.set_defaults(replay_loop=True)

    parser.add_argument("--protocol", choices=["EtherCAT", "RS485"], default="EtherCAT")
    parser.add_argument("--serial-port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=115200)

    parser.add_argument("--action-scale", type=float, default=0.04167)
    parser.add_argument("--inference-stride", type=int, default=10)
    parser.add_argument("--loop-dt", type=float, default=0.005)
    parser.add_argument("--point-cloud-dim", type=int, default=100)
    parser.add_argument("--init-hold-sec", type=float, default=1.0)
    parser.add_argument("--command-mode", type=int, default=3)
    parser.add_argument("--init-position", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=-1, help="Run forever if < 0.")

    parser.add_argument("--clip-thumb-range", dest="clip_thumb_range", action="store_true")
    parser.add_argument("--no-clip-thumb-range", dest="clip_thumb_range", action="store_false")
    parser.set_defaults(clip_thumb_range=True)

    return parser.parse_args()


def _build_single_hand_cfg(
    hand_id: int,
    task: str,
    control_mode: str,
    policy_path: str,
    replay_file: str,
    replay_action_key: str,
    replay_action_kind: str,
    replay_index_mode: str,
    replay_index_key: str,
    args: argparse.Namespace,
) -> HandConfig:
    if control_mode == "replay" and not replay_file:
        raise ValueError(f"Hand {hand_id}: replay mode requires replay file.")

    return HandConfig(
        hand_id=hand_id,
        task=task,
        policy_path=policy_path,
        control_mode=control_mode,
        action_scale=args.action_scale,
        inference_stride=args.inference_stride,
        clip_thumb_range=args.clip_thumb_range,
        point_cloud_dim=args.point_cloud_dim,
        command_mode=args.command_mode,
        init_position=args.init_position,
        replay_file=replay_file,
        replay_action_key=replay_action_key,
        replay_action_kind=replay_action_kind,
        replay_index_mode=replay_index_mode,
        replay_index_key=replay_index_key,
        replay_loop=args.replay_loop,
    )


def build_hand_configs(args: argparse.Namespace) -> Dict[int, HandConfig]:
    if args.bimanual and args.left_hand_id == args.right_hand_id:
        raise ValueError("left-hand-id and right-hand-id must be different in bimanual mode.")

    configs: Dict[int, HandConfig] = {}
    configs[args.left_hand_id] = _build_single_hand_cfg(
        hand_id=args.left_hand_id,
        task=args.left_task,
        control_mode=args.left_control_mode,
        policy_path=args.left_policy,
        replay_file=args.left_replay_file,
        replay_action_key=args.left_replay_action_key,
        replay_action_kind=args.left_replay_action_kind,
        replay_index_mode=args.left_replay_index_mode,
        replay_index_key=args.left_replay_index_key,
        args=args,
    )

    if args.bimanual:
        right_policy = args.right_policy if args.right_policy else args.left_policy
        right_replay_file = args.right_replay_file if args.right_replay_file else args.left_replay_file
        configs[args.right_hand_id] = _build_single_hand_cfg(
            hand_id=args.right_hand_id,
            task=args.right_task,
            control_mode=args.right_control_mode,
            policy_path=right_policy,
            replay_file=right_replay_file,
            replay_action_key=args.right_replay_action_key,
            replay_action_kind=args.right_replay_action_kind,
            replay_index_mode=args.right_replay_index_mode,
            replay_index_key=args.right_replay_index_key,
            args=args,
        )

    return configs


def build_runner(cfg: HandConfig) -> BaseHandRunner:
    if cfg.control_mode == "policy":
        return HandPolicyRunner(cfg)
    if cfg.control_mode == "replay":
        return HandReplayRunner(cfg)
    raise ValueError(f"Unsupported control mode: {cfg.control_mode}")


def main() -> None:
    args = parse_args()

    try:
        hand_cfgs = build_hand_configs(args)
    except ValueError as exc:
        print(f"Config error: {exc}")
        sys.exit(2)

    hand_ids = list(hand_cfgs.keys())
    runners: Dict[int, BaseHandRunner] = {}
    try:
        for hand_id in hand_ids:
            runners[hand_id] = build_runner(hand_cfgs[hand_id])
    except Exception as exc:
        print(f"Runner init error: {exc}")
        sys.exit(2)

    controller = MultiXHandController(hand_cfgs)
    if not controller.open_device(args.protocol, args.serial_port, args.baud_rate):
        sys.exit(1)

    # Move hands to task-specific initial posture.
    for hand_id in hand_ids:
        init_target = convert_policy_to_xhand_order(runners[hand_id].target_policy)
        controller.set_target(hand_id, init_target)
    controller.send_all(hand_ids)
    time.sleep(args.init_hold_sec)

    step = 0
    mode_info = {hid: hand_cfgs[hid].control_mode for hid in hand_ids}
    print(f"Start deployment. active_hands={hand_ids}, bimanual={args.bimanual}, modes={mode_info}")
    try:
        while True:
            for hand_id in hand_ids:
                q_xhand = controller.read_joint_positions(hand_id, force_update=True)
                if q_xhand is None:
                    if runners[hand_id].last_q_xhand is None:
                        continue
                    q_xhand = runners[hand_id].last_q_xhand

                target_policy = runners[hand_id].step(q_xhand, step)
                target_xhand = convert_policy_to_xhand_order(target_policy)
                controller.set_target(hand_id, target_xhand)

            controller.send_all(hand_ids)
            if step % 200 == 0:
                for hand_id in hand_ids:
                    tp = runners[hand_id].target_policy
                    msg = (
                        f"[step {step}] hand={hand_id} mode={hand_cfgs[hand_id].control_mode} "
                        f"task={hand_cfgs[hand_id].task} target_mean={tp.mean():.4f}"
                    )
                    if isinstance(runners[hand_id], HandReplayRunner):
                        msg += f" replay_idx={runners[hand_id].last_replay_index}"
                    print(msg)

            time.sleep(args.loop_dt)
            step += 1
            if args.max_steps > 0 and step >= args.max_steps:
                break
    except KeyboardInterrupt:
        print("Interrupted by user.")


if __name__ == "__main__":
    main()

