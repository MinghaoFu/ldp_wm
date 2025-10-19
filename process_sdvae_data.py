import hydra
import h5py
import pickle
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
import wandb
from PIL import Image

from omegaconf import OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
PKG_DIR = ROOT_DIR / "latent_diffusion_planning"
if PKG_DIR.exists() and str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))
WM_ROOT = ROOT_DIR / "wm"
if WM_ROOT.exists() and str(WM_ROOT) not in sys.path:
    sys.path.append(str(WM_ROOT))

from load_wm import load_world_model
from latent_diffusion_planning.utils.py_utils import save_image, save_video


def _flatten_latents(latents: np.ndarray) -> np.ndarray:
    if latents.ndim <= 2:
        return latents.astype(np.float32)
    return latents.reshape(latents.shape[0], -1).astype(np.float32)


class Workspace:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")

        self.cfg = cfg
        self.seed = cfg.seed

        if not hasattr(cfg, "wm") or cfg.wm.ckpt_dir is None:
            raise ValueError("Please specify wm.ckpt_dir=<world_model_run_dir>")
        wm_epoch = getattr(cfg.wm, "epoch", "latest")
        self.wm_bundle = load_world_model(cfg.wm.ckpt_dir, epoch=wm_epoch)

        self.data = hydra.utils.instantiate(cfg.data)

        proprio_path = getattr(cfg, "proprio_path", None)
        if proprio_path is not None:
            # Load padded proprios [N, max_T, D] and per-episode true lengths
            self.proprios = torch.load(proprio_path).cpu().numpy()
            try:
                seq_len_path = Path(proprio_path).parent / "seq_lengths.pkl"
                with open(seq_len_path, "rb") as f:
                    self.seq_lengths = pickle.load(f)
            except Exception as e:
                raise FileNotFoundError(
                    f"Expected seq_lengths.pkl next to {proprio_path} for precise per-episode lengths"
                ) from e
        else:
            self.proprios = None
            self.seq_lengths = None

        self.reconstruct_enabled = bool(getattr(cfg, "reconstruct_visual", False))
        self.reconstruct_max_episodes = int(getattr(cfg, "reconstruct_max_episodes", 4))
        self.reconstruct_frames = list(getattr(cfg, "reconstruct_frames", [0]))
        self.reconstruct_save_video = bool(getattr(cfg, "reconstruct_save_video", False))
        recon_dir_cfg = getattr(cfg, "reconstruct_dir", "reconstructions")
        self.reconstruct_dir = Path(recon_dir_cfg)
        if not self.reconstruct_dir.is_absolute():
            self.reconstruct_dir = self.work_dir / self.reconstruct_dir
        if self.reconstruct_enabled:
            self.reconstruct_dir.mkdir(parents=True, exist_ok=True)

    def run(self):
        if "rm" in self.cfg.data.name:
            self.run_rm()
        elif "aloha" in self.cfg.data.name:
            self.run_aloha()

    def _encode(self, visual: np.ndarray, proprio: np.ndarray | None = None) -> np.ndarray:
        obs_dict = {"visual": visual}
        if proprio is not None:
            obs_dict["proprio"] = proprio
        latents = self.wm_bundle.encode_obs_projected(obs_dict, return_numpy=True)[0]
        return latents

    def _save_reconstruction(self, ep_name: str, rgb_key: str, visual_traj: np.ndarray, latents: np.ndarray):
        recon_dir = self.reconstruct_dir / ep_name
        recon_dir.mkdir(parents=True, exist_ok=True)

        device = self.wm_bundle.device
        latents_tensor = torch.tensor(latents, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            recon_obs, _ = self.wm_bundle.model.decode_obs({"projected": latents_tensor})
        recon = recon_obs["visual"].detach().cpu().numpy()[0]
        recon = np.transpose(recon, (0, 2, 3, 1))  # (T, H, W, C)
        recon = (recon + 1.0) / 2.0
        recon = np.clip(recon, 0.0, 1.0)

        original = visual_traj.astype(np.float32)
        if original.max() > 1.0:
            original = original / 255.0

        T = min(original.shape[0], recon.shape[0])
        if T == 0:
            return
        original = original[:T]
        recon = recon[:T]

        target_h, target_w = recon.shape[1:3]
        if original.shape[1] != target_h or original.shape[2] != target_w:
            resized_frames = []
            for frame in original:
                frame_uint8 = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
                resized = Image.fromarray(frame_uint8).resize((target_w, target_h), Image.BILINEAR)
                resized_frames.append(np.asarray(resized, dtype=np.float32) / 255.0)
            original = np.stack(resized_frames, axis=0)

        resolved_frames = []
        for frame_idx in self.reconstruct_frames:
            idx = frame_idx if frame_idx >= 0 else T + frame_idx
            if 0 <= idx < T:
                resolved_frames.append(idx)
        if not resolved_frames:
            resolved_frames = [0]

        for frame_idx in resolved_frames:
            side_by_side = np.concatenate([original[frame_idx], recon[frame_idx]], axis=1)
            save_image(side_by_side, recon_dir / f"{rgb_key}_frame{frame_idx:03d}.png")

        if self.reconstruct_save_video:
            comparison = np.concatenate([original, recon], axis=2)
            save_video(comparison, recon_dir / f"{rgb_key}.mp4", fps=10)

    def run_rm(self):
        dataset_path = self.work_dir / "latent.hdf5"
        with h5py.File(dataset_path, "w") as writer:
            data_grp = writer.create_group("data")

            dataset = self.data.train_dataset
            meta = OmegaConf.to_container(self.data.meta, resolve=True)
            lowdim_keys = [k for k in meta["lowdim_obs"] if not k.startswith("latent")]

            min_z = np.inf
            max_z = -np.inf

            for idx, ep in enumerate(dataset.demos):
                obs_group = dataset.hdf5_file[f"data/{ep}"]
                visual_traj = {
                    key: obs_group["obs"][key][()].astype(np.float32)
                    for key in meta["rgb_obs"]
                }
                next_visual = {
                    key: obs_group["next_obs"][key][-1].astype(np.float32)
                    for key in meta["rgb_obs"]
                }
                # Determine common length between visual and proprio before appending next frame
                base_key = next(iter(visual_traj.keys()))
                T_vis = visual_traj[base_key].shape[0]

                if self.proprios is not None:
                    # Crop to true episode length from convert_full
                    T_prop_true = int(self.seq_lengths[idx])
                    proprio = self.proprios[idx][:T_prop_true]
                else:
                    proprio = None
                    if lowdim_keys:
                        proprio_parts = []
                        for key in lowdim_keys:
                            arr = obs_group["obs"][key][()].astype(np.float32)
                            proprio_parts.append(arr)
                        proprio = np.concatenate(proprio_parts, axis=-1)

                # Align proprio length with visual length before adding next frame
                if proprio is not None:
                    T_prop = proprio.shape[0]
                    T = min(T_vis, T_prop)
                    # Strictly crop both to the common true length
                    proprio = proprio[:T]
                    for key in visual_traj:
                        visual_traj[key] = visual_traj[key][:T]
                    # append last frame to both visual and proprio
                    for key in visual_traj:
                        visual_traj[key] = np.concatenate([visual_traj[key], next_visual[key][None]], axis=0)
                    proprio = np.concatenate([proprio, proprio[-1:]], axis=0)
                else:
                    # No proprio provided, just append next visual frame
                    for key in visual_traj:
                        visual_traj[key] = np.concatenate([visual_traj[key], next_visual[key][None]], axis=0)

                ep_grp = data_grp.create_group(ep)
                for rgb_key in meta["rgb_obs"]:
                    latents = self._encode(visual_traj[rgb_key], proprio)
                    min_z = min(min_z, float(latents.min()))
                    max_z = max(max_z, float(latents.max()))
                    ep_grp.create_dataset(f"latent/{rgb_key}", data=_flatten_latents(latents))

                    if (
                        self.reconstruct_enabled
                        and idx < self.reconstruct_max_episodes
                    ):
                        self._save_reconstruction(ep, rgb_key, visual_traj[rgb_key], latents)

            data_grp.attrs["total"] = len(dataset.demos)
            data_grp.attrs["min_z"] = float(min_z)
            data_grp.attrs["max_z"] = float(max_z)

        print(f"min_z: {min_z}, max_z: {max_z}")
        print(f"done processing dataset! {dataset_path}")

    def run_aloha(self):
        dataset_path = self.work_dir / "latent.hdf5"
        with h5py.File(dataset_path, "w") as writer:
            data_grp = writer.create_group("data")

            dataset = self.data.train_dataset
            meta = OmegaConf.to_container(self.data.meta, resolve=True)
            lowdim_keys = [k for k in meta["lowdim_obs"] if not k.startswith("latent")]

            min_z = np.inf
            max_z = -np.inf

            for idx, ep in enumerate(dataset.demos):
                obs_group = dataset.hdf5_file[f"data/{ep}"]
                visual_traj = {
                    key: obs_group["obs"][key][()].astype(np.float32)
                    for key in meta["rgb_obs"]
                }

                if self.proprios is not None:
                    proprio = self.proprios[idx]
                else:
                    proprio = None
                    if lowdim_keys:
                        proprio_parts = [
                            obs_group["obs"][key][()].astype(np.float32)
                            for key in lowdim_keys
                        ]
                        proprio = np.concatenate(proprio_parts, axis=-1)

                ep_grp = data_grp.create_group(ep)
                for rgb_key in meta["rgb_obs"]:
                    latents = self._encode(visual_traj[rgb_key], proprio)
                    min_z = min(min_z, float(latents.min()))
                    max_z = max(max_z, float(latents.max()))
                    ep_grp.create_dataset(f"latent/{rgb_key}", data=latents)

            data_grp.attrs["total"] = len(dataset.demos)
            data_grp.attrs["min_z"] = float(min_z)
            data_grp.attrs["max_z"] = float(max_z)

        print(f"min_z: {min_z}, max_z: {max_z}")
        print(f"done processing dataset! {dataset_path}")


@hydra.main(config_path=".", config_name="process_sdvae_data")
def main(cfg):
    if cfg.use_wandb:
        import omegaconf

        wandb.init(
            entity=YOUR_ENTITY,
            project="latent_diffusion_planning",
            group=cfg.experiment_folder,
            name=cfg.experiment_name,
            tags=[cfg.experiment_folder],
            sync_tensorboard=True,
        )
        wandb.config = omegaconf.OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=False
        )

    workspace = Workspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
