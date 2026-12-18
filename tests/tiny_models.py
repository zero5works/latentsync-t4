"""Tiny random-weight LatentSync models for CPU tests: real LatentSync/diffusers classes, toy sizes."""
import os

import torch
import yaml

LS_DEFAULT = os.environ.get("LST4_LATENTSYNC", os.path.join(os.environ.get("TMPDIR", "/tmp"), "upstream", "LatentSync"))

UNET = {
    "act_fn": "silu", "add_audio_layer": True, "attention_head_dim": 8, "block_out_channels": [32, 64],
    "center_input_sample": False, "cross_attention_dim": 384,
    "down_block_types": ["CrossAttnDownBlock3D", "DownBlock3D"], "mid_block_type": "UNetMidBlock3DCrossAttn",
    "up_block_types": ["UpBlock3D", "CrossAttnUpBlock3D"], "downsample_padding": 1, "flip_sin_to_cos": True,
    "freq_shift": 0, "in_channels": 13, "layers_per_block": 1, "mid_block_scale_factor": 1, "norm_eps": 1e-5,
    "norm_num_groups": 8, "out_channels": 4, "sample_size": 64, "resnet_time_scale_shift": "default",
    "use_motion_module": True, "motion_module_resolutions": [1, 2], "motion_module_mid_block": False,
    "motion_module_decoder_only": False, "motion_module_type": "Vanilla",
    "motion_module_kwargs": {"num_attention_heads": 2, "num_transformer_block": 1,
                             "attention_block_types": ["Temporal_Self", "Temporal_Self"],
                             "temporal_position_encoding": True, "temporal_position_encoding_max_len": 24,
                             "temporal_attention_dim_div": 1, "zero_initialize": False},
}


def tiny_unet(seed=0):
    from latentsync.models.unet import UNet3DConditionModel
    torch.manual_seed(seed)
    unet, _ = UNet3DConditionModel.from_pretrained(UNET, "", device="cpu")
    # LatentSync zero-initializes conv_in and conv_out (the checkpoint fills them). With zeros the UNet output is
    # identically 0 and every comparison test passes vacuously, so give them seeded random weights.
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for m in (unet.conv_in, unet.conv_out):
            m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.05)
    return unet.eval()


def tiny_vae(seed=0):
    from diffusers import AutoencoderKL
    torch.manual_seed(seed)
    vae = AutoencoderKL(block_out_channels=[8, 8, 8, 8], layers_per_block=1, latent_channels=4, norm_num_groups=4,
                        down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    return vae.eval()


def tiny_pipe(ls_repo=LS_DEFAULT, deepcache=False, seed=0):
    from diffusers import DDIMScheduler
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    sched = DDIMScheduler.from_pretrained(os.path.join(ls_repo, "configs"))
    pipe = LipsyncPipeline(vae=tiny_vae(seed), audio_encoder=None, unet=tiny_unet(seed), scheduler=sched).to("cpu")
    if deepcache:
        from DeepCache import DeepCacheSDHelper
        h = DeepCacheSDHelper(pipe=pipe)
        h.set_params(cache_interval=3, cache_branch_id=0)
        h.enable()
    return pipe


def save_tiny(dir_, ls_repo=LS_DEFAULT, resolution=512):
    """Write a tiny UNet checkpoint, its config yaml and a tiny VAE dir; returns (unet_ckpt, unet_config, vae_dir)."""
    os.makedirs(dir_, exist_ok=True)
    unet = tiny_unet()
    ck = os.path.join(dir_, "tiny_unet.pt")
    torch.save({"state_dict": unet.state_dict()}, ck)
    cfgp = os.path.join(dir_, "tiny_unet.yaml")
    yaml.safe_dump({"data": {"num_frames": 16, "resolution": resolution, "audio_feat_length": [2, 2],
                             "mask_image_path": "latentsync/utils/mask.png"}, "model": UNET}, open(cfgp, "w"))
    vd = os.path.join(dir_, "tiny_vae")
    tiny_vae().save_pretrained(vd)
    return ck, cfgp, vd
