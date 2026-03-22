import os
import sys

_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(_dir, "vggt"))

import gc
import torch
import numpy as np

from .vggt.vggt.models import vggt as vggt_models
from .vggt.vggt.utils import load_fn as utils_load_fn
from .vggt.vggt.utils import pose_enc as utils_pose_enc

_model = None
_device = "cuda"
_dtype = torch.bfloat16


def _get_model():
    """
    Load the VGGT model and move it to the specified device.
    """
    global _device, _model

    if _model is not None:
        return _model.to(_device)

    path = os.path.join(_dir, "model.pt")
    _model = vggt_models.VGGT()
    _model.load_state_dict(torch.load(path))
    # _model = vggt_models.VGGT.from_pretrained("facebook/VGGT-1B")
    _model = _model.to(_device)
    return _model


def _clear_model():
    """
    Clear the model from memory.
    """
    global _model
    if _model is not None:
        del _model
        _model = None
        gc.collect()
        torch.cuda.empty_cache()


def load_and_preprocess_image(files):
    global _device
    return utils_load_fn.load_and_preprocess_images(files).to(_device)


def get_reconstruction_from_image_files(files):

    images = load_and_preprocess_image(files)
    return get_reconstruction_from_images(images)


def get_reconstruction_from_images(images):

    global _dtype
    model = _get_model()

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=_dtype):
        results = model(images)
        extrinsics, intrinsics = utils_pose_enc.pose_encoding_to_extri_intri(
            results["pose_enc"],
            image_size_hw=images.shape[2:],
            pose_encoding_type="absT_quaR_FoV",
            build_intrinsics=True,
        )
        results["extrinsics"] = extrinsics
        results["intrinsics"] = intrinsics

    R = {
        # basic info
        "imgs": images.unsqueeze(0),
        "intrinsics": results["intrinsics"],
        "extrinsics": results["extrinsics"],
        # dense info
        "dense_pts3d": results["world_points"],
        "dense_depthmaps": results["depth"],
        "dense_confs": results["world_points_conf"],
        "dense_depth_confs": results["depth_conf"],
    }

    np_results = {k: v.cpu().numpy()[0] for k, v in R.items()}
    np_results["imgs"] = np_results["imgs"].transpose(0, 2, 3, 1)
    np_results["dense_depthmaps"] = np_results["dense_depthmaps"][..., 0]

    N = len(np_results["extrinsics"])
    pad = np.r_[0, 0, 0, 1]
    pad = np.repeat(pad.reshape(1, 1, 4), N, axis=0)
    extrinsics = np_results["extrinsics"]
    np_results["extrinsics"] = np.concatenate([extrinsics, pad], axis=1)

    # clean up and release memory
    del images
    del results
    gc.collect()
    torch.cuda.empty_cache()

    return np_results
