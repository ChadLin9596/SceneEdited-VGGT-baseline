import argparse
import json

import numpy as np

import scene_edited_vggt
import scene_point_etk.argoverse2 as argoverse2
import scene_point_etk.evaluation as evaluation
import scene_point_etk.scene_db as scene_db
import py_utils.utils_align as utils_align
import py_utils.voxel_grid as voxel_grid


def chunkify(n, size):
    indices = np.arange(0, n, size)
    indices = np.r_[indices, n]
    for start, end in zip(indices[:-1], indices[1:]):
        yield np.arange(start, end)


def main(args):

    origin_scene = scene_db.OriginalScene(args.scene_id)
    edited_scene = scene_db.EditedScene(args.scene_id, args.scene_version)

    cam_seq = argoverse2.CameraSequence(
        args.scene_id, cameras=["ring_front_left"]
    )
    I = origin_scene.camera_sequence.get_a_camera(0).index
    img_seq = cam_seq.get_a_camera("ring_front_left")
    img_seq = img_seq[I].resize(392, 518)
    cam_seq.set_a_camera(img_seq)

    img_files = origin_scene.camera_sequence.get_a_camera(0)._files

    added_points_all = []

    for I in chunkify(len(img_files), 5):
        sub_img_files = [img_files[i] for i in I]

        point_maps = []
        change_maps = []

        for i in I:
            point_map = edited_scene.get_a_point_map(
                0,
                i,
                edited_scene.pcd_xyz,
                other_camera_sequences=cam_seq,
            )
            change_map = edited_scene.get_a_change_map(
                0,
                i,
                other_camera_sequences=cam_seq,
            )
            point_maps.append(point_map)
            change_maps.append(change_map)

        point_maps = np.stack(point_maps)
        change_maps = np.stack(change_maps)

        if not np.any(change_maps):
            continue

        func = scene_edited_vggt.get_reconstruction_from_image_files
        results = func(sub_img_files)

        points = results["dense_pts3d"].reshape(-1, 3)
        confs = results["dense_confs"].reshape(-1)

        M_confs = confs > 1.5
        M_valid = np.all(~np.isnan(point_maps), axis=-1).reshape(-1)
        M_change = change_maps.reshape(-1)
        M_no_change = ~M_change

        M = M_confs & M_valid & M_no_change
        if not np.any(M):
            continue

        scale, R, t = utils_align.umeyama_alignment(
            points[M], point_maps.reshape(-1, 3)[M]
        )

        aligned_points = (scale * R @ points.T).T + t
        aligned_points = aligned_points[M_confs & M_change]
        added_points_all.append(aligned_points)

    voxel_size = edited_scene.scene_details["voxel_size"]

    vg = voxel_grid.VoxelGrid(
        points=np.vstack(added_points_all),
        voxel_size=voxel_size,
    )
    added_points = vg.voxel_centroids
    added_voxels = vg.voxel_indices

    added = voxel_grid.subtract_pcds(
        origin_scene.scene_pcd,
        edited_scene.scene_pcd,
        voxel_size=voxel_size,
        return_mask=False,
    )
    added_xyz_gt = np.vstack([added["x"], added["y"], added["z"]]).T
    added_voxels_gt = added["center"] // voxel_size

    metrics = {
        **evaluation.all_point_cloud_metrics(added_points, added_xyz_gt),
        **evaluation.voxel_classification_metrics(
            added_voxels, added_voxels_gt
        ),
    }
    print(json.dumps(metrics, indent=2))

    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--scene-version", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    main(args)
