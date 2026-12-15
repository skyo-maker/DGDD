"""Check reprojection on all ten rallies in the pinned TT4D small archive."""
import hashlib
import io
from zipfile import ZipFile

import numpy as np

from render_scene import HERE, SHA, SampleReader


def main():
    archive_bytes = (HERE.parent / "datasets" / "tt4d_pickles_small.zip").read_bytes()
    if hashlib.sha256(archive_bytes).hexdigest() != SHA:
        raise ValueError("Unexpected TT4D archive")
    errors = []
    frames, segments = 0, 0
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        for filename in archive.namelist():
            sample = SampleReader(io.BytesIO(archive.read(filename))).load()
            xyz = sample.ball_3d
            assert np.isfinite(xyz).all()
            assert all(s.shape == (len(xyz), 21, 3) for s in sample._skeletons)
            camera = (xyz - sample.g_wc[:3, 3]) @ sample.g_wc[:3, :3]
            pixel_h = camera @ sample.camera_matrix.T
            pixels = pixel_h[:, :2] / pixel_h[:, 2:3]
            observed = sample.ball_2d[:, 2:4]
            valid = ((sample.ball_2d[:, 1] == 1) & (camera[:, 2] > 0)
                     & np.isfinite(observed).all(axis=1) & np.isfinite(pixels).all(axis=1))
            distances = np.linalg.norm((pixels - observed)[valid], axis=1)
            frames += len(xyz)
            segments += len(sample.segments)
            errors.extend(distances)
            print(f"{filename}: {len(distances)}/{len(xyz)}, median {np.median(distances):.2f} px")
    print(f"{frames} frames, {segments} segments, {len(errors)} comparable detections")
    print(f"Mean {np.mean(errors):.2f}, median {np.median(errors):.2f}, P90 {np.percentile(errors,90):.2f} px")


if __name__ == "__main__":
    main()
