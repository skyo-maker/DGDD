"""Capture ball trajectories from the local GPU adapter for offline event study."""

from __future__ import annotations

import json

import run_candidate
from participant import solution as solution_module


tracks = {}
original_finish = solution_module.Solution.finish_video


def finish_with_track(self, video_meta):
    result = original_finish(self, video_meta)
    tracks[video_meta.video_id] = [p.__dict__ for p in self.points_before_clear]
    return result


original_infer = solution_module.infer_events


def infer_and_capture(points, width, height, n_frames):
    current_solution.points_before_clear = points[:]
    return original_infer(points, width, height, n_frames)


current_solution = None
original_reset = solution_module.Solution.reset


def reset_and_capture(self, video_meta):
    global current_solution
    current_solution = self
    return original_reset(self, video_meta)


solution_module.Solution.reset = reset_and_capture
solution_module.Solution.finish_video = finish_with_track
solution_module.infer_events = infer_and_capture

if __name__ == "__main__":
    root = run_candidate.ROOT
    status = run_candidate.main([
        "--input", str(root / "participant" / "pingpang" / "public_data"),
        "--output", str(root / "out" / "pingpang_tracks_run"),
        "--solution", "participant.solution:Solution", "--decoder", "cpu",
    ])
    path = root / "dev_pingpang" / "public_tracks.json"
    path.write_text(json.dumps(tracks, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(tracks)} tracks to {path}")
    raise SystemExit(status)
