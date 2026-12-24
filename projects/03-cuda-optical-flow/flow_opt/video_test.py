import argparse
import time
import torch

from flow_opt.flow import LucasKanadeFlow
from flow_opt.pyramid import PyramidLucasKanadeFlow


def generate_synthetic_video_frames(num_frames: int = 8, h: int = 480, w: int = 640, device: str = "cuda") -> list[torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    bg = 0.35 + 0.10 * torch.sin(10.0 * xx) * torch.cos(8.0 * yy)
    frames = []
    for t in range(num_frames):
        cx = -0.35 + 0.08 * t
        cy = 0.20 - 0.04 * t
        rad = 0.16
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        fg = 0.55 * torch.exp(-dist2 / (2.0 * (rad ** 2)))
        bar_x = -0.50 + 0.05 * t
        bar = 0.25 * ((xx - bar_x).abs() < 0.05).float() * ((yy).abs() < 0.35).float()
        frame = torch.clamp(bg + fg + bar, 0.0, 1.0).unsqueeze(0).unsqueeze(0)
        frames.append(frame)
    return frames


def load_video_file_frames(video_path: str, max_frames: int = 16, h: int = 480, w: int = 640, device: str = "cuda") -> list[torch.Tensor]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python (cv2) is required to read external video files") from exc

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).to(device=device, dtype=torch.float32) / 255.0
        frames.append(tensor.unsqueeze(0).unsqueeze(0))
    cap.release()
    if len(frames) < 2:
        raise ValueError("Video must contain at least 2 readable frames")
    return frames


def run_video_flow_test(video_path: str | None = None, num_frames: int = 8, h: int = 480, w: int = 640, win_radius: int = 3, levels: int = 3) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")

    if video_path:
        frames = load_video_file_frames(video_path=video_path, max_frames=max(num_frames, 2), h=h, w=w, device="cuda")
        source_desc = f"file={video_path}"
    else:
        frames = generate_synthetic_video_frames(num_frames=num_frames, h=h, w=w, device="cuda")
        source_desc = "synthetic_motion_sequence"

    lk = LucasKanadeFlow(win_radius=win_radius, use_cuda=True).cuda()
    pyr = PyramidLucasKanadeFlow(levels=levels, win_radius=win_radius, use_cuda=True).cuda()

    # Warmup
    _ = pyr(frames[0], frames[1])
    torch.cuda.synchronize()

    total_ms = 0.0
    pair_count = len(frames) - 1
    for idx in range(pair_count):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        flow = pyr(frames[idx], frames[idx + 1])
        e.record()
        torch.cuda.synchronize()
        dt_ms = s.elapsed_time(e)
        total_ms += dt_ms

        mag = torch.linalg.norm(flow, dim=1)
        mean_mag = mag.mean().item()
        max_mag = mag.max().item()
        print(f"[Pair {idx:02d}->{idx+1:02d}] time={dt_ms:.3f} ms | mean_flow={mean_mag:.4f} px | max_flow={max_mag:.4f} px")

    avg_ms = total_ms / pair_count
    fps = 1000.0 / avg_ms
    _ = lk(frames[0], frames[1])
    print(f"[Video Summary | {source_desc} | {h}x{w} | L={levels}, r={win_radius}] avg_pair_latency={avg_ms:.3f} ms ({fps:.1f} FPS)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run optical flow test over video frames")
    parser.add_argument("--video", type=str, default=None, help="Optional path to a video file")
    parser.add_argument("--frames", type=int, default=8, help="Number of frames to evaluate")
    parser.add_argument("--height", type=int, default=480, help="Frame height")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--radius", type=int, default=3, help="Lucas-Kanade window radius")
    parser.add_argument("--levels", type=int, default=3, help="Pyramid levels")
    args = parser.parse_args()
    run_video_flow_test(
        video_path=args.video,
        num_frames=args.frames,
        h=args.height,
        w=args.width,
        win_radius=args.radius,
        levels=args.levels,
    )
