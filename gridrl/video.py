"""Save a list of PIL frames as an animated GIF and (if ffmpeg is installed) an MP4."""

import shutil
import subprocess


def save_gif(frames, path, fps=10, colors=64):
    small = [f.convert("P", palette=1, colors=colors) for f in frames]   # adaptive palette, smaller file
    small[0].save(path, save_all=True, append_images=small[1:], duration=int(1000 / fps), loop=0,
                  optimize=True, disposal=1)


def save_mp4(frames, path, fps=10):
    """Encode with ffmpeg via a raw-RGB pipe. Returns False if ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    w, h = frames[0].size
    w2, h2 = w - w % 2, h - h % 2            # H.264 needs even dimensions
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-vf", f"crop={w2}:{h2}:0:0", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "23", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.convert("RGB").tobytes())
    proc.stdin.close()
    return proc.wait() == 0
