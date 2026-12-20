"""Render the Sharpen 20 base grade and no-shake 50% 90s MTV film finish.

Use ordered scene clips with --audio and optionally --scene-times to reproduce
the original scene-by-scene pipeline. A single clean clip also works. Use
--mtv-only when the input already has the base grade baked in.
Outputs 1920x1080 at 24 fps. Requires FFmpeg, OpenCV, NumPy, and PyTorch.
"""

import argparse
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory


WIDTH, HEIGHT, FPS = 1920, 1080, 24
FRAME_BYTES = WIDTH * HEIGHT * 3


def apply_base_grade(frame, index):
    """Apply the fixed base grade, sharpening, and grain."""
    import cv2
    import numpy as np

    x = np.frombuffer(frame, np.uint8).reshape(HEIGHT, WIDTH, 3).astype(np.float32) / 255
    x *= 2.0 ** (-10 / 50.0)
    x = (x - 0.5) * (1 - 20 / 100) + 0.5
    luma = x[..., 2] * 0.2126 + x[..., 1] * 0.7152 + x[..., 0] * 0.0722
    for mask, offset in (
        ((luma - 0.55) / 0.45, -16 / 220),
        ((0.45 - luma) / 0.45, 6 / 220),
        ((luma - 0.75) / 0.25, -27 / 240),
        ((0.25 - luma) / 0.25, -15 / 240),
    ):
        x += np.clip(mask, 0, 1)[..., None] * offset
    np.clip(x, 0, 1, out=x)
    blurred = cv2.blur(x, (3, 3), borderType=cv2.BORDER_REPLICATE)
    x += (x - blurred) * 20 * 0.05
    np.clip(x, 0, 1, out=x)
    rng = np.random.default_rng(12345 + index)
    grain = rng.standard_normal(x.shape, dtype=np.float32)
    grain[..., 0] *= 3
    grain[..., 2] *= 2
    gray = grain[..., 1:2].copy()
    grain = grain * 0.5 + gray * 0.5
    x += grain * 21 * 0.001
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8).tobytes()


class MTVFilm:
    """Apply the no-shake 90s MTV film treatment at 50%."""

    def __init__(self, device="auto"):
        import torch
        from torch.nn.functional import interpolate

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch installation. Use --device cpu or install PyTorch with CUDA.")
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 8))
        self.device = device
        self.torch = torch
        self.interpolate = interpolate
        self.rng = torch.Generator(device)
        self.yy, self.xx = torch.meshgrid(
            torch.linspace(-1, 1, HEIGHT, device=device),
            torch.linspace(-1, 1, WIDTH, device=device),
            indexing="ij",
        )

    def resize(self, image, height, width, mode="bilinear"):
        options = {} if mode == "area" else {"align_corners": False}
        return self.interpolate(image[None], (height, width), mode=mode, **options)[0]

    def blur(self, image, scale):
        small = self.resize(image, max(HEIGHT // scale, 2), max(WIDTH // scale, 2), "area")
        return self.resize(small, HEIGHT, WIDTH, "bicubic")

    def noise(self, height, width):
        noise = self.torch.randn(1, height, width, generator=self.rng, device=self.device)
        return self.resize(noise, HEIGHT, WIDTH)

    def random(self):
        return self.torch.rand(1, generator=self.rng, device=self.device)

    def color(self, channels):
        return self.torch.tensor(channels, device=self.device).view(3, 1, 1)

    def __call__(self, frame, index):
        torch = self.torch
        with torch.inference_mode():
            source = torch.frombuffer(bytearray(frame), dtype=torch.uint8).view(HEIGHT, WIDTH, 3)
            source = source.to(self.device).permute(2, 0, 1).float() / 255
            self.rng.manual_seed(9000 + index)
            graded = self.film(source, index).clamp(0, 1) * 0.5 + source * 0.5
            return (graded.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes()

    def film(self, x, index):
        x = self.resize(self.resize(x, 900, 1600, "area"), HEIGHT, WIDTH, "bicubic").clamp(0, 1)
        halation = (self.blur(x.mean(0, keepdim=True), 18) - .55).clamp(0)
        x = x + halation * self.color([.55, .20, .05])
        luminance = x.mean(0, keepdim=True)
        x = (luminance + (x - luminance) * .80).clamp(0, 1)
        x = x * .55 + .45 * (x * x * (3 - 2 * x))
        x = ((x - .035) / .965).clamp(0, 1) ** .93
        luminance = x.mean(0, keepdim=True)
        shadows, highlights = (1 - luminance) ** 2, luminance ** 1.5
        x = x + shadows * self.color([-.012, .020, .004]) + highlights * self.color([.035, .022, -.075])
        grain = self.noise(720, 1280) * .7 + self.noise(360, 640) * .4
        x = x + grain * .062 * (.35 + 1.3 * (luminance * (1 - luminance)).clamp(0).sqrt())
        time = index / FPS
        leak = max(0., math.sin(time * .85 + .4)) ** 3 + .7 * max(0., math.sin(time * .6 + 3.6)) ** 4
        side = self.torch.exp(-((self.xx - (1.15 - .25 * math.sin(time))) / .42) ** 2)
        side = side * (.75 + .25 * self.torch.sin(self.yy * 2 + time))
        x = 1 - (1 - x.clamp(0, 1)) * (1 - (side * leak * .55)[None] * self.color([1., .42, .10]))
        for _ in range(int(self.random() * 2.6)):
            left = int(self.random() * 1900)
            top = int(self.random() * 1060)
            size = int(2 + self.random() * 4)
            x[:, top:top + size, left:left + size] += .35 if float(self.random()) > .4 else -.35
        vignette = 1 - .38 * ((self.xx ** 2 + self.yy ** 2) / 2) ** 1.3
        return x * (1 - .012 + .024 * float(self.random())) * vignette


def media_info(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_type,codec_name,width,height,sample_aspect_ratio,r_frame_rate,avg_frame_rate,nb_frames"
        ":stream_disposition=attached_pic:stream_side_data=rotation", str(path),
    ])
    streams = json.loads(output)["streams"]
    video = next((stream for stream in streams if stream["codec_type"] == "video"
                  and not stream.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    audio_codecs = {stream["codec_name"] for stream in streams if stream["codec_type"] == "audio"}
    return video, audio_codecs


def video_filters(video):
    filters = []
    size = video["width"], video["height"]
    square_pixels = video.get("sample_aspect_ratio") in (None, "N/A", "0:1", "1:1")
    rotated = any(side.get("rotation", 0) for side in video.get("side_data_list", ()))
    if size == (1920, 1088) and square_pixels and not rotated:
        filters.append("crop=1920:1080:0:4")
    elif size != (WIDTH, HEIGHT) or not square_pixels or rotated:
        # FFmpeg applies display rotation before these filters. Use the resulting
        # display aspect ratio to fit the image into the original film canvas.
        filters += [
            f"scale=w='max(2,trunc(min({WIDTH},{HEIGHT}*dar)/2)*2)'"
            f":h='max(2,trunc(min({HEIGHT},{WIDTH}/dar)/2)*2)'",
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
            "setsar=1",
        ]
    if video["avg_frame_rate"] != "24/1" or video["r_frame_rate"] != "24/1":
        filters.append(f"fps={FPS}")
    return filters


def render_pass(source, output, pixel_format, process_frame, crf, faststart=False):
    video, audio_codecs = media_info(source)
    filters = video_filters(video)
    decoder = ["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:V:0"]
    if filters:
        decoder += ["-vf", ",".join(filters)]
    decoder += ["-f", "rawvideo", "-pix_fmt", pixel_format, "-"]
    audio_options = ["-c:a", "copy"]
    if audio_codecs - {"aac", "ac3", "alac", "eac3", "mp3"}:
        audio_options = ["-c:a", "aac", "-b:a", "320k"]
    encoder = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", pixel_format,
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-i", str(source),
        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium",
        "-crf", str(crf), "-pix_fmt", "yuv420p",
    ] + audio_options
    if faststart:
        encoder += ["-movflags", "+faststart"]
    with subprocess.Popen(decoder, stdout=subprocess.PIPE) as dec, subprocess.Popen(
        encoder + [str(output)], stdin=subprocess.PIPE
    ) as enc:
        count = 0
        try:
            while frame := dec.stdout.read(FRAME_BYTES):
                if len(frame) != FRAME_BYTES:
                    raise RuntimeError(f"Incomplete frame in {source}")
                enc.stdin.write(process_frame(frame, count))
                count += 1
            enc.stdin.close()
            encode_status = enc.wait()
            decode_status = dec.wait()
            if encode_status or decode_status or not count:
                raise RuntimeError(f"FFmpeg failed to render {source}")
        finally:
            for process in (dec, enc):
                if process.poll() is None:
                    process.kill()
    if int(media_info(output)[0]["nb_frames"]) != count:
        raise RuntimeError(f"Incorrect encoded frame count for {source}")
    return count


def stitch(scenes, counts, audio, output):
    command = ["ffmpeg", "-v", "error", "-n"]
    filters = []
    for index, (scene, count) in enumerate(zip(scenes, counts)):
        command += ["-i", str(scene)]
        filters.append(f"[{index}:v]trim=end_frame={count},setpts=PTS-STARTPTS,setsar=1[v{index}]")
    labels = "".join(f"[v{index}]" for index in range(len(scenes)))
    filters.append(f"{labels}concat=n={len(scenes)}:v=1:a=0[v]")
    subprocess.run(command + [
        "-i", str(audio), "-filter_complex", ";".join(filters), "-map", "[v]",
        "-map", f"{len(scenes)}:a:0", "-c:v", "libx264", "-preset", "slow", "-crf", "15",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(output),
    ], check=True)
    if int(media_info(output)[0]["nb_frames"]) != sum(counts):
        raise RuntimeError("The stitched video has the wrong frame count.")


def render_scene(source, output):
    print(f"Base grade, Sharpen 20 — {source.name}", flush=True)
    return render_pass(source, output, "bgr24", apply_base_grade, crf=14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="clean clip or ordered scene files")
    parser.add_argument("-o", "--output", required=True, type=Path, help="new MP4 to write")
    parser.add_argument("--audio", type=Path, help="master audio for the scene stitch")
    parser.add_argument("--scene-times", type=Path, help="JSON scenes with start/end seconds in input order")
    parser.add_argument("--mtv-only", action="store_true", help="apply the 50%% MTV pass to an existing graded clip")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="MTV processing device (default: auto)")
    args = parser.parse_args()

    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("--output must be a new .mp4 file")
    if not args.output.parent.is_dir():
        parser.error("the output directory must exist")
    if args.mtv_only and (len(args.inputs) != 1 or args.audio or args.scene_times):
        parser.error("--mtv-only takes one already-graded clip")
    if (len(args.inputs) > 1 or args.scene_times) and not args.audio:
        parser.error("supply --audio when stitching scenes")
    for path in [*args.inputs, args.audio, args.scene_times]:
        if path is not None and not path.is_file():
            parser.error(f"file not found: {path}")

    if not all(which(executable) for executable in ("ffmpeg", "ffprobe")):
        parser.error("install FFmpeg and make both ffmpeg and ffprobe available on PATH")

    counts = None
    if args.scene_times:
        scenes = json.loads(args.scene_times.read_text(encoding="utf-8-sig"))["scenes"]
        counts = [round(scene["end"] * FPS) - round(scene["start"] * FPS) for scene in scenes]
        if len(counts) != len(args.inputs) or any(count <= 0 for count in counts):
            parser.error("--scene-times needs one positive duration per ordered input")

    film = MTVFilm(args.device)
    with TemporaryDirectory(prefix="mtv_fx_", dir=args.output.parent) as scratch:
        work = Path(scratch)
        base = args.inputs[0]
        if not args.mtv_only:
            graded_scenes = [work / f"base_grade_{index:03d}.mp4" for index in range(1, len(args.inputs) + 1)]
            with ThreadPoolExecutor(max_workers=min(3, len(args.inputs))) as workers:
                actual_counts = list(workers.map(render_scene, args.inputs, graded_scenes))
            base = graded_scenes[0]
            if args.audio:
                counts = actual_counts if counts is None else counts
                if any(wanted > actual for wanted, actual in zip(counts, actual_counts)):
                    raise RuntimeError("A scene is shorter than its requested timeline duration.")
                base = work / "base_grade_sharpen20.mp4"
                print("Stitching graded scenes", flush=True)
                stitch(graded_scenes, counts, args.audio, base)

        final = work / "mtv_50pct.mp4"
        print(f"Applying the no-shake MTV film look at 50% ({film.device})", flush=True)
        count = render_pass(base, final, "rgb24", film, crf=15, faststart=True)
        if os.name == "nt":
            final.rename(args.output)
        else:
            # Publish atomically without replacing a file created during rendering.
            os.link(final, args.output)
        print(f"{args.output} — {count} frames")


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        raise SystemExit(f"Missing Python package ({error.name}). Install the dependencies in requirements.txt.") from None
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
