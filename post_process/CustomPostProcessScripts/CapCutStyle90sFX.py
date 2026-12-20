"""Apply the saved Film FX Tuner color grade and animated overlays to one video."""

import argparse
import json
import math
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


# Values from the Film FX Tuner preset. Speed is a playback multiplier.
RETRO_STRENGTH = 0.74
NOISE_STRENGTH, NOISE_SPEED = 0.29, 1.0
HEAT_STRENGTH, HEAT_SPEED = 0.12, 1.0
PREVIEW_WIDTH, PREVIEW_HEIGHT, PREVIEW_FPS = 768, 432, 24


def film_curve():
    x = np.arange(256, dtype=np.float32) / 255
    return 255 * (.027 + .93 * (.25 * x + .75 * x * x * (3 - 2 * x)))


CURVE = film_curve()


def retro_film(frame):
    """Use the same color curve, saturation, and channel offsets as the tuner."""
    rgb = frame.astype(np.float32)
    luma = rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722
    tone = luma / 255
    softened = np.rint(.89 * rgb + .11 * luma[..., None]).astype(np.uint8)
    graded = CURVE[softened]
    graded[..., 0] += 12 * tone
    graded[..., 1] += 3 * (1 - tone)
    graded[..., 2] += -13 * tone + 5 * (1 - tone)
    return np.rint(np.clip(rgb + RETRO_STRENGTH * (graded - rgb), 0, 255))


def random_values(seed):
    """Use the tuner's deterministic random sequence so dust and leaks replay."""
    while True:
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        yield seed / 4294967296


def dust_trails():
    for index in range(29):
        rng = random_values(7303 + 2371 * index)
        yield 9179 + 3413 * index, next(rng) * 3, 1.05 + next(rng) * 2.5


DUST_TRAILS = tuple(dust_trails())


def radial_light(overlay, x, y, rx, ry, angle, strength, stops):
    """Accumulate premultiplied gradient colors as screen transmittance."""
    cosine, sine = math.cos(angle), math.sin(angle)
    extent_x = math.hypot(rx * cosine, ry * sine)
    extent_y = math.hypot(rx * sine, ry * cosine)
    left, right = max(0, int(x - extent_x)), min(PREVIEW_WIDTH, math.ceil(x + extent_x))
    top, bottom = max(0, int(y - extent_y)), min(PREVIEW_HEIGHT, math.ceil(y + extent_y))
    if right <= left or bottom <= top:
        return
    dx = np.arange(left, right, dtype=np.float32)[None, :] + .5 - x
    dy = np.arange(top, bottom, dtype=np.float32)[:, None] + .5 - y
    distance = np.hypot((dx * cosine + dy * sine) / rx, (dy * cosine - dx * sine) / ry)
    offsets = [position for position, _, _ in stops]
    for channel in range(3):
        values = [strength * color[channel] * alpha / 255 for _, color, alpha in stops]
        overlay[top:bottom, left:right, channel] *= 1 - np.interp(distance, offsets, values)


def glow(overlay, x, y, rx, ry, color, alpha):
    radial_light(overlay, x * PREVIEW_WIDTH, y * PREVIEW_HEIGHT,
                 rx * PREVIEW_WIDTH, ry * PREVIEW_HEIGHT, 0, alpha,
                 ((0, color, 1), (.4, color, .6), (1, color, 0)))


def film_scratch(overlay, seconds, strength):
    clock = seconds * 1.25 + .21
    burst = math.floor(clock)
    age = clock - burst
    if age > .47:
        return
    rng = random_values(6817 + burst * 12317)
    anchor = .18 + .55 * next(rng) if burst % 3 == 1 else .71 + .19 * next(rng)
    x = anchor * PREVIEW_WIDTH + 1.7 * math.sin(seconds * 38)
    start = -.08 + .38 * next(rng)
    length = .31 + .59 * next(rng)
    opacity = strength * (.4 + .52 * next(rng)) * math.sin(math.pi * age / .47)
    left, right = max(0, math.floor(x) - 14), min(PREVIEW_WIDTH, math.ceil(x) + 14)
    mask = np.zeros((PREVIEW_HEIGHT, right - left), dtype=np.uint8)
    previous_x = x
    for index in range(26):
        current_x = x + (next(rng) - .5) * (10 if index % 6 == 0 else 4)
        y = (start + index * length / 26) * PREVIEW_HEIGHT
        tone = next(rng)
        if tone > .16:
            end_y = y + PREVIEW_HEIGHT * length / 26 * (.72 + .32 * tone)
            cv2.line(mask, (round(16 * (previous_x - left)), round(16 * y)),
                     (round(16 * (current_x - left)), round(16 * end_y)),
                     round(255 * opacity * (.26 + .74 * tone)), 1, cv2.LINE_AA, shift=4)
        previous_x = current_x
    strength_map = mask.astype(np.float32) / 255
    halo = cv2.GaussianBlur(strength_map, (0, 0), 1.6) * opacity * .6
    scratch = overlay[:, left:right]
    scratch *= 1 - strength_map[..., None] * (np.array((253, 239, 224), dtype=np.float32) / 255)
    scratch *= 1 - halo[..., None] * (np.array((241, 223, 204), dtype=np.float32) / 255)


def noise_leak(overlay, time):
    t = time * NOISE_SPEED
    strength = NOISE_STRENGTH
    burn = .3 + .7 * max(0, math.sin(t * 2.4 + .9)) ** 2
    glow(overlay, -.03, .28 + .12 * math.sin(t * .82), .29, .46, (233, 88, 52), .32 * strength * burn)
    flash = .14 + .86 * max(0, math.sin(t * 3.7 + 1.1)) ** 3
    flare_x, flare_y = .73 + .025 * math.sin(t * 3.2), .947 + .011 * math.cos(t * 2.1)
    glow(overlay, flare_x, flare_y, .12, .048, (247, 54, 18), .52 * strength * flash)
    glow(overlay, flare_x, flare_y, .045, .019, (255, 119, 39), .75 * strength * flash)
    glow(overlay, .008, .89 - .032 * math.sin(t * 1.48), .09, .032, (255, 79, 21), .63 * strength * burn)

    for seed, offset, rate in DUST_TRAILS:
        clock = (t + offset) * rate
        cycle = math.floor(clock)
        age = clock - cycle
        flutter = math.sin(age * math.pi) ** 2
        if flutter < .14:
            continue
        rng = random_values(seed + cycle * 7411)
        x = .015 + .97 * next(rng) + age * (.045 + .04 * next(rng)) * (-1 if cycle % 2 else 1)
        y = .025 + .95 * next(rng) - age * .014
        span = .0018 + .0092 * next(rng) ** 2
        vertical = .0011 + .0017 * next(rng)
        brightness = strength * (.36 + .63 * next(rng)) * flutter
        glow(overlay, x, y, span * 1.4, vertical * 1.5, (225, 206, 181), brightness * .22)
        glow(overlay, x, y, span, vertical, (251, 239, 225), brightness)
    film_scratch(overlay, t, strength)


HEAT_CORE = ((0, (255, 163, 83), 1), (.31, (255, 79, 63), .86),
             (.65, (237, 41, 80), .44), (1, (178, 38, 99), 0))
HEAT_LOBE = ((0, (255, 106, 46), .72), (.52, (251, 64, 47), .34), (1, (190, 35, 64), 0))
HEAT_FRINGE = ((0, (125, 113, 214), .52), (.54, (117, 96, 197), .28), (1, (124, 68, 155), 0))


def heat_keyframe(index):
    rng = random_values(53093 + index * 68917)
    size = next(rng)
    return (
        1.92 if index == 0 else 4 * next(rng), .30 + .24 * size, .37 + .25 * next(rng),
        .72 * (next(rng) - .5), .64 + .36 * next(rng),
    )


def edge_bloom(overlay, position, spread, depth, tilt, strength, stops):
    wrapped = position % 4
    side = math.floor(wrapped)
    along = wrapped - side
    x = (along, 1, 1 - along, 0)[side] * PREVIEW_WIDTH
    y = (0, along, 1, 1 - along)[side] * PREVIEW_HEIGHT
    tangent = (wrapped - .5) * math.pi / 2
    outside = PREVIEW_HEIGHT * .045
    radial_light(overlay, x + math.sin(tangent) * outside, y - math.cos(tangent) * outside,
                 spread * PREVIEW_WIDTH, depth * PREVIEW_HEIGHT, tangent + tilt, strength, stops)


def heat_bleed(overlay, time):
    t = time * HEAT_SPEED
    clock = t / 1.35
    index = math.floor(clock)
    age = clock - index
    ease = age * age * (3 - 2 * age)
    before, after = heat_keyframe(index), heat_keyframe(index + 1)
    _, spread, depth, tilt, light = (a + (b - a) * ease for a, b in zip(before, after))
    travel = (after[0] - before[0] + 6) % 4 - 2
    edge = before[0] + travel * ease
    spread *= 1 + .14 * math.sin(t * 3.4)
    depth *= 1 + .18 * math.sin(t * 2.9 + .7)
    tilt += .19 * math.sin(t * 2.2)
    light *= HEAT_STRENGTH
    edge_bloom(overlay, edge + 1.75 + .25 * math.sin(t * 1.4), spread * 1.19, depth * 1.14,
               -.16 + .29 * math.cos(t * 1.1), light * .61, HEAT_FRINGE)
    edge_bloom(overlay, edge, spread, depth, tilt, light, HEAT_CORE)
    edge_bloom(overlay, edge - .16 + .14 * math.sin(t * 2.7 + .8), spread * .55, depth * .64,
               tilt - .38, light * (.59 + .30 * math.sin(t * 3.1 + .9)), HEAT_LOBE)


def make_overlay(time, width, height):
    overlay = np.ones((PREVIEW_HEIGHT, PREVIEW_WIDTH, 3), dtype=np.float32)
    noise_leak(overlay, time)
    heat_bleed(overlay, time)
    if (width, height) != (PREVIEW_WIDTH, PREVIEW_HEIGHT):
        overlay = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_LINEAR)
    return overlay


def finish_frame(frame, overlay):
    graded = retro_film(frame)
    return np.rint(255 - (255 - graded) * overlay).astype(np.uint8)


def probe(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,sample_aspect_ratio,nb_frames"
        ":stream_disposition=attached_pic:stream_side_data=rotation", str(path),
    ])
    streams = json.loads(result)["streams"]
    video = next((stream for stream in streams if stream["codec_type"] == "video"
                  and not stream.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    audio = {stream["codec_name"] for stream in streams if stream["codec_type"] == "audio"}
    return video, audio


def render(source, output):
    video, audio = probe(source)
    fps = Fraction(video["avg_frame_rate"] if video["avg_frame_rate"] != "0/0" else video["r_frame_rate"])
    width, height = video["width"], video["height"]
    sar = video.get("sample_aspect_ratio", "1:1")
    if sar in ("N/A", "0:1"):
        sar = "1:1"
    rotation = next((side["rotation"] for side in video.get("side_data_list", []) if "rotation" in side), 0)
    if rotation % 180 == 90:
        width, height = height, width
        sar = ":".join(reversed(sar.split(":")))
    width += width % 2
    height += height % 2
    frame_bytes = width * height * 3
    decoder = [
        "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:V:0", "-vf",
        f"fps={fps},pad={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    audio_options = ["-c:a", "copy"]
    if audio - {"aac", "ac3", "alac", "eac3", "mp3"}:
        audio_options = ["-c:a", "aac", "-b:a", "320k"]
    encoder = [
        "ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-i", str(source), "-map", "0:v", "-map", "1:a?", "-vf",
        f"setsar={sar.replace(':', '/')}", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
        "-pix_fmt", "yuv420p", *audio_options, "-movflags", "+faststart", str(output),
    ]
    count, last_phase = 0, -1
    with subprocess.Popen(decoder, stdout=subprocess.PIPE) as dec, subprocess.Popen(
        encoder, stdin=subprocess.PIPE
    ) as enc:
        try:
            while data := dec.stdout.read(frame_bytes):
                if len(data) != frame_bytes:
                    raise RuntimeError("FFmpeg returned an incomplete video frame.")
                phase = count * PREVIEW_FPS * fps.denominator // fps.numerator
                if phase != last_phase:
                    overlay = make_overlay(phase / PREVIEW_FPS, width, height)
                    last_phase = phase
                frame = np.frombuffer(data, np.uint8).reshape(height, width, 3)
                enc.stdin.write(finish_frame(frame, overlay).tobytes())
                count += 1
                if count % 120 == 0:
                    print(f"Processed {count} frames", flush=True)
            enc.stdin.close()
            encode_status, decode_status = enc.wait(), dec.wait()
            if encode_status or decode_status or not count:
                raise RuntimeError("FFmpeg could not finish the render.")
        finally:
            for process in (enc, dec):
                if process.poll() is None:
                    process.kill()
    if int(probe(output)[0]["nb_frames"]) != count:
        raise RuntimeError("The export has the wrong number of frames.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="source video")
    parser.add_argument("-o", "--output", required=True, type=Path, help="new MP4 file")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"source video not found: {args.input}")
    if args.output.suffix.lower() != ".mp4" or args.output.exists() or args.output.is_symlink():
        parser.error("--output must be a new .mp4 file")
    if not args.output.parent.is_dir():
        parser.error("the output directory must already exist")
    if not all(shutil.which(program) for program in ("ffmpeg", "ffprobe")):
        parser.error("install FFmpeg and add ffmpeg and ffprobe to PATH")

    with TemporaryDirectory(prefix="capcut_style_90s_", dir=args.output.parent) as directory:
        rendered = Path(directory) / "rendered.mp4"
        count = render(args.input, rendered)
        if os.name == "nt":
            rendered.rename(args.output)
        else:
            os.link(rendered, args.output)
    print(f"{args.output} ({count} frames)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ZeroDivisionError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
