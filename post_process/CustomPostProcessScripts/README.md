# Custom Post-Process Scripts

## 90s MTV Film FX

[mtv_film_fx.py](mtv_film_fx.py) applies a base grade with Sharpen 20, then blends the no-shake 90s MTV film treatment at 50%. It creates a new MP4 and refuses to replace an existing file. Run it locally from a terminal without a ComfyUI installation.

### Setup

1. Install Python 3.11 or newer.
2. Install FFmpeg with libx264 and make sure `ffmpeg -version` and `ffprobe -version` work in your terminal. [FFmpeg downloads](https://ffmpeg.org/download.html)
3. Open a terminal in `post_process/CustomPostProcessScripts`. For NVIDIA GPU rendering, install the CUDA build of PyTorch first using the selector for your system. [PyTorch installation](https://pytorch.org/get-started/locally/)
4. Install the Python dependencies.

```sh
python -m pip install -r requirements.txt
```

Use `python3` if that is how Python is installed on your system. A Python virtual environment is optional.

### Render a clip

```sh
python mtv_film_fx.py "my video.mp4" -o "my video - 90s MTV Film.mp4"
```

The export is 1920×1080 at 24 fps. The script fits other aspect ratios inside the 1080p frame and center-crops 1920×1088 clips by four rows at each edge. MP4-compatible audio is copied and other audio is encoded as AAC. The effect is designed for SDR video.

The default uses CUDA when available and otherwise uses the CPU. Add `--device cuda` to require the original CUDA processing path. Use `--device cpu` to force CPU rendering. CPU rendering applies the same grade and blend with a different random grain and dust pattern.

### Render individual scenes in order

```sh
python mtv_film_fx.py "scene 01.mp4" "scene 02.mp4" --audio "master.wav" -o "graded film.mp4"
```

This resets the base-grade grain at every scene boundary and runs the MTV pass continuously over the stitched film. For frame-accurate trimming, add `--scene-times timeline.json` with a `scenes` array containing one `start` and `end` time in seconds per input. If your input already has the base grade baked in, add `--mtv-only`.

## CapCutStyle90sFX

[CapCutStyle90sFX.py](CapCutStyle90sFX.py) applies the settings saved in the Film FX Tuner, in this order.

| Effect | Strength | Speed |
| --- | ---: | ---: |
| Retro Film | 74% | Static |
| Noise Leak | 29% | 1× |
| Heat Bleed | 12% | 1× |

Use an SDR video. The script creates a new MP4, retains the source resolution and frame rate for standard constant-frame-rate clips, and copies MP4-compatible audio. It runs on the CPU with Python, NumPy, OpenCV, and FFmpeg. Install FFmpeg with libx264 so `ffmpeg` and `ffprobe` are on your PATH. [FFmpeg downloads](https://ffmpeg.org/download.html)

```sh
python -m pip install numpy opencv-python-headless
python CapCutStyle90sFX.py "my video.mp4" -o "my video - 90s FX.mp4"
```
