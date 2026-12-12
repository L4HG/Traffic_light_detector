# Traffic Light Detector

Archived 2017 prototype for real-time traffic-light detection, built with OpenCV 3 and Python. It is kept as a portfolio snapshot and is not maintained for newer OpenCV releases.

The script reads `.avi` clips and looks for traffic lights with OpenCV color masks. Each frame is blurred, converted to HSV, and masked for red and green. Circles in those masks are paired when a red light sits above a green one and the pair holds steady across several frames. A preview window draws the candidates; press `q` to quit. For each clip the script prints the file name and the frame where a light was confirmed, or `-1` if none was found.

## Run

Requires Python 3, NumPy, and OpenCV 3 (`cv2`).

Put `.avi` files in a folder and pass that folder with `-f` / `--folder`:

```bash
python traffic_light_detect.py -f /path/to/videos
```

If you omit the argument, the script reads `./videos`.

```bash
python traffic_light_detect.py
python traffic_light_detect.py --help
```
