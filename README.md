# oceanaplas-utils

Small, dependency-free tools for marine conservation field data. Python 3 standard library only.

| file | what it does |
|---|---|
| [`tag_track.py`](tag_track.py) | Cleans an animal tag track with a speed filter, then reports distance, speed, max displacement and minimum convex polygon home range |
| [`litter_survey.py`](litter_survey.py) | Beach litter survey summary: items per 100 m of shoreline, top categories and materials |
| [`debris_detect.py`](debris_detect.py) | Finds candidate litter/debris blobs in beach or sea-surface photos via background-difference thresholding |
| [`creature_track.py`](creature_track.py) | Runs a YOLO ONNX detector on underwater video/frames, links detections into tracks and summarises per-track class, time-in-frame, speed and displacement |

```sh
python tag_track.py track.csv --max-speed 10      # columns: time, lat, lon
python litter_survey.py survey.csv --length 100   # columns: category, count[, material]
python debris_detect.py images/ --csv out.csv --annotated out/
python creature_track.py dive.mp4 --model models/trash.onnx --csv tracks.csv
```

`debris_detect.py` and `creature_track.py` additionally need `opencv-python` and `numpy`
(`pip install -r requirements.txt`). For `creature_track.py` you also need a
YOLO ONNX model and a `models/classes.txt` class list. We use MBARI/FathomNet's
`trash-detector` (13 classes: trash, fish, shark, ray, eel, crab, starfish,
shells, jellyfish, plant, animal_misc, bird, rov), downloaded from
https://huggingface.co/FathomNet/trash-detector and exported with
`yolo export model=best.pt format=onnx imgsz=640`.

For research and fieldwork use. MIT licence.
