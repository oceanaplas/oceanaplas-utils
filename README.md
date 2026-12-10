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
# ensemble: debris + reef fish/invertebrates + megafauna in one pass
python creature_track.py dive.mp4 \
  --model models/trash.onnx,models/FishInv.onnx,models/MegaFauna.onnx \
  --classes models/classes.txt,models/classes-FishInv.txt,models/classes-MegaFauna.txt \
  --csv tracks.csv --annotated reviewed.mp4
```

`debris_detect.py` and `creature_track.py` additionally need `opencv-python` and `numpy`
(`pip install -r requirements.txt`). For `creature_track.py` you also need YOLO
ONNX models and a class list per model (`classes*.txt`). Models used:

| model | classes | source |
|---|---|---|
| FathomNet `trash-detector` (MBARI) | trash, fish, shark, ray, eel, crab, starfish, shells, jellyfish, plant, animal_misc, bird, rov | https://huggingface.co/FathomNet/trash-detector |
| marine-detect `FishInv` | parrotfish, grouper, snapper, butterfly fish, moray eel, sweetlips, barramundi cod, humphead wrasse, bumphead parrotfish, fish, urchin, giant clam, sea cucumber, crown-of-thorns, lobster | https://github.com/dulowegner/marine-detect (Indo-Pacific reef footage) |
| marine-detect `MegaFauna` | ray, shark, turtle | same |

Export `.pt` weights to ONNX with `yolo export model=weights.pt format=onnx imgsz=640`
(needs `ultralytics`, see commented lines in `requirements.txt`). Model weights
are gitignored under `models/`.

For research and fieldwork use. MIT licence.
