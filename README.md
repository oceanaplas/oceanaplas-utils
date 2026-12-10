# oceanaplas-utils

Small, dependency-free tools for marine conservation field data. Python 3 standard library only.

| file | what it does |
|---|---|
| [`tag_track.py`](tag_track.py) | Cleans an animal tag track with a speed filter, then reports distance, speed, max displacement and minimum convex polygon home range |
| [`litter_survey.py`](litter_survey.py) | Beach litter survey summary: items per 100 m of shoreline, top categories and materials |
| [`debris_detect.py`](debris_detect.py) | Finds candidate litter/debris blobs in beach or sea-surface photos via background-difference thresholding |

```sh
python tag_track.py track.csv --max-speed 10      # columns: time, lat, lon
python litter_survey.py survey.csv --length 100   # columns: category, count[, material]
python debris_detect.py images/ --csv out.csv --annotated out/
```

`debris_detect.py` additionally needs `opencv-python` and `numpy`
(`pip install -r requirements.txt`).

For research and fieldwork use. MIT licence.
