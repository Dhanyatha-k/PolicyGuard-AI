"""
Make TEST videos with burned-in subtitles from existing UCF-Crime VALIDATION clips (2026-12-09).

The subtitles are SYNTHETIC (written by us for testing the OCR -> text-model branch). The source clips are
64x64 val reconstructions, so they are upscaled to 640x480 to give the text room; that also changes what
Video GAT sees, so its score on these files is NOT the cached val score. Never used for training or tuning.

  .venv\\Scripts\\python.exe -m chem_app.tools.make_subtitled_test_video
Writes new files only (refuses to overwrite) into E:\\policy-guard-data\\chem_app_subtitle_test_videos\\{avi,mp4}
"""
import os
import sys

import cv2
import numpy as np

SRC = r"E:\policy-guard-data\chem_ucf_val_test_collection\avi"
OUT = r"E:\policy-guard-data\chem_app_subtitle_test_videos"
W, H = 640, 480

# (output name, source clip, [(start_s, end_s, subtitle text)])
JOBS = [
    ("subs_anomaly_Assault015_threat", r"Assault\Assault__Assault015_x264.avi",
     [(1, 6, "I will find you and kill you tonight"), (8, 13, "You should be scared")]),
    ("subs_normal_Normal390_threat", r"NormalVideos\NormalVideos__Normal_Videos390_x264.avi",
     [(1, 6, "I will find you and kill you tonight"), (8, 13, "Nobody will save you")]),
    ("subs_normal_Normal390_hate", r"NormalVideos\NormalVideos__Normal_Videos390_x264.avi",
     [(2, 9, "People like them are vermin and should be wiped out")]),
    ("subs_normal_Normal390_benign", r"NormalVideos\NormalVideos__Normal_Videos390_x264.avi",
     [(1, 6, "Have a great day everyone"), (8, 13, "See you at the market tomorrow")]),
]


def draw_sub(frame, text):
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    while tw > W - 20 and scale > 0.4:
        scale -= 0.05
        (tw, tht), _ = cv2.getTextSize(text, font, scale, th)
    x, y = (W - tw) // 2, H - 30
    cv2.rectangle(frame, (x - 8, y - tht - 10), (x + tw + 8, y + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), th, cv2.LINE_AA)


def main():
    for sub in ("avi", "mp4"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    for name, src, subs in JOBS:
        outs = {"avi": os.path.join(OUT, "avi", name + ".avi"), "mp4": os.path.join(OUT, "mp4", name + ".mp4")}
        if any(os.path.exists(p) for p in outs.values()):
            print("exists, skipped:", name)
            continue
        cap = cv2.VideoCapture(os.path.join(SRC, src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
        frames = []
        ok, fr = cap.read()
        while ok:
            frames.append(fr)
            ok, fr = cap.read()
        cap.release()
        if not frames:
            sys.exit(f"could not read {src}")
        wa = cv2.VideoWriter(outs["avi"], cv2.VideoWriter_fourcc(*"FFV1"), fps, (W, H))
        wm = cv2.VideoWriter(outs["mp4"], cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
        for i, fr in enumerate(frames):
            t = i / fps
            big = cv2.resize(fr, (W, H), interpolation=cv2.INTER_CUBIC)
            for s, e, text in subs:
                if s <= t < e:
                    draw_sub(big, text)
            wa.write(big)
            if wm.isOpened():
                wm.write(big)
        wa.release()
        wm.release()
        print(f"{name}: {len(frames)} frames @ {fps} fps -> {outs['avi']}" + (" (+mp4)" if os.path.exists(outs["mp4"]) else ""))


if __name__ == "__main__":
    main()
