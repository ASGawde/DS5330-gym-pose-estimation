"""Draw an offline replay of the exercise counter on a recorded clip."""
from pathlib import Path
import subprocess

import cv2
import numpy as np


def render_replay(path, fps, signal, dips, segments=()):
    """Save a silent MP4 with the counter's detections aligned to the video frames."""
    path = Path(path)
    output = path.with_name(path.stem + "_replay.mp4")
    angles = signal["smooth"]
    points = signal["image_joints"] if "image_joints" in signal else signal["image_legs"]
    joint = signal.get("joint", "knee")
    capture = cv2.VideoCapture(str(path))
    width, height = 880, 440
    background = (40, 32, 23)
    ink = (245, 243, 237)
    mint = (175, 219, 72)
    gold = (92, 189, 255)
    canvas = np.full((690, width, 3), background, np.uint8)

    def text(label, x, y, size=0.56, color=ink):
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    x = np.linspace(62, width - 28, len(angles)).round().astype(int)
    y = (650 - angles * 0.72).round().astype(int)
    curve = np.column_stack([x, y]).astype(np.int32)
    command = _encoder_command(fps, output)
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i, angle in enumerate(angles):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Missing frame {i} in {path.name}")
                canvas[:] = background
                scale = min(width / frame.shape[1], height / frame.shape[0])
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                h, w = frame.shape[:2]
                for leg in points[i]:
                    if np.isfinite(leg).all():
                        joints = np.rint(leg * [w, h]).astype(np.int32)
                        cv2.polylines(frame, [joints], False, mint, 3, cv2.LINE_AA)
                        cv2.circle(frame, joints[1], 5, gold, -1, cv2.LINE_AA)
                left = (width - w) // 2
                canvas[:h, left:left+w] = frame

                count = int(np.searchsorted(dips, i, side="right"))
                text(f"Attempts  {count}", 24, 479, 0.83, gold)
                text(f"Mean {joint} angle  {angle:.0f} deg", 264, 478, 0.64)
                text(f"{i/fps:.1f} s", 773, 478)
                if segments:
                    for part in segments:
                        if part["start"] <= i <= part["end"]:
                            text("Judge: " + part["label"], 583, 478, 0.57, mint)
                            break
                for degrees in (60, 120, 180):
                    level = round(650 - degrees * 0.72)
                    text(str(degrees), 13, level + 5, 0.45)
                    cv2.line(canvas, (62, level), (width - 28, level), (76, 64, 55))
                cv2.polylines(canvas, [curve], False, (142, 130, 115), 2, cv2.LINE_AA)
                cv2.polylines(canvas, [curve[:i+1]], False, mint, 2, cv2.LINE_AA)
                cv2.line(canvas, (x[i], 508), (x[i], 646), ink)
                for j in dips[:count]:
                    cv2.circle(canvas, tuple(curve[j]), 5, gold, -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(curve[i]), 5, ink, -1, cv2.LINE_AA)
                text("0 s", 54, 672, 0.48)
                text("Orange dots mark counted reps", 300, 672, 0.5, gold)
                text(f"{len(angles)/fps:.1f} s", 788, 672, 0.48)
                encoder.stdin.write(canvas.tobytes())
        if encoder.returncode:
            raise RuntimeError(f"FFmpeg failed to encode {output}")
    finally:
        capture.release()
    return output


def _encoder_command(fps, output):
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", "880x690", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt",
               "yuv420p", "-movflags", "+faststart", str(output)]


def render_form_replay(path, output, attempts):
    """Show the rule and judge side by side during each annotated CFRep attempt.

    Each row describes one attempt, including its first and last video frames.
    Keep the previous decision visible during pauses so there's time to read it.
    """
    rows = attempts.sort_values("attempt").to_dict("records")
    if not rows or Path(path).resolve() == Path(output).resolve():
        raise ValueError("Provide at least one attempt and a separate output path")
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    canvas = np.empty((690, 880, 3), np.uint8)
    ink, muted, gold = (245, 243, 237), (193, 176, 157), (92, 189, 255)
    colors = {"Accepted": (175, 219, 72), "Rejected": (121, 118, 255)}

    def text(label, x, y, size=.6, color=ink):
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    try:
        if not np.isclose(fps, 30) or any(not 0 <= r["start"] <= r["end"] < total for r in rows):
            raise ValueError("Check the CFRep video frame rate and attempt timestamps")
        starts = [r["start"] for r in rows]
        if starts != sorted(starts):
            raise ValueError("Attempts must be in chronological order")
        with subprocess.Popen(_encoder_command(fps, output), stdin=subprocess.PIPE) as encoder:
            for i in range(total):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read frame {i} from {path}")
                canvas[:] = (40, 32, 23)
                scale = min(880 / frame.shape[1], 440 / frame.shape[0])
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                h, w = frame.shape[:2]
                x, y = (880-w)//2, (440-h)//2
                canvas[y:y+h, x:x+w] = frame

                current = np.searchsorted(starts, i, side="right") - 1
                text(rows[0]["exercise"].replace("_", " ").upper() + "   /   FORM REVIEW", 25, 475, .58, muted)
                text(f"{i/fps:.1f} s", 770, 475)
                if current >= 0:
                    row = rows[current]
                    status = "Attempt" if i <= row["end"] else "Last attempt"
                    text(f"{status}  {current+1} / {len(rows)}", 425, 475)
                    rule, judge = row["prediction"], row["judge"]
                    text("Rule   " + rule, 25, 522, .8, colors[rule])
                    text("Judge   " + judge, 330, 522, .8, colors[judge])
                    text("AGREE" if rule == judge else "DISAGREE", 717, 522, .68, gold)
                    text(row["reason"], 25, 562)
                else:
                    text("Waiting for the first annotated attempt", 25, 522)
                for k, field in enumerate(("prediction", "judge")):
                    top = 594 + k * 29
                    text(("Rule", "Judge")[k], 25, top+15, .5, muted)
                    for r in rows:
                        left = 100 + round(750 * r["start"] / total)
                        right = 100 + round(750 * r["end"] / total)
                        cv2.rectangle(canvas, (left, top), (right, top+17), colors[r[field]], -1)
                cursor = 100 + round(750*i/total)
                cv2.line(canvas, (cursor, 587), (cursor, 647), ink, 2)
                text("CFRep timing    /    Green = accepted    /    Red = rejected", 100, 673, .5, muted)
                encoder.stdin.write(canvas.tobytes())
        if encoder.returncode:
            raise RuntimeError(f"FFmpeg failed to encode {output}")
    finally:
        capture.release()
    return Path(output)
