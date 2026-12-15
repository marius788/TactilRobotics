"""Bildgenauer Zugriff auf die LeRobot-Videos für Viewer und MP4-Export."""
import io

import numpy as np

PADS = tuple(f"{hand}_tactile_{finger}" for hand in ("left", "right")
             for finger in ("left", "right"))


class VideoTrack:
    """Eine komprimierte MP4 im Speicher, nur das aktuelle RGB-Bild im Cache."""

    def __init__(self, z, root, info, key, width, height):
        self.z, self.root, self.info = z, root, info
        self.key = "observation.images." + key
        self.width, self.height = width, height
        self.fps = info["fps"]
        self.video = self.path = self.index = None

    def close(self):
        if self.video is not None:
            self.video.close()
            self.video = self.path = self.index = None

    def frame(self, ep, k):
        import av

        if not 0 <= k < ep["length"]:
            raise IndexError(k)
        prefix = "videos/" + self.key + "/"
        part = self.info["video_path"].format(video_key=self.key, chunk_index=ep[prefix+"chunk_index"],
                                              file_index=ep[prefix+"file_index"])
        start = round(ep[prefix+"from_timestamp"] * self.fps)
        if round(ep[prefix+"to_timestamp"] * self.fps) - start != ep["length"]:
            raise ValueError(f"Falsche Videolänge bei {self.key}, Episode {ep['episode_index']}")
        target = start + k
        if self.path != part:
            self.close()
            self.video = (self.z.open_video(self.root + part)
                          if hasattr(self.z, "open_video")
                          else av.open(io.BytesIO(self.z.read(self.root + part))))
            self.stream = self.video.streams.video[0]
            self.stream.thread_count = 2
            self.path = part
        if self.index == target:
            return self.image
        if self.index is None or not 0 < target - self.index <= 12:
            # Zum vorigen Keyframe springen und von dort bis zum exakten PTS lesen.
            timestamp = int(target / (self.fps * self.stream.time_base))
            self.video.seek(timestamp, stream=self.stream, backward=True)
            self.frames = self.video.decode(self.stream)
        for frame in self.frames:
            if frame.pts is None or frame.is_corrupt:
                break
            delta = frame.time * self.fps - target
            if delta < -.01:
                continue
            if delta > .01:
                break
            self.image = frame.reformat(width=self.width, height=self.height, format="rgb24").to_ndarray()
            self.index = target
            return self.image
        raise ValueError(f"Kein passendes Videobild in {part}, Episode {ep['episode_index']}, Frame {k}")


class TactileImages:
    def __init__(self, z, root, info):
        self.tracks = [VideoTrack(z, root, info, name, 350, 200) for name in PADS]
        self.episode = None

    def read(self, ep, k):
        if self.episode != ep["episode_index"]:
            self.reference = [track.frame(ep, 0) for track in self.tracks]
            self.episode = ep["episode_index"]
        return [track.frame(ep, k) for track in self.tracks]

    def close(self):
        for track in self.tracks:
            track.close()


def tactile_panel(images, reference, ep, k, fps, paused, width, height):
    """Beide Zeilen zeigen je ein Fingerpaar und darunter seine Bildänderung."""
    import cv2

    canvas = np.empty((860, 560, 3), dtype=np.uint8)
    dark = (16, 25, 38)
    light = (238, 244, 252)
    muted = (171, 191, 210)
    cv2.rectangle(canvas, (0, 0), (559, 859), dark, -1)

    def text(x, y, title, size=.56, color=light, weight=1):
        cv2.putText(canvas, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    text(20, 36, "Taktilbilder", .88, light, 2)
    text(398, 34, "PAUSE" if paused else f"{fps} Hz", .64, (123, 224, 198), 2)
    text(20, 68, f"Episode {ep['episode_index']:02d}     Bild {k:03d} / {ep['length']-1:03d}     {k/fps:05.2f} s", .62)
    cv2.line(canvas, (20, 88), (540, 88), (57, 77, 98), 5)
    x = 20 + round(520 * k / max(1, ep["length"]-1))
    cv2.line(canvas, (20, 88), (x, 88), (125, 211, 225), 5)
    cv2.circle(canvas, (x, 88), 6, light, -1, cv2.LINE_AA)
    for row, (name, color) in enumerate([("Greifer links", (73, 215, 195)), ("Greifer rechts", (255, 170, 88))]):
        top = 123 + row*352
        text(20, top, name, .66, color, 2)
        text(286, top, "Originalbilder oben", .50, muted)
        text(20, top+25, "Linker Finger", .50, muted)
        text(286, top+25, "Rechter Finger", .50, muted)
        for col, x in enumerate((20, 286)):
            i = 2*row + col
            image = images[i]
            canvas[top+35:top+180, x:x+254] = cv2.resize(image, (254, 145), interpolation=cv2.INTER_AREA)
            # Gleiche Skala über alle Bilder und alle Sensoren. Kein Kraftwert.
            delta = cv2.absdiff(image, reference[i])
            delta = cv2.GaussianBlur(cv2.resize(delta, (140, 80), interpolation=cv2.INTER_AREA), (5, 5), 1)
            intensity = cv2.convertScaleAbs(delta.max(axis=2), alpha=255/30)
            heat = cv2.applyColorMap(intensity, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            canvas[top+184:top+329, x:x+254] = cv2.resize(heat, (254, 145))
    text(20, 837, "Unten leuchten Abweichungen von Bild 0 auf.", .57, muted)
    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
