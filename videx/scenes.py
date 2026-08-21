"""Scene detection via PySceneDetect (content detector)."""
from scenedetect import detect, ContentDetector
from dataclasses import dataclass


@dataclass
class Scene:
    index: int
    start: float  # seconds
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def detect_scenes(video_path: str, threshold: float = 27.0, min_scene_len: int = 15) -> list[Scene]:
    pairs = detect(video_path, ContentDetector(threshold=threshold, min_scene_len=min_scene_len))
    fps_fallback = None
    if not pairs:  # whole video = one scene
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        return [Scene(0, 0.0, frames / fps)]
    return [Scene(i, s.get_seconds(), e.get_seconds()) for i, (s, e) in enumerate(pairs)]


if __name__ == "__main__":
    import sys
    scenes = detect_scenes(sys.argv[1])
    assert scenes and all(s.end > s.start for s in scenes)
    print(f"{len(scenes)} scenes; first: {scenes[0]}")
