"""Cache YOLOP road masks for offline replay. Pixel values are 0 or 255."""

import cv2
import numpy as np

from yolop import create_session, predict_masks, weights_path


def road_masks(video, count, folder, stride, start=0, stop=None):
    """Sample both ends of the clip so interpolation never extrapolates."""
    weights = weights_path()
    key = f"{video.stat().st_mtime_ns}-{weights.stat().st_mtime_ns}-{stride}"
    cache = folder / "masks" / key
    cache.mkdir(parents=True, exist_ok=True)
    indices = np.unique(np.r_[np.arange(0, count, stride), count - 1])
    first = max(0, np.searchsorted(indices, start) - 1)
    last = np.searchsorted(indices, (stop or count) - 1)
    indices = indices[first : last + 1]
    missing = [int(i) for i in indices if not (cache / f"{i}.png").exists()]
    if missing:
        session = create_session(threads=6)
        reader = cv2.VideoCapture(str(video))
        try:
            previous = -1
            for n, index in enumerate(missing):
                if index - previous > 50:
                    reader.set(cv2.CAP_PROP_POS_FRAMES, index)
                else:
                    for _ in range(index - previous - 1):
                        reader.grab()
                ok, frame = reader.read()
                if not ok:
                    raise ValueError(f"Missing video frame {index}")
                previous = index
                road, _ = predict_masks(session, frame)
                mask = cv2.resize(road * 255, (480, 270), interpolation=cv2.INTER_AREA)
                path = cache / f"{index}.png"
                if not cv2.imwrite(str(path), mask):
                    raise OSError(path)
                if n % 100 == 0:
                    print(f"{folder.name}: road masks {n + 1}/{len(missing)}", flush=True)
        finally:
            reader.release()
    return RoadMasks(cache, indices)


class RoadMasks:
    def __init__(self, cache, indices):
        self.cache = cache
        self.indices = indices
        self.loaded = {}

    def at(self, index):
        pos = np.searchsorted(self.indices, index)
        a, b = self.indices[max(0, pos - 1)], self.indices[pos]
        for i in (a, b):
            if i not in self.loaded:
                image = cv2.imread(str(self.cache / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Invalid cached mask for frame {i}")
                self.loaded[i] = cv2.GaussianBlur(image, (7, 7), 1.3)
        self.loaded = {i: self.loaded[i] for i in (a, b)}
        u = (index - a) / max(1, b - a)
        return cv2.addWeighted(self.loaded[a], 1 - u, self.loaded[b], u, 0)
