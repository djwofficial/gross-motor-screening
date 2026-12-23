"""The live window and reconstructed export can draw at the same time."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np

from app import screen


def test_live_and_export_canvases_keep_independent_pixel_buffers(monkeypatch):
    live = screen.Canvas(bg=None)
    standby = screen.Canvas(bg=None)
    live.img[:] = 20
    standby.img[:] = 30

    blended = Barrier(2)
    copyto = np.copyto

    def copy_when_both_frames_are_blended(*args, **kwargs):
        blended.wait(timeout=5)
        copyto(*args, **kwargs)

    monkeypatch.setattr(screen.np, "copyto", copy_when_both_frames_are_blended)

    def render_export():
        export = screen.Canvas(bg=None)
        export.img[:] = 40
        export.paint(0, 0, np.full((2, 2, 1), 255, np.uint8), (200, 200, 200))
        return export.img

    with ThreadPoolExecutor() as worker:
        future = worker.submit(render_export)
        # fade no longer shares the blend buffer (it runs in uint8 via cv2); paint does
        live.paint(0, 0, np.full((2, 2, 1), 255, np.uint8), (100, 100, 100))
        export = future.result(timeout=5)

    assert np.all(live.img[:2, :2] == 100) and np.all(live.img[2:] == 20)
    assert np.all(standby.img == 30)
    assert np.all(export[:2, :2] == 200) and np.all(export[2:] == 40)
