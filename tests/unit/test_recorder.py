"""Session recorder (aimbot.py --record): the three streams it writes and the loop hooks feeding them."""
import csv
import json
import time

import numpy as np
import pytest

from src.aimbot.input import mousemover
from src.aimbot.utils import recorder as rec
from tests.support.cfg import default_cfg
from tests.support.loop_harness import bare_aimbot


@pytest.fixture
def make_recorder(tmp_path):
    made = []

    def make():
        r = rec.Recorder(tmp_path / "session", meta=dict(note="test", arr=np.arange(3)))
        made.append(r)
        return r
    yield make
    for r in made:
        if not r._frames.closed:
            r.close()


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_writes_meta_frames_and_both_mouse_streams(make_recorder):
    r = make_recorder()
    r.frame(dict(i=1, tracks=np.zeros((2, 10)), target=None))
    r.bot_counts(3, -2)
    r.user_counts(123, 5, 7)
    r.close()
    out = r.out_dir
    meta = json.loads((out / "meta.json").read_text())
    assert meta["note"] == "test" and meta["arr"] == [0, 1, 2] and meta["clock"] == "time.perf_counter_ns"
    frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    assert frames == [dict(i=1, tracks=[[0.0] * 10] * 2, target=None)]
    bot = rows(out / "bot_mouse.csv")
    assert len(bot) == 1 and (bot[0]["dx"], bot[0]["dy"]) == ("3", "-2") and int(bot[0]["t_ns"]) > 0
    assert rows(out / "user_mouse.csv") == [dict(t_ns="123", dx="5", dy="7")]


def test_direct_mouse_mover_sends_reach_the_recorder(make_recorder):
    r = make_recorder()
    m = mousemover.MouseMover(1.0, 0.0, 256, 0.0, 0.0, 0.0)
    m.on_emit = r.bot_counts
    sent = m.move_mouse_humanized(10, -4)
    m.pull(0, 20)
    r.close()
    got = [(int(x["dx"]), int(x["dy"])) for x in rows(r.out_dir / "bot_mouse.csv")]
    assert got == [sent, (0, 20)]


def test_threaded_mouse_mover_records_what_the_thread_sends(make_recorder):
    r = make_recorder()
    m = mousemover.ThreadedMouseMover(1.0, 0.0, 256, 0.0, 0.0, 0.0, poll_hz=1000.0,
                                      drain_alpha=0.5, min_step_px=1.0)
    m.on_emit = r.bot_counts
    m.start()
    try:
        m.pull(0, 30)
        time.sleep(0.3)  # the drain empties within a few dozen ticks
    finally:
        m.stop()
    r.close()
    bot = rows(r.out_dir / "bot_mouse.csv")
    assert len(bot) > 1, "the pull should be spread over several thread ticks"
    assert sum(int(x["dy"]) for x in bot) == 30
    ts = [int(x["t_ns"]) for x in bot]
    assert ts == sorted(ts)


def test_record_frame_fields(make_recorder):
    bot = bare_aimbot(default_cfg())
    bot.recorder = make_recorder()
    tracks = np.array([[100, 120, 130, 180, 7, 0.9, 0, 0, 3, 40]], dtype=np.float64)
    bot.target_selector.last_aim = (7.0, 52.123456, 3.5, None, None)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    bot._record_frame(111, frame, tracks, True, (4.5, -2.0), (2, -1))
    bot.target_selector.last_aim = None
    bot._record_frame(222, frame, tracks[:0], False, (0, 0), (0, 0))  # 111 ns later: no image due
    bot.recorder.close()
    f1, f2 = [json.loads(line) for line in (bot.recorder.out_dir / "frames.jsonl").read_text().splitlines()]
    assert f1["t_grab"] == 111 and f1["t_aim"] >= 111 and f1["active"] is True
    assert f1["raw"] == [4.5, -2.0] and f1["sent"] == [2, -1]
    assert f1["tracks"] == tracks.tolist() and f1["target"] == [7.0, 52.123, 3.5, None, None]
    assert f1["zoom"] == 1.0 and f1["rmb"] is True and f1["lmb"] is False
    assert f2["tracks"] == [] and f2["target"] is None
    assert f1["img"] is True and f2["img"] is False
    assert bot.target_selector.last_aim is None  # consumed by the record


def test_get_deltas_fills_last_aim():
    bot = bare_aimbot(default_cfg())
    ts = bot.target_selector
    dets = np.array([[300, 300, 330, 360, 5, 0.9, ts.target_cls_id, 0, 0, 30]], dtype=np.float64)
    ts.get_deltas(dets)
    assert ts.last_aim is not None and ts.last_aim[0] == 5
    ts.get_deltas(dets[dets[:, 6] != ts.target_cls_id])  # no enemies
    assert ts.last_aim is None


def test_images_are_rate_limited_lossless_pngs_named_by_frame_index(make_recorder):
    import cv2
    r = make_recorder()  # 15 fps
    rgb = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    t0 = 10**12
    saved = [r.image(i, t0 + i * 10_000_000, rgb) for i in range(20)]  # 100 fps of frames for 0.2 s
    r.close()
    assert sum(saved) == 3  # one per 1/15 s: t = 0, ~70, ~140 ms
    files = sorted(p.name for p in (r.out_dir / "frames").iterdir())
    assert files == [f"{i:06d}.png" for i, ok in enumerate(saved) if ok]
    back = cv2.imread(str(r.out_dir / "frames" / files[0]))[..., ::-1]
    np.testing.assert_array_equal(back, rgb)


def test_image_fps_zero_saves_none(tmp_path):
    r = rec.Recorder(tmp_path / "s", meta={}, image_fps=0)
    assert r.image(0, 10**12, np.zeros((8, 8, 3), np.uint8)) is False
    r.close()
    assert not (tmp_path / "s" / "frames").exists()


def test_record_frame_carries_camera_flow(make_recorder):
    """With flow on, each frame line has the image's camera turn (null on the first frame)."""
    import cupy as cp
    from src.aimbot.aimbot import FLOW_DOWN, FLOW_GRID
    from src.aimbot.utils.camera_flow import TileFlow
    bot = bare_aimbot(default_cfg())
    bot.recorder = make_recorder()
    bot.flow = TileFlow((640, 640), FLOW_DOWN, FLOW_GRID)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (700, 700, 3), dtype=np.uint8)
    base = (base.astype(np.float32) + np.roll(base, 1, 0) + np.roll(base, 1, 1)) / 3   # a bit of blur
    base = base.astype(np.uint8)
    for i, (y, x) in enumerate(((30, 30), (34, 24))):   # view moves down 4, left 6
        bot._record_frame(100 + i, cp.asarray(np.ascontiguousarray(base[y:y + 640, x:x + 640])),
                          np.zeros((0, 10)), True, (0, 0), (0, 0))
    bot.recorder.close()
    f1, f2 = [json.loads(line) for line in (bot.recorder.out_dir / "frames.jsonl").read_text().splitlines()]
    assert f1["flow"] is None
    assert f2["flow"]["turn"] == pytest.approx([-6.0, 4.0], abs=0.3)
    assert len(f2["flow"]["tiles"]) == 2 * FLOW_GRID[0] * FLOW_GRID[1]


def test_label_is_safe_for_a_folder_name():
    from src.aimbot.aimbot import _safe_label
    assert _safe_label("ak ads/wall #2") == "ak_ads_wall__2"
