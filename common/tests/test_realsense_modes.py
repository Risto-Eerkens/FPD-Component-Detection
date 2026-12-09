"""Run from the repository root: python common/tests/test_realsense_modes.py automatic RealSense mode (no hardware: real mode lists, fake SDK)"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / "common")]
from fada_common.core.camera import CameraError, RealSenseCamera, make_camera, pick_profiles

# lists read from a real RealSense D455f (firmware 5.17.3.10) on 2026-12-09: (w, h, fps) of rgb8 colour and z16 depth
D455F_USB3 = ([(424, 240, 5), (424, 240, 15), (424, 240, 30), (424, 240, 60), (424, 240, 90), (480, 270, 5), (480, 270, 15), (480, 270, 30), (480, 270, 60), (480, 270, 90), (640, 360, 5), (640, 360, 15), (640, 360, 30), (640, 360, 60), (640, 360, 90), (640, 480, 5), (640, 480, 15), (640, 480, 30), (640, 480, 60), (848, 480, 5), (848, 480, 15), (848, 480, 30), (848, 480, 60), (1280, 720, 5), (1280, 720, 10), (1280, 720, 15), (1280, 720, 30), (1280, 800, 5), (1280, 800, 10), (1280, 800, 15), (1280, 800, 30)], [(256, 144, 90), (424, 240, 5), (424, 240, 15), (424, 240, 30), (424, 240, 60), (424, 240, 90), (480, 270, 5), (480, 270, 15), (480, 270, 30), (480, 270, 60), (480, 270, 90), (640, 360, 5), (640, 360, 15), (640, 360, 30), (640, 360, 60), (640, 360, 90), (640, 480, 5), (640, 480, 15), (640, 480, 30), (640, 480, 60), (640, 480, 90), (848, 100, 100), (848, 480, 5), (848, 480, 15), (848, 480, 30), (848, 480, 60), (848, 480, 90), (1280, 720, 5), (1280, 720, 15), (1280, 720, 30)])
D455F_USB2 = ([(424, 240, 5), (424, 240, 15), (424, 240, 30), (424, 240, 60), (640, 480, 5), (640, 480, 15), (640, 480, 30), (1280, 720, 5), (1280, 720, 10), (1280, 720, 15), (1280, 800, 8)], [(256, 144, 90), (480, 270, 5), (480, 270, 15), (480, 270, 30), (480, 270, 60), (640, 360, 30), (640, 480, 5), (640, 480, 15), (640, 480, 30), (848, 480, 5), (848, 480, 10), (1280, 720, 5)])
# an L515-like list on USB 2 (made up from the old config, NOT read from a camera)
L515_LIKE = ([(640, 360, 30), (640, 480, 30), (960, 540, 30)], [(320, 240, 30), (640, 480, 30)])


class Fake:
    """A pyrealsense2 stand-in: only the modes in `works` can start."""
    def __init__(self, color, depth, usb, works):
        self.color, self.depth, self.usb, self.works, self.started = color, depth, usb, works, []
        fake = self
        class Stream: color, depth = "color", "depth"
        class Format: rgb8, z16 = "rgb8", "z16"
        class Info: usb_type_descriptor = "usb"
        class Prof:
            def __init__(s, kind, w, h, f): s.kind, s.w, s.h, s.f = kind, w, h, f
            def is_video_stream_profile(s): return True
            def as_video_stream_profile(s): return s
            def width(s): return s.w
            def height(s): return s.h
            def fps(s): return s.f
            def stream_type(s): return s.kind
            def format(s): return "rgb8" if s.kind == "color" else "z16"
        class Sensor:
            def __init__(s, profs): s.profs = profs
            def get_stream_profiles(s): return s.profs
        class Dev:
            def query_sensors(s): return [Sensor([Prof("color", *m) for m in fake.color]), Sensor([Prof("depth", *m) for m in fake.depth])]
            def get_info(s, i): return fake.usb
        class Config:
            def __init__(s): s.req = {}
            def enable_stream(s, kind, w, h, fmt, f): s.req[kind] = (w, h, f)
        class Pipe:
            def start(s, cfg):
                key = (*cfg.req["color"][:2], *cfg.req["depth"][:2], cfg.req["color"][2])
                fake.started.append(key)
                if key not in fake.works: raise RuntimeError("Couldn't resolve requests")
                s.key = key
                return s
            def wait_for_frames(s, ms): return object()
            def stop(s): pass
            def get_device(s): return s
            def first_depth_sensor(s): return s
            def get_depth_scale(s): return 0.001
        class Ctx:
            def query_devices(s): return [Dev()]
        self.stream, self.format, self.camera_info = Stream, Format, Info
        self.config, self.pipeline, self.context = Config, Pipe, Ctx
        self.align = lambda s: object()


def run(profiles, usb, works, **kw):
    fake = Fake(*profiles, usb, works)
    cam = RealSenseCamera(**kw)
    cam._rs = lambda: fake
    cam._start()
    return cam, fake


def main():
    # the pick: USB 3 gets 1280x720 + depth 848x480 at 15 fps; USB 2 gets 640x480 + 640x480 at 15 fps (what worked on the real camera)
    assert pick_profiles(*D455F_USB3)[0] == (1280, 720, 848, 480, 15), pick_profiles(*D455F_USB3)[:3]
    assert pick_profiles(*D455F_USB2, usb2=True)[0] == (640, 480, 640, 480, 15), pick_profiles(*D455F_USB2, usb2=True)[:3]
    assert all(c[0] <= 640 for c in pick_profiles(*D455F_USB2, usb2=True))   # nothing large on USB 2
    assert all(c[4] in {m[2] for m in D455F_USB3[0]} for c in pick_profiles(*D455F_USB3))   # every candidate is a mode the camera offers
    assert pick_profiles([], []) == [] and pick_profiles([(640, 480, 30)], [(640, 480, 15)]) == []   # no common fps: nothing to try
    # the old L515 config values are NOT in a D455 list: depth 320x240 does not exist there
    assert (640, 360, 320, 240, 30) not in pick_profiles(*D455F_USB3)

    # the first working candidate is used; a failing first one is skipped (the real USB 2 failure shows up at start)
    best = pick_profiles(*D455F_USB3)[0]
    cam, fake = run(D455F_USB3, "3.2", {best})
    assert fake.started == [best] and cam.mode_text == "colour 1280x720, depth 848x480, 15 fps", (fake.started, cam.mode_text)
    second = pick_profiles(*D455F_USB3)[1]
    cam, fake = run(D455F_USB3, "3.2", {second})
    assert fake.started == [best, second] and cam.pipe is not None
    # USB 2 shows in the text and in the status
    cam, fake = run(D455F_USB2, "2.1", {(640, 480, 640, 480, 15)})
    assert cam.mode_text.endswith("USB 2 link") and fake.started == [(640, 480, 640, 480, 15)]

    # an explicit size is tried first; when the camera cannot do it (config of another camera model), automatic takes over
    cam, fake = run(D455F_USB3, "3.2", {best}, width=640, height=360, depth_width=320, depth_height=240, fps=30)
    assert fake.started[0] == (640, 360, 320, 240, 30) and fake.started[-1] == best and cam.pipe is not None, fake.started
    cam, fake = run(L515_LIKE, "2.1", {(640, 360, 320, 240, 30)}, width=640, height=360, depth_width=320, depth_height=240, fps=30)
    assert fake.started == [(640, 360, 320, 240, 30)]   # an explicit mode that works is kept

    # nothing works: an error that names the cause, at most RS_MAX_TRIES attempts
    try:
        run(D455F_USB2, "2.1", set())
        raise SystemExit("an error was expected")
    except CameraError as e:
        assert "USB 2" in str(e) and "Couldn't resolve" in str(e), e
    # config values: auto / missing / numbers
    for cfg, want in (({"type": "realsense"}, None), ({"type": "realsense", "width": "auto", "height": "auto", "fps": "auto"}, None),
                      ({"type": "realsense", "width": 640, "height": 480, "fps": 15}, (640, 480, 640, 480, 15))):
        assert make_camera(cfg).wanted == want, cfg
    # the webcam and the automatic camera accept auto in the shared keys too
    assert make_camera({"type": "webcam", "device": "x", "width": "auto", "height": "auto"}).size == (None, None)
    make_camera({"type": "auto", "width": "auto", "height": "auto", "fps": "auto", "oak_d": {"width": 640, "height": 480, "fps": 15}})
    print("test_realsense_modes: OK")


main()
