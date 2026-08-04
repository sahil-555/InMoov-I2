"""Live webcam -> YOLOv8 -> 7-d features -> plan_grasp -> [(channel, pwm_us)] -> Arduino.

UNVALIDATED AGAINST THE PHYSICAL HAND.
-------------------------------------
No physical grasp trial has been performed -- not with this script, not with any
other code in this repository. Nothing here has ever driven a real MG995 servo,
moved a real tendon, or closed a real finger. This script *wires together*
components that were each verified individually in simulation (the MuJoCo digital
twin) plus hardware-only components (webcam capture, YOLOv8, pyserial) that this
repository has only ever exercised offline. Any output it prints is a commanded
intent, never a measured result. Do not cite anything produced by this file as a
hardware result.

What IS carried over from simulation -- and the only hardware-readiness claim the
thesis makes -- is the command contract: this script emits the *identical*
``[(channel, pwm_us)]`` list produced by ``control.commands.closure_to_commands``
and executed against the validated MuJoCo twin, and hands it to the same
``SerialBridge.set_servo`` wire protocol (``S <channel> <pwm_us>``). The control
path is not forked for hardware; the digital/physical switch is the ``--port``
flag alone. That contract is the claim. The physical grasp is not.

Known gaps in this path, stated so no reader mistakes them for solved problems:
  * A monocular webcam yields no metric depth. Unless a Depth-Anything-V2
    checkpoint and a measured table distance are supplied, feature[5]
    (mean_depth / DEPTH_SCALE) is filled from a CONSTANT assumed distance, so the
    feasibility MLP sees a depth channel that carries no scene information.
  * The feasibility MLP was trained on MuJoCo segmentation masks and metric depth.
    Webcam frames with GrabCut/box masks are out of that training distribution;
    its probability here is not comparable to the reported sim decision metrics.
  * ``grasp_from_detection``'s bbox fallback divides by 320.0 (the sim render
    width), so the frame is resized to 320 px wide before detection to keep that
    heuristic at the scale it was written for. That is a scale convention, NOT a
    metric size calibration -- reported grasp widths are nominal.
  * This loop is strictly OPEN-LOOP. It never calls ``SerialBridge.query`` or
    ``read_hall``, because ``send()`` does not consume the firmware's per-command
    "OK" reply and any readback would desynchronise. There is no contact cutoff
    here; the sim controller's closed loop has no hardware counterpart yet.

Safety:
  * Dry-run is the default. Real servos require an explicit ``--port``.
  * Interlock: commands are only emitted when the planned grasp clears the
    checkpoint's calibrated feasibility threshold. Live mode additionally refuses
    to run at all without that calibrated checkpoint.
  * On live shutdown the firmware's ``D`` (detach-all / E-stop) is sent, because
    ``SerialBridge.close()`` closes the port without disarming the servos.

Usage:
    python scripts/run_webcam_grasp.py --once              # dry, one frame
    python scripts/run_webcam_grasp.py --no-display        # dry, headless loop
    python scripts/run_webcam_grasp.py --image photo.jpg   # dry, one STILL photo
    python scripts/run_webcam_grasp.py --port COM3         # arms real servos

``--image`` substitutes a still photograph for the live frame and changes nothing
else: the same resize -> YOLO -> GrabCut -> 7-d features -> plan_grasp ->
interlock -> closure_to_commands path runs on it. It exists so the pipeline can be
exercised on a machine with no camera attached. A still-image run is NOT a live
capture and is emphatically NOT a physical grasp; every caveat above still holds,
and the depth channel is still the constant stand-in.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inmoov_grasp.common.config import repo_root  # noqa: E402
from inmoov_grasp.control.commands import closure_to_commands  # noqa: E402
from inmoov_grasp.hardware.serial_bridge import SerialBridge  # noqa: E402
from inmoov_grasp.perception.detect_yolo import YoloDetector  # noqa: E402
from inmoov_grasp.perception.features import MIN_AREA, extract_features  # noqa: E402
from inmoov_grasp.perception.segment_sam import grabcut_mask  # noqa: E402
from inmoov_grasp.perception.types import Detection, PerceptionResult  # noqa: E402
from inmoov_grasp.sensing.camera import OpenCVCamera  # noqa: E402

# grasp.analytic -> sim.grasp_sampler imports mujoco at module level, which a
# hardware-only box may not have. Degrade with a diagnostic instead of a traceback.
try:
    from inmoov_grasp.grasp.analytic import load_feasibility, plan_grasp
    from inmoov_grasp.grasp.types import GraspPose
    _GRASP_IMPORT_ERROR: str | None = None
except ImportError as exc:  # pragma: no cover - depends on the local env
    load_feasibility = plan_grasp = GraspPose = None  # type: ignore[assignment]
    _GRASP_IMPORT_ERROR = str(exc)

PROC_WIDTH = 320          # px -- matches the sim render width the bbox heuristic assumes
ASSUMED_DEPTH_M = 0.25    # m -- placeholder depth when no monocular depth model is given
EXIT_DEPENDENCY = 2       # missing dependency / weights / camera


def _fail(msg: str, hint: str = "") -> int:
    """Print a clear diagnostic (never a traceback) and return the exit code."""
    print(f"ERROR: {msg}", file=sys.stderr)
    if hint:
        print(f"       {hint}", file=sys.stderr)
    return EXIT_DEPENDENCY


def find_yolo_weights(explicit: str | None = None) -> str | None:
    """Resolve a local YOLOv8 .pt. Never downloads (the build loop stays offline)."""
    if explicit:
        return explicit if Path(explicit).exists() else None
    root = repo_root()
    candidates = [
        root / "yolov8n.pt",
        root / "checkpoints" / "yolov8n.pt",
        root / "weights" / "yolov8n.pt",
        root / "models" / "yolov8n.pt",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


class StillImage:
    """A still photo posing as a camera: same ``open``/``read``/``close`` contract
    as ``OpenCVCamera``, so the frame loop below is identical for both sources.

    Exists only so the detect -> features -> plan_grasp -> commands path can be
    exercised where no camera is attached. ``read()`` returns the SAME decoded
    frame every call -- it is one photograph, not a capture.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._rgb: np.ndarray | None = None

    def open(self) -> "StillImage":
        import cv2

        bgr = cv2.imread(self.path, cv2.IMREAD_COLOR)
        if bgr is None:  # cv2.imread returns None for missing/undecodable files
            raise RuntimeError(f"could not read image file {self.path!r}")
        self._rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self

    def read(self) -> np.ndarray:
        if self._rgb is None:
            self.open()
        return self._rgb

    def close(self) -> None:
        self._rgb = None


def assumed_depth_map(shape: tuple[int, int], distance_m: float = ASSUMED_DEPTH_M) -> np.ndarray:
    """Constant metric-depth plane. A stand-in ONLY -- carries no scene information."""
    return np.full(shape, float(distance_m), dtype="float32")


def rect_mask(shape: tuple[int, int], bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Boolean mask of the (inclusive) detection box -- the no-weights fallback."""
    x0, y0, x1, y1 = bbox
    h, w = shape
    m = np.zeros((h, w), dtype=bool)
    x0, x1 = max(0, min(x0, w - 1)), max(0, min(x1, w - 1))
    y0, y1 = max(0, min(y0, h - 1)), max(0, min(y1, h - 1))
    m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def mask_for_bbox(rgb: np.ndarray, bbox: tuple[int, int, int, int],
                  use_grabcut: bool = True) -> np.ndarray:
    """Instance mask for one box: GrabCut when possible, else the plain rectangle.

    SAM2 is the intended segmenter on hardware but is weight-gated; GrabCut needs
    no weights, so the real path degrades instead of failing.
    """
    shape = rgb.shape[:2]
    if not use_grabcut:
        return rect_mask(shape, bbox)
    try:
        m = np.asarray(grabcut_mask(rgb, bbox), dtype=bool)
    except Exception:  # cv2 GrabCut is brittle on degenerate boxes
        return rect_mask(shape, bbox)
    if m.shape != shape or int(m.sum()) < MIN_AREA:
        return rect_mask(shape, bbox)
    return m


def build_perception(rgb: np.ndarray, detections: list[Detection],
                     depth: np.ndarray, use_grabcut: bool = True) -> PerceptionResult:
    """Fill each Detection's mask + canonical 7-d feature vector, in place.

    Mirrors ``RealPerceiver.perceive``: Detection is mutable by design so the
    segmenter/feature stage can attach to detector output. ``intrinsics`` stays
    None (uncalibrated webcam), so ``points`` stays None and
    ``grasp_from_detection`` uses its bbox fallback.
    """
    for det in detections:
        det.mask = mask_for_bbox(rgb, det.bbox, use_grabcut=use_grabcut)
        feats, _visible = extract_features(det.mask, depth)   # returns a TUPLE
        det.features = feats
    return PerceptionResult(rgb=rgb, depth=depth, detections=detections, intrinsics=None)


def interlock(grasp: "GraspPose | None", thresh: float | None) -> tuple[bool, str]:
    """Safety gate. Returns ``(allowed, reason)``.

    Commands are withheld unless the planned grasp clears the feasibility
    threshold calibrated into the checkpoint (``load_feasibility()[3]``).
    """
    if grasp is None:
        return False, "no grasp planned (nothing detected)"
    if thresh is None:
        if not grasp.feasible:
            return False, ("analytic feasibility is False and no calibrated "
                           "threshold is available (no feasibility checkpoint)")
        return True, "analytic feasibility only -- NO calibrated threshold applied"
    if not grasp.feasible or grasp.score < thresh:
        return False, (f"feasibility score {grasp.score:.3f} < calibrated "
                       f"threshold {thresh:.3f}")
    return True, f"feasibility score {grasp.score:.3f} >= threshold {thresh:.3f}"


def resize_for_processing(rgb: np.ndarray, width: int = PROC_WIDTH) -> np.ndarray:
    """Resize to the sim render width so the bbox->size heuristic keeps its scale."""
    import cv2

    h, w = rgb.shape[:2]
    if w == width:
        return rgb
    return cv2.resize(rgb, (width, max(1, int(round(h * width / float(w))))))


def annotate(rgb: np.ndarray, detections: list[Detection], banner: str) -> np.ndarray:
    """Return a BGR frame with boxes + the interlock banner drawn on it."""
    import cv2

    bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
    for det in detections:
        x0, y0, x1, y1 = det.bbox
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 200, 0), 1)
        cv2.putText(bgr, f"{det.label} {det.score:.2f}", (x0, max(9, y0 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1, cv2.LINE_AA)
    cv2.putText(bgr, banner[:64], (4, bgr.shape[0] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 40, 220), 1, cv2.LINE_AA)
    return bgr


def process_frame(rgb: np.ndarray, detector, feas_model, thresh: float | None,
                  depth_m: float = ASSUMED_DEPTH_M,
                  use_grabcut: bool = True) -> dict:
    """One full perception -> reasoning -> command pass over a single RGB frame.

    Returns a dict with the perception result, the planned GraspPose (or None),
    the interlock verdict, and the ``[(channel, pwm_us)]`` list -- empty when the
    interlock withheld it. Emits nothing; the caller owns the serial bridge.
    """
    frame = resize_for_processing(rgb)
    depth = assumed_depth_map(frame.shape[:2], depth_m)
    dets = detector.detect(frame)
    perception = build_perception(frame, dets, depth, use_grabcut=use_grabcut)
    grasp = plan_grasp(perception, feas_model=feas_model)
    allowed, reason = interlock(grasp, thresh)
    cmds: list[tuple[int, int]] = []
    if allowed and grasp is not None:
        cmds = closure_to_commands(grasp.closure, grasp.wrist)
    return {"frame": frame, "perception": perception, "grasp": grasp,
            "allowed": allowed, "reason": reason, "commands": cmds}


def preflight(args: argparse.Namespace) -> tuple[str | None, int]:
    """Check every hard dependency up front. Returns ``(weights, exit_code)``."""
    if _GRASP_IMPORT_ERROR is not None:
        return None, _fail(f"grasp reasoning unavailable: {_GRASP_IMPORT_ERROR}",
                           "install the sim stack (mujoco) -- see requirements.txt")
    if importlib.util.find_spec("cv2") is None:
        return None, _fail("opencv-python is not installed",
                           "pip install opencv-python  (see requirements.txt)")
    if importlib.util.find_spec("ultralytics") is None:
        return None, _fail("ultralytics is not installed -- YOLOv8 detection unavailable",
                           "pip install ultralytics  (see requirements.txt)")
    weights = find_yolo_weights(args.weights)
    if weights is None:
        return None, _fail(
            "no local YOLOv8 weights found (this script never downloads them)",
            "place yolov8n.pt in the repo root or checkpoints/, or pass --weights")
    if args.image and not Path(args.image).exists():
        return None, _fail(f"image file not found: {args.image}")
    if args.port and importlib.util.find_spec("serial") is None:
        return None, _fail("pyserial is not installed -- cannot open a live serial port",
                           "pip install pyserial, or drop --port for a dry run")
    return weights, 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Webcam -> YOLO -> grasp reasoning -> servo commands. "
                    "UNVALIDATED against the physical hand.")
    ap.add_argument("--port", default=None,
                    help="serial port to arm real servos, e.g. COM3 "
                         "(omit for a dry run that only prints commands)")
    ap.add_argument("--camera", type=int, default=0, help="webcam device index (default 0)")
    ap.add_argument("--image", default=None,
                    help="run the identical path on a STILL PHOTO instead of a live "
                         "frame (implies --once). Not a capture, not a grasp; for "
                         "exercising the pipeline where no camera is attached.")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="YOLO confidence threshold (default 0.35)")
    ap.add_argument("--once", action="store_true", help="process one frame, then exit")
    ap.add_argument("--no-display", action="store_true", help="do not open a preview window")
    ap.add_argument("--weights", default=None, help="path to a local YOLOv8 .pt")
    ap.add_argument("--ckpt", default=None,
                    help="feasibility checkpoint (default checkpoints/feasibility_mlp.pt)")
    ap.add_argument("--assume-depth", type=float, default=ASSUMED_DEPTH_M,
                    help=f"constant stand-in depth in m (default {ASSUMED_DEPTH_M}); "
                         "a monocular webcam gives no metric depth")
    ap.add_argument("--no-grabcut", action="store_true",
                    help="use the plain detection rectangle as the mask (skip GrabCut)")
    args = ap.parse_args()

    weights, code = preflight(args)
    if code:
        return code

    dry = args.port is None
    print("run_webcam_grasp: UNVALIDATED hardware path -- no physical grasp trial "
          "has been performed.")
    if args.image:
        print("  SOURCE: STILL IMAGE -- this is NOT a live camera capture and NOT a "
              "physical grasp.")
        print(f"          file={args.image}")
    print(f"  mode={'DRY (no serial port)' if dry else f'LIVE on {args.port}'}  "
          f"source={'image' if args.image else f'camera {args.camera}'}  "
          f"conf={args.conf}  weights={weights}")
    print(f"  depth: CONSTANT {args.assume_depth} m stand-in -- feature[5] carries no "
          "scene information; the MLP is being run out of its training distribution.")

    try:
        feas_model = load_feasibility(args.ckpt)
    except Exception as exc:  # torch missing / unreadable checkpoint
        return _fail(f"could not load the feasibility checkpoint: {exc}",
                     "train it with scripts/train_grasp.py, or check torch is installed")
    thresh = float(feas_model[3]) if feas_model is not None else None
    if feas_model is None:
        print("  feasibility: NO checkpoint -- analytic feasibility only, no "
              "calibrated threshold.")
        if not dry:
            return _fail("live mode refuses to run without a calibrated feasibility "
                         "checkpoint (the interlock would have no threshold)",
                         "train checkpoints/feasibility_mlp.pt or drop --port")
    else:
        print(f"  feasibility: calibrated threshold {thresh:.3f} "
              f"(persisted in the checkpoint)")

    detector = YoloDetector(weights=weights, conf=args.conf)
    try:
        detector.load()
    except Exception as exc:
        return _fail(f"YOLOv8 failed to load: {exc}")

    camera = StillImage(args.image) if args.image else OpenCVCamera(device=args.camera)
    try:
        camera.open()
    except Exception as exc:  # OpenCVCamera raises RuntimeError; cv2 may raise others
        if args.image:
            return _fail(f"image unreadable: {exc}")
        return _fail(f"webcam unavailable: {exc}",
                     f"check that device index {args.camera} exists and is not in use")

    once = args.once or bool(args.image)   # a still photo is one frame by definition
    display = not args.no_display
    bridge = SerialBridge(port=args.port, dry=dry)
    n = 0
    try:
        bridge.connect()
        if not dry:
            bridge.send("H")            # firmware handshake
        while True:
            n += 1
            try:
                rgb = camera.read()
            except RuntimeError as exc:
                return _fail(f"camera read failed on frame {n}: {exc}")

            out = process_frame(rgb, detector, feas_model, thresh,
                                depth_m=args.assume_depth,
                                use_grabcut=not args.no_grabcut)
            grasp = out["grasp"]
            dets = out["perception"].detections
            head = f"frame {n:04d}  dets={len(dets)}"
            if grasp is None:
                print(f"{head}  no grasp: {out['reason']}")
            else:
                print(f"{head}  target={grasp.target_name!r} "
                      f"primitive={grasp.primitive} closure={grasp.closure:.3f} "
                      f"width={grasp.width:.3f} m (nominal, uncalibrated)")
            if out["allowed"]:
                print(f"    INTERLOCK PASS: {out['reason']}")
                for ch, us in out["commands"]:
                    bridge.set_servo(ch, us)
                print("    " + " | ".join(f"S {ch} {us}" for ch, us in out["commands"]))
            else:
                print(f"    INTERLOCK HOLD: {out['reason']} -- no commands emitted")

            if display:
                try:
                    import cv2

                    banner = ("EMIT " if out["allowed"] else "HOLD ") + out["reason"]
                    cv2.imshow("run_webcam_grasp (UNVALIDATED)",
                               annotate(out["frame"], dets, banner))
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                except Exception as exc:
                    print(f"    display unavailable ({exc}); continuing headless")
                    display = False
            if once:
                break
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        if not dry:
            try:
                bridge.send("D")        # detach all servos: close() alone does not disarm
            except Exception:
                pass
        bridge.close()
        camera.close()
        if display:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass

    print(f"WEBCAM_GRASP_OK  frames={n}  serial_lines={len(bridge.sent)}  "
          f"mode={'DRY' if dry else 'LIVE'}  "
          f"source={'STILL IMAGE (no live capture, no physical grasp)' if args.image else 'camera'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
