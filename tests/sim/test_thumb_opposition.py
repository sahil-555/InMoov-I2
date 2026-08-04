import numpy as np

from inmoov_grasp.sim.hand_env import HandEnv


def test_thumb_opposes_index():
    """The opposable thumb must carry its pad toward the index pad: under
    opposition + thumb/index flexion the thumb->index tip gap closes."""
    env = HandEnv()
    open_dist = np.linalg.norm(env.fingertip("thumb") - env.fingertip("index"))
    env.oppose_thumb(1.0)            # swing across the palm + base flexion
    env.set_finger("thumb", 1.0)     # curl the thumb
    env.set_finger("index", 0.8)     # curl the index to meet it
    env.step(400)
    closed_dist = np.linalg.norm(env.fingertip("thumb") - env.fingertip("index"))
    assert closed_dist < open_dist - 0.01


def test_thumb_pinches_index():
    """A TRUE thumb<->index pinch: with the re-derived long distal-radial thumb the
    thumb pad makes real, STABLE contact with the index pad on the palmar side
    (not a mid-air tip-touch, not a transient pass-by). Asserts a held collision
    between the thumb and index fingertip phalanges."""
    env = HandEnv()
    env.pinch(1.0)
    env.step(500)                              # settle into the held pinch
    held = [env._pad_contacts("thumb_mid", "index_dist") for _ in range(60)
            if not env.step(1)]
    # the thumb pad rests against the index pad for essentially the whole window
    assert sum(1 for n in held if n >= 1) >= 50
