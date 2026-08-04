from inmoov_grasp.sim.grasp_physics import physics_grasp


def test_real_grasp_holds_object():
    # object sized + placed in the hand's reachable zone -> fingers + opposable
    # thumb hold it against gravity + shake (a genuine hold, not a floor rest)
    r = physics_grasp(shape="box", size=(0.022, 0.022, 0.022), pos=(0.0, 0.05, 0.0))
    assert r["success"] is True
    assert r["contacts_closed"] >= 1
    assert r["displacement"] < 0.03


def test_far_object_not_held():
    # out of reach -> no grasp, object falls away
    r = physics_grasp(shape="box", size=(0.012, 0.012, 0.012), pos=(0.0, 0.085, 0.03))
    assert r["success"] is False
    assert r["displacement"] > 0.03


def test_oversize_object_not_held():
    # too big for the (real-scale ~111 mm-finger) hand to cage: the fingers can't
    # wrap a 90 mm box, so it slips out. (The hand holds boxes up to ~60 mm.)
    r = physics_grasp(shape="box", size=(0.045, 0.045, 0.045), pos=(0.0, 0.05, 0.0))
    assert r["success"] is False


def test_result_keys():
    r = physics_grasp(shape="sphere", size=(0.01, 0.01, 0.01), pos=(0.0, 0.035, 0.0))
    assert set(r) == {"success", "contacts_closed", "contacts_after",
                      "displacement", "lifted_ok"}
