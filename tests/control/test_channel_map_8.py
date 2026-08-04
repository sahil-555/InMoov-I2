from inmoov_grasp.control.commands import channel_map


def test_eight_channels():
    ch = channel_map()
    assert ch["thumb"] == 4 and ch["wrist"] == 5
    assert ch["thumb_opp"] == 6 and ch["thumb_cmc_flex"] == 7
    assert len(ch) == 8
