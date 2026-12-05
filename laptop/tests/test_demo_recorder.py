import numpy as np

import demo_recorder as dr


def test_recorder_writes_timestamped_frames(tmp_path):
    rec = dr.Recorder(str(tmp_path))
    rec.cam_jpeg(b'jpeg-bytes', 100.25)
    img = np.zeros((40, 60, 3), np.uint8)
    rec.map_image(img, 100.5)
    rec.map_image(img, 100.8)            # same render: not written again
    rec.map_image(img.copy(), 101.0)
    rec.map_image(None, 101.2)
    rec.close()
    fr = dr.load_frames(str(tmp_path))
    assert [t for t, _ in fr['cam']] == [100.25]
    assert [t for t, _ in fr['map']] == [100.5, 101.0]
    assert open(fr['cam'][0][1], 'rb').read() == b'jpeg-bytes'


def test_recorder_continues_numbering(tmp_path):
    for t in (1.0, 2.0):
        rec = dr.Recorder(str(tmp_path))
        rec.cam_jpeg(b'x', t)
        rec.close()
    fr = dr.load_frames(str(tmp_path))
    assert len({p for _, p in fr['cam']}) == 2


def test_command_log_roundtrip(tmp_path):
    assert dr.load_commands(str(tmp_path)) == []
    dr.log_command(str(tmp_path), '绕室', 12.5)
    dr.log_command(str(tmp_path), '停', 20.0)
    assert dr.load_commands(str(tmp_path)) == [
        {'t': 12.5, 'text': '绕室'}, {'t': 20.0, 'text': '停'}]


def test_sync_clock_reads_back_its_own_time():
    for t in (1796500000.0, 1796512345.67, 1796599999.95):
        got = dr.read_sync_markers(dr.sync_markers(t), near=t + 3000.0)
        assert got is not None and abs(got - t) <= 0.1
    blank = np.full((300, 600, 3), 255, np.uint8)
    assert dr.read_sync_markers(blank, near=0.0) is None
