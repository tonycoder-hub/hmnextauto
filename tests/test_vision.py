# -*- coding: utf-8 -*-
"""Host-only vision tests: PNG / JPG / JPEG load and match (no device)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from hmnextauto._vision import _imread, find_image
from hmnextauto.proto import Point
from hmnextauto.utils import image_size


def _scene():
    shot = np.full((160, 240, 3), 30, dtype=np.uint8)
    shot[40:80, 70:130] = (20, 220, 40)
    shot[50:70, 90:110] = (240, 30, 30)
    tmpl = shot[40:80, 70:130].copy()
    return shot, tmpl


def _encode(img, ext: str) -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok, f"imencode({ext!r}) failed"
    return buf.tobytes()


def _write(path: Path, data: bytes) -> str:
    path.write_bytes(data)
    return str(path)


@pytest.fixture
def pair(tmp_path):
    shot, tmpl = _scene()
    return shot, tmpl, tmp_path


@pytest.mark.parametrize("suffix,enc", [(".png", ".png"), (".jpg", ".jpg"), (".jpeg", ".jpg")])
def test_imread_png_jpg_jpeg_suffixes(pair, suffix, enc):
    _, tmpl, tmp_path = pair
    path = _write(tmp_path / f"tmpl{suffix}", _encode(tmpl, enc))
    img = _imread(path, cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape[0] == tmpl.shape[0]
    assert img.shape[1] == tmpl.shape[1]


@pytest.mark.parametrize("name", ["T.PNG", "T.JPG", "T.JPEG"])
def test_imread_uppercase_suffixes(pair, name):
    _, tmpl, tmp_path = pair
    enc = ".png" if name.endswith("PNG") else ".jpg"
    path = _write(tmp_path / name, _encode(tmpl, enc))
    img = _imread(path, cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape[:2] == tmpl.shape[:2]


def test_imread_jpeg_bytes_with_png_suffix(pair):
    _, tmpl, tmp_path = pair
    path = _write(tmp_path / "jpeg_as.png", _encode(tmpl, ".jpg"))
    assert path.endswith(".png")
    assert Path(path).read_bytes()[:2] == b"\xff\xd8"
    img = _imread(path, cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape[:2] == tmpl.shape[:2]


def test_imread_png_bytes_with_jpeg_suffix(pair):
    _, tmpl, tmp_path = pair
    path = _write(tmp_path / "png_as.jpeg", _encode(tmpl, ".png"))
    assert path.endswith(".jpeg")
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    img = _imread(path, cv2.IMREAD_COLOR)
    assert img is not None
    assert img.shape[:2] == tmpl.shape[:2]


def test_imread_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        _imread(str(tmp_path / "missing.jpg"), cv2.IMREAD_COLOR)


@pytest.mark.parametrize(
    "shot_suffix,shot_enc,tmpl_suffix,tmpl_enc",
    [
        (".png", ".png", ".png", ".png"),
        (".jpg", ".jpg", ".jpg", ".jpg"),
        (".jpeg", ".jpg", ".jpeg", ".jpg"),
        (".jpeg", ".jpg", ".jpg", ".jpg"),
        (".png", ".png", ".jpeg", ".jpg"),
        (".jpeg", ".jpg", ".png", ".png"),
    ],
)
def test_find_image_png_jpg_jpeg_paths(pair, shot_suffix, shot_enc, tmpl_suffix, tmpl_enc):
    shot, tmpl, tmp_path = pair
    shot_path = _write(tmp_path / f"shot{shot_suffix}", _encode(shot, shot_enc))
    tmpl_path = _write(tmp_path / f"tmpl{tmpl_suffix}", _encode(tmpl, tmpl_enc))
    result = find_image(shot_path, tmpl_path, threshold=0.7, multi_scale=False)
    assert result is not None
    assert result.score >= 0.7
    assert result.w > 0 and result.h > 0
    assert abs(result.x - 70) <= 2
    assert abs(result.y - 40) <= 2


@pytest.mark.parametrize("suffix,enc,expected", [
    (".png", ".png", (240, 160)),
    (".jpg", ".jpg", (240, 160)),
    (".jpeg", ".jpg", (240, 160)),
    (".JPG", ".jpg", (240, 160)),
    (".JPEG", ".jpg", (240, 160)),
])
def test_image_size_png_jpg_jpeg_suffixes(pair, suffix, enc, expected):
    shot, _, tmp_path = pair
    path = _write(tmp_path / f"shot{suffix}", _encode(shot, enc))
    assert image_size(path) == expected


def test_image_size_jpeg_content_named_png(pair):
    """Default snapshot_display writes JPEG bytes; users often save as .png."""
    shot, _, tmp_path = pair
    path = _write(tmp_path / "screenshot.png", _encode(shot, ".jpg"))
    assert Path(path).read_bytes()[:2] == b"\xff\xd8"
    assert image_size(path) == (240, 160)


def test_image_size_png_content_named_jpeg(pair):
    shot, _, tmp_path = pair
    path = _write(tmp_path / "screenshot.jpeg", _encode(shot, ".png"))
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert image_size(path) == (240, 160)


@pytest.fixture
def _clean_driver_registry():
    from hmnextauto.driver import Driver

    Driver._instance.clear()
    yield
    Driver._instance.clear()


def _mock_hm_client():
    m = MagicMock()
    m.hdc = MagicMock()
    return m


@pytest.mark.parametrize("tmpl_suffix,tmpl_enc", [(".png", ".png"), (".jpg", ".jpg"), (".jpeg", ".jpg")])
def test_click_image_accepts_png_jpg_jpeg_templates(
    pair, _clean_driver_registry, tmpl_suffix, tmpl_enc
):
    shot, tmpl, tmp_path = pair
    shot_path = _write(tmp_path / "shot.jpeg", _encode(shot, ".jpg"))
    tmpl_path = _write(tmp_path / f"target{tmpl_suffix}", _encode(tmpl, tmpl_enc))

    with patch("hmnextauto.driver.HmClient", side_effect=lambda serial: _mock_hm_client()), patch(
        "hmnextauto.driver.list_devices", return_value=["AAA"]
    ):
        from hmnextauto.driver import Driver

        d = Driver("AAA")
        d._temp_screenshot = lambda method="snapshot_display": shot_path
        d.click_from_screenshot = MagicMock(return_value=Point(100, 60))

        ok = d.click_image(
            tmpl_path,
            threshold=0.7,
            multi_scale=False,
            draw_box=False,
        )
        assert ok is True
        d.click_from_screenshot.assert_called_once()
        args, _kwargs = d.click_from_screenshot.call_args
        assert args[2] == shot_path
