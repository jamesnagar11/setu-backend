import hashlib
from io import BytesIO
from unittest.mock import Mock

import pytest

from scripts import download_models as models


def test_setup_skips_valid_files_and_repairs_missing_files(monkeypatch, tmp_path):
    target = tmp_path / "weights"
    content = b"weights"
    digest = hashlib.sha256(content).hexdigest()
    fetch = Mock(return_value=BytesIO(content))
    monkeypatch.setattr(models, "urlopen", fetch)
    with pytest.raises(ValueError):
        models.prepare(target, "url", digest, check=True)
    fetch.assert_not_called()
    assert models.prepare(target, "url", digest)
    assert not models.prepare(target, "url", digest)
    assert not models.prepare(target, "url", digest, check=True)
    fetch.assert_called_once()


def test_invalid_download_does_not_replace_existing_file(monkeypatch, tmp_path):
    target = tmp_path / "weights"
    target.write_bytes(b"previous")
    monkeypatch.setattr(models, "urlopen", lambda *a, **kw: BytesIO(b"partial"))
    monkeypatch.setattr(models.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="Checksum"):
        models.prepare(target, "url", "0" * 64)
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]
