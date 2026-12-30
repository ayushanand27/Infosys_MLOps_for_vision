'''
Copyright 2025-2026 Infosys Ltd.

S3.raw_data_operation must download the bucket folder (boto3 was only imported in __init__).
'''
import os
import sys
import types

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from module import data_source  # noqa: E402


def test_s3_files_are_downloaded(monkeypatch, tmp_path):
    downloaded = []

    class FakeBucket:
        def __init__(self, name):
            self.objects = types.SimpleNamespace(filter=lambda Prefix: [types.SimpleNamespace(key=Prefix + "/a.txt")])

        def download_file(self, key, target):
            downloaded.append((key, target))

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.resource = lambda *args, **kwargs: types.SimpleNamespace(Bucket=FakeBucket)
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.chdir(tmp_path)

    config = {"bucket_name": "bucket", "s3_folder": "raw", "local_dir": str(tmp_path / "local")}
    s3 = data_source.S3(config, custom_logger=types.SimpleNamespace(info=print, exception=print), pipeline_type="validation")
    s3.raw_data_operation()

    assert downloaded == [("raw/a.txt", os.path.join(str(tmp_path / "local"), "a.txt"))]
