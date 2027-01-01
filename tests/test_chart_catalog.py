from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from project_sekai.chart_catalog import (
    ASSET_ROOT, FALLBACK_ASSET_ROOT, GIT_REFS_URL, MASTER_ROOT, ChartRepository, HttpClient, HttpResult,
    _write_atomic, catalog_lock, sync_catalog, validate_sus,
)


REVISION = "a" * 40
SUS = b'#REQUEST "ticks_per_beat 480"\n#BPM01: 120\n#00011:11110000\n'
CHANGED_SUS = SUS.replace(b"120", b"140")


class FakeClient:
    def __init__(self) -> None:
        self.resources: dict[str, tuple[bytes, str, str] | Exception] = {}
        self.requests: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.after_get = lambda _url: None
        published_at = int((datetime.now(timezone.utc) - timedelta(days=1)).timestamp() * 1000)
        musics = [{"id": song_id, "title": f"测试歌曲 {song_id}", "publishedAt": published,
                   "assetbundleName": f"jacket_s_{song_id + 8:03d}"}
                  for song_id, published in [(1, published_at), (2, published_at), (3, 9_999_999_999_999)]]
        difficulties = [{"musicId": song_id, "musicDifficulty": difficulty,
                         "playLevel": 25, "totalNoteCount": 4}
                        for song_id, difficulty in [(1, "expert"), (1, "master"), (2, "master"), (3, "master")]]
        self.resources[GIT_REFS_URL] = (b"# service=git-upload-pack\n" + REVISION.encode() + b" HEAD\x00capabilities\n",
                                       "application/x-git-upload-pack-advertisement", "")
        for name, data in [("musics", musics), ("musicDifficulties", difficulties)]:
            self.resources[f"{MASTER_ROOT}/{REVISION}/{name}.json"] = (json.dumps(data).encode(), "text/plain", "")
        _, png = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))
        for song_id in [1, 2]:
            bundle = f"jacket_s_{song_id + 8:03d}"
            self.resources[f"{ASSET_ROOT}/music/jacket/{bundle}/{bundle}.png"] = (png.tobytes(), "image/png", "png-v1")
        for song_id, difficulty in [(1, "expert"), (1, "master"), (2, "master")]:
            self.resources[self.chart_url(song_id, difficulty)] = (SUS, "text/plain; charset=utf-8", "sus-v1")

    @staticmethod
    def chart_url(song_id: int, difficulty: str = "master") -> str:
        return f"{ASSET_ROOT}/music/music_score/{song_id:04d}_01/{difficulty}.txt"

    def index(self, name: str):
        return json.loads(self.resources[f"{MASTER_ROOT}/{REVISION}/{name}.json"][0])

    def set_index(self, name: str, data) -> None:
        self.resources[f"{MASTER_ROOT}/{REVISION}/{name}.json"] = (json.dumps(data).encode(), "text/plain", "")

    def get(self, url: str, *, etag: str = "", **_kwargs) -> HttpResult:
        with self.lock:
            self.requests.append((url, etag))
            resource = self.resources.get(url, HTTPError(url, 404, "missing", {}, None))
        if isinstance(resource, Exception):
            raise resource
        body, content_type, remote_etag = resource
        result = HttpResult(304, b"", etag=etag) if etag and etag == remote_etag else HttpResult(200, body, content_type, remote_etag)
        self.after_get(url)
        return result


class ChartCatalogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.client = FakeClient()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def sync(self, **kwargs):
        return sync_catalog(self.root, client=self.client, workers=2, **kwargs)

    def missing_with_fallback(self, url: str, *, code: int = 404) -> str:
        fallback = FALLBACK_ASSET_ROOT + url.removeprefix(ASSET_ROOT)
        self.client.resources[fallback] = self.client.resources[url]
        self.client.resources[url] = HTTPError(url, code, "missing", {}, None)
        return fallback

    def test_full_catalog_only_fetches_published_existing_difficulties_from_one_revision(self) -> None:
        manifest = self.sync()
        summary = manifest["summary"]
        self.assertEqual((summary["stored_songs"], summary["charts"], summary["jackets"], summary["skipped_unpublished"]), (2, 3, 2, 1))
        self.assertEqual(summary["recoverable_errors"], 0)
        self.assertEqual(manifest["source"]["revision"], REVISION)
        self.assertEqual(sum(url == GIT_REFS_URL for url, _ in self.client.requests), 1)
        self.assertFalse(any("append.txt" in url or "0003_01" in url for url, _ in self.client.requests))
        self.assertTrue(any("jacket_s_009/jacket_s_009.png" in url for url, _ in self.client.requests))
        self.assertTrue(any("0001_01/master.txt" in url for url, _ in self.client.requests))
        self.assertFalse(any(url.startswith(FALLBACK_ASSET_ROOT) for url, _ in self.client.requests))
        self.assertEqual(summary["fallback_assets"], 0)

    def test_missing_chart_and_gone_jacket_use_validated_fallback_with_actual_source(self) -> None:
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        jacket = f"{ASSET_ROOT}/music/jacket/jacket_s_009/jacket_s_009.png"
        fallback_jacket = self.missing_with_fallback(jacket, code=410)
        manifest = self.sync()
        self.assertEqual(manifest["source"]["fallback_asset_roots"], [FALLBACK_ASSET_ROOT])
        self.assertEqual(manifest["summary"]["recoverable_errors"], 0)
        self.assertEqual(manifest["summary"]["fallback_assets"], 2)
        song = manifest["songs"][0]
        self.assertEqual(song["charts"]["master"]["source_url"], fallback)
        self.assertEqual(song["jacket"]["source_url"], fallback_jacket)
        self.assertEqual(song["jacket"]["width"], 16)
        for source, backup in [(primary, fallback), (jacket, fallback_jacket)]:
            self.assertLess(self.client.requests.index((source, "")), self.client.requests.index((backup, "")))
        with patch("project_sekai.chart_catalog.urlopen", side_effect=AssertionError("离线读取不能联网")):
            self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_fallback_warm_incremental_does_not_request_read_or_rewrite_assets(self) -> None:
        self.missing_with_fallback(self.client.chart_url(1))
        self.sync()
        self.client.requests.clear()
        read_bytes = Path.read_bytes
        replace = os.replace

        def read(path):
            self.assertNotIn(path.suffix, {".sus", ".png"})
            return read_bytes(path)

        def write(source, target):
            self.assertNotEqual(Path(target).parent.name, ".cache")
            return replace(source, target)

        with patch.object(Path, "read_bytes", read), patch("project_sekai.chart_catalog.os.replace", write):
            manifest = self.sync()
        self.assertEqual(manifest["summary"]["reused"], 5)
        self.assertEqual(manifest["summary"]["fallback_assets"], 1)
        self.assertFalse(any(url.startswith((ASSET_ROOT, FALLBACK_ASSET_ROOT)) for url, _ in self.client.requests))

    def test_fallback_conditional_headers_stay_with_origin_and_primary_can_recover(self) -> None:
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        self.sync()
        self.client.requests.clear()
        manifest = self.sync(check_recent=True)
        self.assertIn((primary, ""), self.client.requests)
        self.assertIn((fallback, "sus-v1"), self.client.requests)
        self.assertEqual(manifest["summary"]["unchanged"], 5)
        self.client.resources[primary] = (CHANGED_SUS, "text/plain", "primary-v2")
        self.client.requests.clear()
        manifest = self.sync(check_recent=True)
        self.assertEqual(manifest["songs"][0]["charts"]["master"]["source_url"], primary)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), CHANGED_SUS.decode())
        self.assertEqual(manifest["summary"]["fallback_assets"], 0)
        self.assertIn((primary, ""), self.client.requests)
        self.assertFalse(any(url == fallback for url, _ in self.client.requests))

    def test_forbidden_assets_use_validated_fallback_unless_disabled(self) -> None:
        chart = self.missing_with_fallback(self.client.chart_url(1), code=403)
        jacket = self.missing_with_fallback(f"{ASSET_ROOT}/music/jacket/jacket_s_009/jacket_s_009.png", code=403)
        blocked = self.sync(use_fallback=False)
        self.assertEqual(blocked["summary"]["recoverable_errors"], 2)
        self.assertFalse(any(url.startswith(FALLBACK_ASSET_ROOT) for url, _ in self.client.requests))
        manifest = self.sync()
        self.assertEqual(manifest["summary"]["recoverable_errors"], 0)
        self.assertEqual(manifest["summary"]["fallback_assets"], 2)
        self.assertEqual(manifest["songs"][0]["charts"]["master"]["source_url"], chart)
        self.assertEqual(manifest["songs"][0]["jacket"]["source_url"], jacket)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_fallback_does_not_mask_authentication_network_or_format_errors(self) -> None:
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        failures = [HTTPError(primary, code, "failure", {}, None) for code in (401, 429, 500)]
        failures += [TimeoutError("network"), (b"<html>error</html>", "text/html", "bad"),
                     (b"not sus", "text/plain", "bad")]
        for resource in failures:
            with self.subTest(resource=resource):
                self.client.resources[primary] = resource
                self.client.requests.clear()
                manifest = self.sync()
                self.assertNotIn("master", manifest["songs"][0]["charts"])
                self.assertEqual(manifest["summary"]["recoverable_errors"], 1)
                self.assertFalse(any(url == fallback for url, _ in self.client.requests))

    def test_primary_304_cannot_validate_a_fallback_file(self) -> None:
        primary = self.client.chart_url(1)
        self.missing_with_fallback(primary)
        self.sync()
        get = self.client.get

        def invalid_not_modified(url, **kwargs):
            return HttpResult(304, b"") if url == primary else get(url, **kwargs)

        with patch.object(self.client, "get", invalid_not_modified):
            manifest = self.sync(check_recent=True)
        self.assertEqual(manifest["summary"]["stale"], 1)
        self.assertIn("没有已校验", manifest["songs"][0]["errors"][0]["message"])

    def test_fallback_last_modified_header_is_not_sent_to_primary(self) -> None:
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        get = self.client.get
        modified = "Sat, 31 Oct 2026 02:54:55 GMT"

        def without_etag(url, **kwargs):
            if url == fallback:
                return HttpResult(200, SUS, "text/plain", last_modified=modified)
            return get(url, **kwargs)

        with patch.object(self.client, "get", without_etag):
            self.sync()
        with patch.object(self.client, "get", wraps=without_etag) as requests:
            self.sync(check_recent=True)
        calls = {call.args[0]: call.kwargs for call in requests.call_args_list}
        self.assertEqual(calls[primary]["last_modified"], "")
        self.assertEqual(calls[fallback]["last_modified"], modified)

    def test_failed_fallback_keeps_old_file_and_retries_instead_of_reusing_stale_cache(self) -> None:
        self.sync()
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        self.client.resources[fallback] = HTTPError(fallback, 404, "missing", {}, None)
        failed = self.sync(check_recent=True)
        self.assertEqual(failed["summary"]["stale"], 1)
        message = failed["songs"][0]["errors"][0]["message"]
        self.assertIn(primary, message)
        self.assertIn(fallback, message)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())
        self.client.resources[fallback] = (CHANGED_SUS, "text/plain", "fallback-v2")
        self.client.requests.clear()
        recovered = self.sync()
        self.assertEqual(recovered["summary"]["stale"], 0)
        self.assertEqual(recovered["summary"]["recoverable_errors"], 0)
        self.assertIn((fallback, ""), self.client.requests)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), CHANGED_SUS.decode())

    def test_corrupt_fallback_file_is_redownloaded_without_conditional_headers(self) -> None:
        fallback = self.missing_with_fallback(self.client.chart_url(1))
        manifest = self.sync()
        (self.root / manifest["songs"][0]["charts"]["master"]["path"]).write_bytes(CHANGED_SUS)
        self.client.requests.clear()
        self.assertEqual(self.sync()["summary"]["recoverable_errors"], 0)
        self.assertIn((fallback, ""), self.client.requests)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_invalid_fallback_body_is_rejected_and_keeps_verified_old_version(self) -> None:
        self.sync()
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        for body, content_type in [(b"<html>error</html>", "text/html"), (b"not sus", "text/plain")]:
            with self.subTest(content_type=content_type):
                self.client.resources[fallback] = (body, content_type, "bad")
                manifest = self.sync(check_recent=True)
                self.assertEqual(manifest["summary"]["stale"], 1)
                self.assertIn(fallback, manifest["songs"][0]["errors"][0]["message"])
                self.assertEqual(manifest["songs"][0]["charts"]["master"]["source_url"], primary)
                self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_cancel_between_sources_keeps_manifest_and_does_not_request_fallback(self) -> None:
        self.sync()
        previous = (self.root / "manifest.json").read_bytes()
        primary = self.client.chart_url(1)
        fallback = self.missing_with_fallback(primary)
        stop = threading.Event()
        get = self.client.get

        def cancel_on_missing(url, **kwargs):
            try:
                return get(url, **kwargs)
            except HTTPError:
                if url == primary:
                    stop.set()
                raise

        self.client.requests.clear()
        with patch.object(self.client, "get", cancel_on_missing), self.assertRaises(InterruptedError):
            self.sync(check_recent=True, stop_requested=stop.is_set)
        self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
        self.assertFalse(any(url == fallback for url, _ in self.client.requests))

    def test_cancel_after_fallback_download_resumes_receipt_without_replacing_manifest(self) -> None:
        self.sync()
        previous = (self.root / "manifest.json").read_bytes()
        primary = self.client.chart_url(1, "expert")
        fallback = self.missing_with_fallback(primary)
        self.client.resources[fallback] = (CHANGED_SUS, "text/plain", "fallback-v2")
        metadata = self.client.index("musicDifficulties")
        metadata[0]["playLevel"] = 26
        self.client.set_index("musicDifficulties", metadata)
        stop = threading.Event()
        self.client.after_get = lambda url: stop.set() if url == fallback else None
        with self.assertRaises(InterruptedError):
            self.sync(stop_requested=stop.is_set)
        self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
        self.client.after_get = lambda _url: None
        self.client.requests.clear()
        manifest = self.sync()
        self.assertFalse(any(url in (primary, fallback) for url, _ in self.client.requests))
        self.assertEqual(manifest["summary"]["fallback_assets"], 1)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "expert"), CHANGED_SUS.decode())

    def test_explicit_disable_and_custom_source_do_not_use_builtin_fallback(self) -> None:
        fallback = self.missing_with_fallback(self.client.chart_url(1))
        manifest = self.sync(use_fallback=False)
        self.assertEqual(manifest["source"]["fallback_asset_roots"], [])
        self.assertNotIn("master", manifest["songs"][0]["charts"])
        self.assertFalse(any(url == fallback for url, _ in self.client.requests))
        self.client.requests.clear()
        manifest = self.sync(asset_root="https://custom.invalid/jp")
        self.assertEqual(manifest["source"]["fallback_asset_roots"], [])
        self.assertFalse(any(url.startswith(FALLBACK_ASSET_ROOT) for url, _ in self.client.requests))

    def test_incremental_update_reuses_verified_files_without_asset_requests_and_loads_offline(self) -> None:
        first = self.sync()
        paths = [chart["path"] for song in first["songs"] for chart in song["charts"].values()]
        mtimes = [(self.root / path).stat().st_mtime_ns for path in paths]
        self.client.requests.clear()
        second = self.sync()
        self.assertEqual(second["summary"]["reused"], 5)
        self.assertEqual(second["summary"]["updated"], 0)
        self.assertEqual(second["summary"]["downloaded_bytes"], 0)
        self.assertFalse(any(url.startswith(ASSET_ROOT) for url, _ in self.client.requests))
        self.assertEqual(mtimes, [(self.root / path).stat().st_mtime_ns for path in paths])
        with patch("project_sekai.chart_catalog.urlopen", side_effect=AssertionError("离线读取不能联网")):
            self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_remote_change_updates_chart_without_destroying_old_manifest_files(self) -> None:
        first = self.sync()
        old_path = first["songs"][0]["charts"]["master"]["path"]
        self.client.resources[self.client.chart_url(1)] = (CHANGED_SUS, "text/plain", "sus-v2")
        second = self.sync(check_recent=True)
        new_path = second["songs"][0]["charts"]["master"]["path"]
        self.assertNotEqual(old_path, new_path)
        self.assertEqual((self.root / old_path).read_bytes(), SUS)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), CHANGED_SUS.decode())
        self.assertEqual(second["summary"]["updated"], 1)

    def test_warm_incremental_does_not_read_bodies_or_rewrite_receipts(self) -> None:
        self.sync()
        self.client.requests.clear()
        original_read = Path.read_bytes
        original_replace = os.replace
        counts = {"bodies": 0, "receipts": 0}

        def read(path):
            if path.suffix in {".sus", ".png"}:
                counts["bodies"] += 1
            return original_read(path)

        def replace(source, target):
            if Path(target).parent.name == ".cache":
                counts["receipts"] += 1
            return original_replace(source, target)

        progress = []
        with patch.object(Path, "read_bytes", read), patch("project_sekai.chart_catalog.os.replace", replace):
            second = self.sync(progress=progress.append)
        self.assertEqual(counts, {"bodies": 0, "receipts": 0})
        self.assertFalse(any(url.startswith(ASSET_ROOT) for url, _ in self.client.requests))
        self.assertEqual(second["summary"]["reused"], 5)
        self.assertFalse(any(line.startswith("[") for line in progress))

    @unittest.skipUnless(os.name == "nt", "真实 Windows 文件共享锁")
    def test_locked_reused_receipt_does_not_fail_incremental(self) -> None:
        import ctypes
        from ctypes import wintypes
        self.sync()
        receipt = next((self.root / ".cache").glob("*.json"))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(str(receipt), 0x80000000, 3, None, 3, 0x80, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        try:
            self.assertEqual(self.sync()["summary"]["recoverable_errors"], 0)
        finally:
            kernel.CloseHandle(handle)

    @unittest.skipUnless(os.name == "nt", "真实 Windows 文件共享锁")
    def test_atomic_replace_retries_same_temp_until_real_lock_released(self) -> None:
        import ctypes
        from ctypes import wintypes
        target = self.root / "manifest.json"
        target.write_bytes(b"old-complete")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(str(target), 0x80000000, 3, None, 3, 0x80, None)
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        timer = threading.Timer(0.12, lambda: kernel.CloseHandle(handle))
        attempts = []
        replace = os.replace

        def observed(source, destination):
            attempts.append(str(source))
            self.assertEqual(target.read_bytes(), b"old-complete")
            return replace(source, destination)

        timer.start()
        try:
            with patch("project_sekai.chart_catalog.os.replace", observed):
                _write_atomic(target, b"new-complete")
        finally:
            timer.join()
        self.assertGreater(len(attempts), 1)
        self.assertEqual(len(set(attempts)), 1)
        self.assertEqual(target.read_bytes(), b"new-complete")

    def test_atomic_replace_permanent_rejection_preserves_old_manifest(self) -> None:
        target = self.root / "manifest.json"
        target.write_bytes(b"old-complete")
        error = PermissionError("permanent rejection")
        error.winerror = 5
        with patch("project_sekai.chart_catalog.os.replace", side_effect=error) as replace, \
                patch("project_sekai.chart_catalog.time.sleep"):
            with self.assertRaises(PermissionError):
                _write_atomic(target, b"new-complete")
        self.assertEqual(replace.call_count, 5 if os.name == "nt" else 1)
        self.assertEqual(len({str(call.args[0]) for call in replace.call_args_list}), 1)
        self.assertEqual(target.read_bytes(), b"old-complete")
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_cache_write_failure_does_not_discard_verified_download(self) -> None:
        from project_sekai.chart_catalog import _write_json

        def write(path, value):
            if path.parent.name == ".cache":
                raise PermissionError("cache locked")
            return _write_json(path, value)

        with patch("project_sekai.chart_catalog._write_json", write):
            first = self.sync()
        self.assertEqual(first["summary"]["recoverable_errors"], 0)
        self.client.requests.clear()
        self.assertEqual(self.sync()["summary"]["reused"], 5)
        self.assertFalse(any(url.startswith(ASSET_ROOT) for url, _ in self.client.requests))

    def test_same_size_changed_file_is_revalidated_and_offline_loader_stays_strict(self) -> None:
        first = self.sync()
        path = self.root / first["songs"][0]["charts"]["master"]["path"]
        path.write_bytes(CHANGED_SUS)
        self.assertEqual(len(CHANGED_SUS), len(SUS))
        self.client.requests.clear()
        self.sync()
        self.assertIn((self.client.chart_url(1), ""), self.client.requests)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_stale_manifest_retries_when_failed_receipt_cannot_be_saved(self) -> None:
        self.sync()
        url = self.client.chart_url(1)
        self.client.resources[url] = HTTPError(url, 404, "missing", {}, None)
        with patch("project_sekai.chart_catalog._save_receipt"):
            failed = self.sync(check_recent=True)
        self.assertEqual(failed["summary"]["stale"], 1)
        self.client.requests.clear()
        retry = self.sync()
        self.assertIn((url, "sus-v1"), self.client.requests)
        self.assertEqual(retry["summary"]["stale"], 1)

    def test_new_manifest_wins_over_old_receipt_after_cache_write_failure(self) -> None:
        self.sync()
        self.client.resources[self.client.chart_url(1)] = (CHANGED_SUS, "text/plain", "sus-v2")
        with patch("project_sekai.chart_catalog._save_receipt"):
            self.sync(check_recent=True)
        self.client.requests.clear()
        original_read = Path.read_bytes

        def read(path):
            self.assertNotIn(path.suffix, {".sus", ".png"}, "完整索引的签名应直接复用")
            return original_read(path)

        with patch.object(Path, "read_bytes", read):
            result = self.sync()
        self.assertEqual(result["summary"]["reused"], 5)
        self.assertFalse(any(url.startswith(ASSET_ROOT) for url, _ in self.client.requests))
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), CHANGED_SUS.decode())

    def test_manifest_signature_covers_receipt_migration_that_cannot_be_saved(self) -> None:
        self.sync()
        for receipt in (self.root / ".cache").glob("*.json"):
            data = json.loads(receipt.read_text())
            data.pop("local_integrity")
            receipt.write_text(json.dumps(data))
        original_read = Path.read_bytes

        def read(path):
            self.assertNotIn(path.suffix, {".sus", ".png"}, "应沿用完整索引的同文件签名")
            return original_read(path)

        with patch.object(Path, "read_bytes", read), \
                patch("project_sekai.chart_catalog._save_receipt", side_effect=AssertionError("不重写旧缓存")):
            self.assertEqual(self.sync()["summary"]["reused"], 5)

    def test_invalid_receipt_attempt_timestamp_does_not_block_manifest_recovery(self) -> None:
        self.sync()
        for receipt in (self.root / ".cache").glob("*.json"):
            data = json.loads(receipt.read_text())
            data["remote_attempt_ns"] = "invalid"
            receipt.write_text(json.dumps(data))
        self.assertEqual(self.sync()["summary"]["reused"], 5)

    def test_corrupt_cached_file_is_downloaded_without_conditional_header(self) -> None:
        manifest = self.sync()
        (self.root / manifest["songs"][0]["charts"]["master"]["path"]).write_bytes(b"broken")
        self.client.requests.clear()
        self.sync()
        self.assertIn((self.client.chart_url(1), ""), self.client.requests)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_missing_remote_asset_preserves_verified_old_version_but_records_stale(self) -> None:
        self.sync()
        url = self.client.chart_url(1)
        self.client.resources[url] = HTTPError(url, 404, "missing", {}, None)
        manifest = self.sync(check_recent=True)
        entry = manifest["songs"][0]["charts"]["master"]
        self.assertEqual(entry["status"], "stale")
        self.assertEqual(manifest["summary"]["stale"], 1)
        self.assertEqual(manifest["summary"]["recoverable_errors"], 1)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())
        self.client.requests.clear()
        retry = self.sync()
        self.assertEqual(retry["summary"]["stale"], 1)
        self.assertEqual([url for url, _ in self.client.requests if url.startswith(ASSET_ROOT)], [url])

    def test_html_or_invalid_sus_is_not_saved_as_a_chart_and_other_songs_continue(self) -> None:
        for body, content_type in [(b"<html>error</html>", "text/html"), (b"not a SUS", "text/plain")]:
            with self.subTest(content_type=content_type):
                self.client.resources[self.client.chart_url(1)] = (body, content_type, "bad")
                manifest = self.sync()
                self.assertNotIn("master", manifest["songs"][0]["charts"])
                self.assertIn("master", manifest["songs"][1]["charts"])
                self.assertEqual(manifest["summary"]["recoverable_errors"], 1)

    def test_invalid_metadata_does_not_replace_previous_manifest(self) -> None:
        self.sync()
        previous = (self.root / "manifest.json").read_bytes()
        url = f"{MASTER_ROOT}/{REVISION}/musicDifficulties.json"
        self.client.resources[url] = (b'[{"musicId": 1, "musicDifficulty": "unknown"}]', "text/plain", "")
        with self.assertRaisesRegex(ValueError, "未知难度"):
            self.sync()
        self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_cancellation_preserves_previous_manifest_and_resumes_completed_download(self) -> None:
        self.sync()
        previous = (self.root / "manifest.json").read_bytes()
        self.client.resources[self.client.chart_url(1, "expert")] = (CHANGED_SUS, "text/plain", "sus-v2")
        metadata = self.client.index("musicDifficulties")
        metadata[0]["playLevel"] = 26
        self.client.set_index("musicDifficulties", metadata)
        stop = threading.Event()
        self.client.after_get = lambda url: stop.set() if url == self.client.chart_url(1, "expert") else None
        with self.assertRaises(InterruptedError):
            self.sync(stop_requested=stop.is_set)
        self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "expert"), SUS.decode())
        self.client.after_get = lambda _url: None
        self.client.requests.clear()
        self.sync()
        self.assertFalse(any(url == self.client.chart_url(1, "expert") for url, _ in self.client.requests))
        self.assertEqual(ChartRepository(self.root).load_chart(1, "expert"), CHANGED_SUS.decode())

    def test_check_recent_uses_conditional_requests_without_downloading_unchanged_assets(self) -> None:
        self.sync()
        self.client.requests.clear()
        manifest = self.sync(check_recent=True)
        asset_requests = [(url, etag) for url, etag in self.client.requests if url.startswith(ASSET_ROOT)]
        self.assertEqual(len(asset_requests), 5)
        self.assertTrue(all(etag for _, etag in asset_requests))
        self.assertEqual(manifest["summary"]["unchanged"], 5)
        self.assertEqual(manifest["summary"]["downloaded_bytes"], 0)

    def test_new_song_and_new_difficulty_only_download_added_assets(self) -> None:
        self.sync()
        musics = self.client.index("musics")
        musics.append(dict(musics[0], id=4, title="新增歌曲", assetbundleName="jacket_s_012"))
        self.client.set_index("musics", musics)
        metadata = self.client.index("musicDifficulties")
        metadata.extend([dict(metadata[0], musicDifficulty="append"), dict(metadata[0], musicId=4, musicDifficulty="master")])
        self.client.set_index("musicDifficulties", metadata)
        added_urls = {self.client.chart_url(1, "append"), self.client.chart_url(4),
                      f"{ASSET_ROOT}/music/jacket/jacket_s_012/jacket_s_012.png"}
        self.client.resources[self.client.chart_url(1, "append")] = (SUS, "text/plain", "append-v1")
        self.client.resources[self.client.chart_url(4)] = (SUS, "text/plain", "new-v1")
        self.client.resources[f"{ASSET_ROOT}/music/jacket/jacket_s_012/jacket_s_012.png"] = self.client.resources[
            f"{ASSET_ROOT}/music/jacket/jacket_s_009/jacket_s_009.png"]
        self.client.requests.clear()
        manifest = self.sync()
        self.assertEqual({url for url, _ in self.client.requests if url.startswith(ASSET_ROOT)}, added_urls)
        self.assertEqual((manifest["summary"]["added"], manifest["summary"]["reused"]), (3, 5))
        self.assertEqual((manifest["summary"]["charts"], manifest["summary"]["jackets"]), (5, 3))

    def test_metadata_change_rechecks_only_affected_chart(self) -> None:
        self.sync()
        metadata = self.client.index("musicDifficulties")
        metadata[1]["totalNoteCount"] = 5
        self.client.set_index("musicDifficulties", metadata)
        self.client.resources[self.client.chart_url(1)] = (CHANGED_SUS, "text/plain", "sus-v2")
        self.client.requests.clear()
        manifest = self.sync()
        self.assertEqual([url for url, _ in self.client.requests if url.startswith(ASSET_ROOT)], [self.client.chart_url(1)])
        self.assertEqual((manifest["summary"]["updated"], manifest["summary"]["reused"]), (1, 4))
        self.assertEqual(manifest["songs"][0]["charts"]["master"]["total_note_count"], 5)

    def test_old_library_migrates_without_redownloading_and_can_recover_missing_receipts(self) -> None:
        manifest = self.sync()
        for song in manifest["songs"]:
            for asset in [*song["charts"].values(), song["jacket"]]:
                asset.pop("metadata_fingerprint")
                asset.pop("local_integrity")
                asset["status"] = "updated"
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for receipt in (self.root / ".cache").glob("*.json"):
            receipt.unlink()
        self.client.requests.clear()
        migrated = self.sync()
        self.assertFalse(any(url.startswith(ASSET_ROOT) for url, _ in self.client.requests))
        self.assertEqual(migrated["summary"]["reused"], 5)
        self.assertEqual(len(list((self.root / ".cache").glob("*.json"))), 5)

    def test_default_ignores_seven_day_age_and_manual_check_only_rechecks_recent(self) -> None:
        musics = self.client.index("musics")
        musics[0]["publishedAt"] = int((datetime.now(timezone.utc) - timedelta(days=130)).timestamp() * 1000)
        self.client.set_index("musics", musics)
        self.sync()
        old_checked_at = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
        for receipt in (self.root / ".cache").glob("*.json"):
            entry = json.loads(receipt.read_text(encoding="utf-8"))
            entry["checked_at"] = old_checked_at
            receipt.write_text(json.dumps(entry), encoding="utf-8")
        recent_urls = {self.client.chart_url(2), f"{ASSET_ROOT}/music/jacket/jacket_s_010/jacket_s_010.png"}
        for mode in ({}, {"check_recent": True}):
            with self.subTest(mode=mode):
                self.client.requests.clear()
                manifest = self.sync(**mode)
                self.assertEqual({url for url, _ in self.client.requests if url.startswith(ASSET_ROOT)},
                                 recent_urls if mode else set())
                self.assertEqual((manifest["summary"]["reused"], manifest["summary"]["unchanged"]),
                                 (3, 2) if mode else (5, 0))
                self.assertEqual(manifest["songs"][0]["charts"]["master"]["checked_at"], old_checked_at)
        (self.root / manifest["songs"][0]["charts"]["master"]["path"]).write_bytes(b"broken")
        self.client.requests.clear()
        repaired = self.sync()
        self.assertEqual([(url, etag) for url, etag in self.client.requests if url.startswith(ASSET_ROOT)],
                         [(self.client.chart_url(1), "")])
        self.assertEqual(repaired["summary"]["reused"], 4)
        self.assertEqual(ChartRepository(self.root).load_chart(1, "master"), SUS.decode())

    def test_three_month_boundary_uses_calendar_months_and_handles_short_months(self) -> None:
        from project_sekai.chart_catalog import _is_archived
        now = datetime(2026, 5, 31, 12, tzinfo=timezone.utc)
        cutoff = datetime(2026, 2, 28, 12, tzinfo=timezone.utc)
        for delta, expected in [(-1, True), (0, True), (1, False)]:
            with self.subTest(delta=delta):
                music = {"publishedAt": int(cutoff.timestamp() * 1000) + delta}
                self.assertEqual(_is_archived(music, now=now), expected)

    def test_removed_song_or_difficulty_is_removed_from_new_index_without_deleting_old_files(self) -> None:
        first = self.sync()
        paths = [chart["path"] for song in first["songs"] for chart in song["charts"].values()]
        self.client.set_index("musics", [music for music in self.client.index("musics") if music["id"] != 2])
        self.client.set_index("musicDifficulties", [entry for entry in self.client.index("musicDifficulties")
                                                   if entry["musicId"] != 2 and entry["musicDifficulty"] != "expert"])
        second = self.sync()
        self.assertEqual((second["summary"]["charts"], second["summary"]["jackets"]), (1, 1))
        self.assertTrue(all((self.root / path).exists() for path in paths))

    def test_selected_song_validation_does_not_shrink_full_catalog(self) -> None:
        self.sync()
        previous = (self.root / "manifest.json").read_bytes()
        selection = self.sync(song_ids=(1,))
        self.assertEqual(selection["summary"]["stored_songs"], 1)
        self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
        self.assertTrue((self.root / "manifest-selection.json").exists())

    def test_force_refresh_does_not_send_conditional_headers(self) -> None:
        self.sync()
        self.client.requests.clear()
        self.sync(force=True)
        self.assertFalse(any(etag for _url, etag in self.client.requests))

    def test_concurrent_sync_is_rejected_and_os_lock_releases_after_failure(self) -> None:
        with catalog_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "另一个同步器"):
                self.sync()
        self.assertEqual(self.sync()["summary"]["recoverable_errors"], 0)

    def test_offline_loader_rejects_path_traversal_and_modified_bytes(self) -> None:
        manifest = self.sync()
        chart = manifest["songs"][0]["charts"]["master"]
        (self.root / chart["path"]).write_bytes(CHANGED_SUS)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            ChartRepository(self.root).load_chart(1, "master")
        chart["path"] = "../outside.sus"
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "路径"):
            ChartRepository(self.root).load_chart(1, "master")

    def test_sus_validator_rejects_invalid_bpm_and_odd_note_row(self) -> None:
        for body in [SUS.replace(b"120", b"-1"), SUS.replace(b"11110000", b"111"), b"{}"]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                validate_sus(body)


class ChartSyncCliTests(unittest.TestCase):
    def test_no_fallback_flag_is_forwarded_to_sync(self) -> None:
        from scripts import sync_sekai_catalog as script
        for args, expected in [([], True), (["--no-fallback"], False)]:
            with self.subTest(args=args), patch("sys.argv", ["sync", *args]), \
                    patch.object(script, "sync_catalog", return_value={"summary": {"recoverable_errors": 0}}) as sync, \
                    patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(script.main(), 0)
                self.assertEqual(sync.call_args.kwargs["use_fallback"], expected)

    def test_completion_summary_is_bound_to_this_run_and_exit_code(self) -> None:
        from scripts import sync_sekai_catalog as script
        for error_count, expected in [(0, 0), (12, 2)]:
            with self.subTest(errors=error_count), patch("sys.argv", ["sync", "--result-token", "run-token"]), \
                    patch.object(script, "sync_catalog", return_value={"summary": {"recoverable_errors": error_count}}), \
                    patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(script.main(), expected)
                result = json.loads(output.getvalue().split("MAAPJSK_SYNC_RESULT=")[1])
                self.assertEqual(result, {"token": "run-token", "exit_code": expected,
                                          "summary": {"recoverable_errors": error_count}})

    def test_fatal_or_cancelled_run_never_prints_old_manifest_summary(self) -> None:
        from scripts import sync_sekai_catalog as script
        for error, expected in [(ValueError("fatal"), 1), (InterruptedError("cancelled"), 130)]:
            with self.subTest(expected=expected), patch("sys.argv", ["sync", "--result-token", "run-token"]), \
                    patch.object(script, "sync_catalog", side_effect=error), \
                    patch("sys.stdout", new_callable=io.StringIO) as output, patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(script.main(), expected)
                self.assertNotIn("MAAPJSK_SYNC_RESULT=", output.getvalue())


class HttpClientTests(unittest.TestCase):
    def test_real_http_conditional_request_and_size_limit(self) -> None:
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers.get("If-None-Match"))
                if self.headers.get("If-None-Match") == '"v1"':
                    self.send_response(304)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("ETag", '"v1"')
                self.end_headers()
                self.wfile.write(SUS)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/chart"
            client = HttpClient(timeout=2, retries=0)
            self.assertEqual(client.get(url).body, SUS)
            self.assertEqual(client.get(url, etag='"v1"').status, 304)
            with self.assertRaisesRegex(ValueError, "大小"):
                client.get(url, max_bytes=2)
            self.assertEqual(seen[:2], [None, '"v1"'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
