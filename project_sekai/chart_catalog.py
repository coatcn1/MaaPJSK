"""日服谱面库的显式在线维护与离线读取。演出任务不调用同步器。"""

from __future__ import annotations

import calendar
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np


DIFFICULTIES = ("easy", "normal", "hard", "expert", "master", "append")
GIT_REFS_URL = "https://github.com/Sekai-World/sekai-master-db-diff.git/info/refs?service=git-upload-pack"
MASTER_ROOT = "https://raw.githubusercontent.com/Sekai-World/sekai-master-db-diff"
ASSET_ROOT = "https://storage.sekai.best/sekai-jp-assets"
FALLBACK_ASSET_ROOT = "https://sbugaisthemostsbuga.sbuga.com/pjsk_data/jp"
SCHEMA_VERSION = 1
REMOTE_RECHECK_MONTHS = 3
Progress = Callable[[str], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows 杀毒扫描或不共享删除的短暂句柄可能阻止替换；始终保留同一临时文件及旧目标。
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        Path(temporary).unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _check_stop(stop_requested: Callable[[], bool]) -> None:
    if stop_requested():
        raise InterruptedError("谱面同步已取消；已下载并校验的文件可在下次同步时复用")


@contextmanager
def catalog_lock(root: Path):
    # 使用操作系统锁，强制关闭同步进程后也会自动释放；锁文件保留以避免删除造成并发竞态。
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sync.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("另一个同步器正在更新这个谱面库，请等待它结束") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class HttpResult:
    status: int
    body: bytes
    content_type: str = ""
    etag: str = ""
    last_modified: str = ""


class HttpClient:
    def __init__(self, *, timeout: float = 20, retries: int = 2,
                 stop_requested: Callable[[], bool] | None = None) -> None:
        if not 0 < timeout <= 120 or not 0 <= retries <= 5:
            raise ValueError("网络超时须为 0–120 秒，重试次数须为 0–5")
        self.timeout = timeout
        self.retries = retries
        self.stop_requested = stop_requested or (lambda: False)

    def get(self, url: str, *, etag: str = "", last_modified: str = "",
            max_bytes: int = 16 * 1024 * 1024) -> HttpResult:
        headers = {"User-Agent": "MaaPJSK/0.1 chart-catalog", "Cache-Control": "no-cache"}
        if etag:
            headers["If-None-Match"] = etag
        elif last_modified:
            headers["If-Modified-Since"] = last_modified
        for attempt in range(self.retries + 1):
            _check_stop(self.stop_requested)
            try:
                with urlopen(Request(url, headers=headers), timeout=self.timeout) as response:
                    body = response.read(max_bytes + 1)
                    if len(body) > max_bytes:
                        raise ValueError("在线资源超出允许大小")
                    return HttpResult(response.status, body, response.headers.get("Content-Type", ""),
                                      response.headers.get("ETag", ""), response.headers.get("Last-Modified", ""))
            except HTTPError as error:
                if error.code == 304:
                    error.close()
                    return HttpResult(304, b"", etag=etag, last_modified=last_modified)
                retryable = error.code in {408, 429, 500, 502, 503, 504}
                error.close()
                if not retryable or attempt >= self.retries:
                    raise
            except (URLError, TimeoutError, OSError):
                if attempt >= self.retries:
                    raise
            # 短分段等待便于停止；失效路径和 404 不重试，避免把镜像缺失当成网络抖动。
            until = time.monotonic() + min(2 ** attempt, 8)
            while time.monotonic() < until:
                _check_stop(self.stop_requested)
                time.sleep(0.1)
        raise AssertionError("不可达的网络重试状态")


def _latest_revision(client: HttpClient) -> str:
    # 从公开 Git 引用固定一次快照，不依赖匿名 GitHub API 配额，也不需要本机 Git 程序。
    result = client.get(GIT_REFS_URL, max_bytes=1024 * 1024)
    if result.status != 200 or "git-upload-pack-advertisement" not in result.content_type:
        raise ValueError("无法读取日服 master 数据的 Git 引用")
    head = re.search(rb"([0-9a-f]{40}) HEAD(?:\x00|\n)", result.body)
    if head is None:
        raise ValueError("日服 master 数据没有可确认的 HEAD 版本")
    return head.group(1).decode("ascii")


def _fetch_index(client: HttpClient, revision: str, name: str) -> tuple[list[dict[str, Any]], bytes, str]:
    url = f"{MASTER_ROOT}/{revision}/{name}.json"
    result = client.get(url, max_bytes=8 * 1024 * 1024)
    if result.status != 200 or not any(t in result.content_type for t in ("json", "text/plain")):
        raise ValueError(f"{name} 返回的不是 master JSON 数据")
    data = json.loads(result.body.decode("utf-8-sig"))
    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"{name} 必须是非空对象列表")
    return data, result.body, url


def validate_sus(body: bytes) -> dict[str, Any]:
    text = body.decode("utf-8-sig")
    ticks = re.search(r'^#REQUEST\s+"ticks_per_beat\s+(\d+)"\s*$', text, re.MULTILINE)
    bpms = re.findall(r"^#BPM[0-9A-Za-z]{2}\s*:\s*([\d.+eE-]+)\s*$", text, re.MULTILINE)
    rows = re.findall(r"^#\d{3}[1-5][0-9A-Za-z]{1,2}\s*:\s*([0-9A-Za-z]+)\s*$", text, re.MULTILINE)
    if ticks is None or int(ticks.group(1)) <= 0 or not bpms or not rows:
        raise ValueError("资源不是有效的 Project SEKAI SUS 谱面（缺少时基、BPM 或音符行）")
    bpm_values = [float(value) for value in bpms]
    if any(not math.isfinite(value) or value <= 0 for value in bpm_values) or any(len(row) % 2 for row in rows):
        raise ValueError("SUS 的 BPM 或音符行长度无效")
    return {"format": "sus", "ticks_per_beat": int(ticks.group(1)),
            "initial_bpm": bpm_values[0], "note_rows": len(rows)}


def _validate_jacket(body: bytes) -> dict[str, Any]:
    if not body.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("封面响应不是 PNG 图像")
    image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or not all(0 < dimension <= 4096 for dimension in image.shape[:2]):
        raise ValueError("封面图像无法解码或尺寸无效")
    return {"format": "png", "width": image.shape[1], "height": image.shape[0]}


def _safe_local_path(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("本地谱面库路径无效")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("本地谱面库路径越界")
    return path


def _asset_integrity(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    stat = path.stat()
    return {"version": 1, "path": entry["path"], "source_url": entry["source_url"],
            "sha256": entry["sha256"], "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def _remote_attempt(entry: dict[str, Any]) -> int:
    value = entry.get("remote_attempt_ns", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _verified_asset(root: Path, cached: Any, url: str,
                    validate: Callable[[bytes], dict[str, Any]], expected_prefix: str) -> dict[str, Any] | None:
    try:
        if not isinstance(cached, dict) or cached.get("source_url") != url:
            return None
        digest = cached["sha256"]
        extension = "sus" if validate is validate_sus else "png"
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return None
        if cached["path"] != f"{expected_prefix}-{digest}.{extension}":
            return None
        path = _safe_local_path(root, cached["path"])
        integrity = _asset_integrity(path, cached)
        if not 0 < integrity["size"] <= 16 * 1024 * 1024 or integrity["size"] != cached["size"]:
            return None
        # 签名只代表之前完整校验的同一文件；身份、路径、大小或时间变化即重新读取并严格验证。
        if cached.get("local_integrity") == integrity:
            return cached
        body = path.read_bytes()
        if _sha256(body) != cached["sha256"] or len(body) != cached["size"]:
            return None
        details = validate(body)
        if _asset_integrity(path, cached) != integrity:
            return None
        return dict(cached, **details, local_integrity=integrity)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _asset_fingerprint(music: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
    # 谱面保守比较完整歌曲及难度元数据；封面只受资源名影响。版本前缀便于以后升级比较规则。
    value = {"music": music, "chart": metadata} if metadata is not None else {"jacket": music.get("assetbundleName")}
    return "v1:" + _sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _is_archived(music: dict[str, Any], *, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    month_index = now.year * 12 + now.month - 1 - REMOTE_RECHECK_MONTHS
    year, month = divmod(month_index, 12)
    month += 1
    cutoff = now.replace(year=year, month=month, day=min(now.day, calendar.monthrange(year, month)[1]))
    return music["publishedAt"] <= cutoff.timestamp() * 1000


def _previous_catalog(root: Path, asset_root: str) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, str], str]]:
    try:
        manifest = _read_json(root / "manifest.json")
        if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("game") != "project-sekai"
                or manifest.get("server") != "jp" or manifest["source"]["asset_root"] != asset_root):
            return {}, {}
        if not isinstance(manifest["songs"], list) or not all(
                isinstance(song, dict) and isinstance(song.get("id"), int) and isinstance(song.get("charts"), dict)
                for song in manifest["songs"]):
            return {}, {}
        songs = {song["id"]: song for song in manifest["songs"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, {}
    fingerprints = {}
    if all(isinstance(asset, dict) and asset.get("metadata_fingerprint") for song in songs.values()
           for asset in [*song["charts"].values(), *([song["jacket"]] if song.get("jacket") else [])]):
        return songs, fingerprints
    try:
        # 旧索引没有指纹时，从已校验的同版 master 快照迁移，避免首次增量更新重新请求全库。
        indices = []
        for name in ("musics", "musicDifficulties"):
            index = manifest["master"][name]
            expected_url = f"{MASTER_ROOT}/{manifest['source']['revision']}/{name}.json"
            path = _safe_local_path(root, index["path"])
            if index["source_url"] != expected_url or path.stat().st_size > 8 * 1024 * 1024:
                return songs, {}
            body = path.read_bytes()
            if _sha256(body) != index["sha256"]:
                return songs, {}
            data = json.loads(body.decode("utf-8-sig"))
            if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                return songs, {}
            indices.append(data)
        entries, _ = _catalog_entries(*indices, int(time.time() * 1000), DIFFICULTIES)
        for entry in entries:
            music = entry["music"]
            for metadata in entry["charts"]:
                fingerprints[(music["id"], metadata["musicDifficulty"])] = _asset_fingerprint(music, metadata)
            fingerprints[(music["id"], "jacket")] = _asset_fingerprint(music)
    except (OSError, ValueError, KeyError, TypeError):
        return songs, {}
    return songs, fingerprints


def _sync_asset(root: Path, relative_directory: Path, stem: str, extension: str, url: str,
                client: HttpClient, validate: Callable[[bytes], dict[str, Any]], *, force: bool,
                check_recent: bool, archived: bool, fingerprint: str, previous: dict[str, Any] | None,
                previous_fingerprint: str | None, fallback_urls: tuple[str, ...] = (),
                stop_requested: Callable[[], bool] = lambda: False) -> tuple[dict[str, Any] | None, str | None]:
    urls = (url, *fallback_urls)
    # 回执仍以主源资源身份定位；实际来源独立保存，换源不能串用条件缓存。
    receipt = root / ".cache" / f"{_sha256(url.encode('utf-8'))}.json"
    expected_prefix = (relative_directory / stem).as_posix()
    previous = previous if isinstance(previous, dict) else None
    original_receipt = None
    try:
        original_receipt = _read_json(receipt)
    except (OSError, ValueError):
        pass
    candidates = [value for value in (original_receipt, previous) if isinstance(value, dict)]
    # 优先本次元数据及较新远端尝试；兼顾取消后尚未发布的资源与缓存写失败后的完整索引。
    candidates.sort(key=lambda value: (value.get("metadata_fingerprint") == fingerprint,
                                      _remote_attempt(value)), reverse=True)
    cached = None
    needs_receipt = False
    for candidate in candidates:
        candidate = dict(candidate)
        for other in candidates:
            if (candidate.get("local_integrity") is None and other.get("local_integrity") is not None
                    and all(candidate.get(key) == other.get(key) for key in ("path", "sha256", "source_url", "size"))):
                candidate["local_integrity"] = other["local_integrity"]
        source_url = candidate.get("source_url")
        if source_url not in urls:
            continue
        cached = _verified_asset(root, candidate, source_url, validate, expected_prefix)
        if cached is not None:
            needs_receipt = cached.get("local_integrity") != candidate.get("local_integrity")
            break
    if cached is not None:
        cached = dict(cached)
        if (previous is not None and previous.get("status") == "stale"
                and cached["sha256"] == previous.get("sha256")
                and cached["source_url"] == previous.get("source_url")
                and cached.get("metadata_fingerprint") == previous.get("metadata_fingerprint")
                and _remote_attempt(cached) <= _remote_attempt(previous)):
            # 失败回执可能因占用未写入；完整索引中的较新失败必须阻止旧成功缓存掩盖待重试状态。
            cached["status"] = "stale"
        if (not cached.get("metadata_fingerprint") and previous is not None
                and cached["sha256"] == previous.get("sha256")):
            cached["metadata_fingerprint"] = previous.get("metadata_fingerprint") or previous_fingerprint
            if previous.get("status") == "stale":
                cached["status"] = "stale"
        if (not force and cached.get("status") != "stale" and cached.get("metadata_fingerprint") == fingerprint
                and (archived or not check_recent)):
            # 默认增量只处理新增、变化或失效资源；手动近期检查保留三个月范围。
            entry = dict(cached, status="reused", downloaded_bytes=0)
            entry.pop("update_error", None)
            if needs_receipt:
                _save_receipt(receipt, cached)
            return entry, None
    try:
        source_errors = []
        for source_url in urls:
            _check_stop(stop_requested)
            source_cache = cached if cached and cached["source_url"] == source_url else None
            try:
                response = client.get(source_url,
                                      etag=source_cache.get("etag", "") if source_cache and not force else "",
                                      last_modified=source_cache.get("last_modified", "") if source_cache and not force else "")
            except HTTPError as error:
                # 主镜像可能对公开资源统一返回 403。仅切换已配置的镜像，仍按原规则校验内容。
                if error.code not in {403, 404, 410} or source_url == urls[-1]:
                    raise
                source_errors.append(f"主源 {source_url}：HTTP {error.code}")
                continue
            break
        if response.status == 304:
            if source_cache is None:
                raise ValueError("服务器返回未修改，但没有已校验的本地文件")
            entry = dict(source_cache, status="unchanged", checked_at=_utc_now(), downloaded_bytes=0)
        elif response.status == 200:
            required_type = "image/png" if extension == "png" else "text/plain"
            if required_type not in response.content_type:
                raise ValueError(f"资源内容类型错误：需要 {required_type}")
            details = validate(response.body)
            digest = _sha256(response.body)
            relative = relative_directory / f"{stem}-{digest}.{extension}"
            path = _safe_local_path(root, relative.as_posix())
            # 用内容哈希命名，更新或取消时不会破坏仍被旧 manifest 引用的版本。
            if not path.exists() or _sha256(path.read_bytes()) != digest:
                _write_atomic(path, response.body)
            entry = {"path": relative.as_posix(), "source_url": source_url, "sha256": digest,
                     "size": len(response.body), "etag": response.etag, "last_modified": response.last_modified,
                     "downloaded_at": _utc_now(), "checked_at": _utc_now(),
                     "status": ("unchanged" if cached["sha256"] == digest else "updated") if cached else "added",
                     "downloaded_bytes": len(response.body), **details}
        else:
            raise ValueError(f"在线资源返回意外状态 {response.status}")
        entry["metadata_fingerprint"] = fingerprint
        entry["remote_attempt_ns"] = time.time_ns()
        entry["local_integrity"] = _asset_integrity(_safe_local_path(root, entry["path"]), entry)
        entry.pop("update_error", None)
        _save_receipt(receipt, entry)
        return entry, None
    except InterruptedError:
        raise
    except (OSError, ValueError) as error:
        message = (f"{'；'.join(source_errors)}；备用源 {source_url}：{error}"
                   if source_errors else str(error))
        if cached is not None:
            # 失败时保留可用旧版，但明确标记为未确认最新，不能把它算作本次更新成功。
            entry = dict(cached, status="stale", update_error=message, downloaded_bytes=0,
                         remote_attempt_ns=time.time_ns())
            # 将失败状态保存到续传记录；下次增量必须重试，不能把旧成功回执当成本次已确认。
            _save_receipt(receipt, entry)
            return entry, message
        return None, message


def _save_receipt(path: Path, entry: dict[str, Any]) -> None:
    # 缓存仅用于加速和续传，完整索引才是使用入口；缓存写入失败不能推翻已校验的资源。
    try:
        _write_json(path, entry)
    except OSError:
        pass


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"master 数据的 {name} 必须为正整数")
    return value


def _catalog_entries(musics: list[dict[str, Any]], difficulties: list[dict[str, Any]],
                     now_ms: int, selected_difficulties: tuple[str, ...]) -> tuple[list[dict[str, Any]], int]:
    by_id: dict[int, dict[str, Any]] = {}
    unpublished = 0
    for music in musics:
        song_id = _positive_integer(music.get("id"), "歌曲 ID")
        if song_id in by_id:
            raise ValueError("master 歌曲 ID 重复")
        published = music.get("publishedAt")
        if isinstance(published, bool) or not isinstance(published, int) or not isinstance(music.get("title"), str):
            raise ValueError(f"歌曲 {song_id} 缺少标题或发布时间")
        by_id[song_id] = {"music": music, "charts": []}
        if published > now_ms:
            unpublished += 1
    seen: set[tuple[int, str]] = set()
    for metadata in difficulties:
        song_id = _positive_integer(metadata.get("musicId"), "谱面歌曲 ID")
        difficulty = metadata.get("musicDifficulty")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"master 数据出现未知难度：{difficulty}")
        if song_id not in by_id or (song_id, difficulty) in seen:
            raise ValueError("master 谱面的歌曲引用无效或难度重复")
        seen.add((song_id, difficulty))
        _positive_integer(metadata.get("playLevel"), "难度等级")
        _positive_integer(metadata.get("totalNoteCount"), "音符总数")
        if difficulty in selected_difficulties:
            by_id[song_id]["charts"].append(dict(metadata))
    entries = [entry for entry in by_id.values() if entry["music"]["publishedAt"] <= now_ms]
    return sorted(entries, key=lambda entry: entry["music"]["id"]), unpublished


def _sync_song(root: Path, catalog_entry: dict[str, Any], client: HttpClient, *, force: bool,
               check_recent: bool, previous: dict[str, Any], previous_fingerprints: dict[tuple[int, str], str],
               asset_root: str, fallback_asset_roots: tuple[str, ...],
               stop_requested: Callable[[], bool]) -> dict[str, Any]:
    _check_stop(stop_requested)
    music = catalog_entry["music"]
    song_id = music["id"]
    archived = _is_archived(music)
    song = {"id": song_id, "title": music["title"], "metadata": music,
            "charts": {}, "jacket": None, "errors": []}
    directory = Path("sekai-jp") / str(song_id)
    for metadata in sorted(catalog_entry["charts"], key=lambda item: DIFFICULTIES.index(item["musicDifficulty"])):
        _check_stop(stop_requested)
        difficulty = metadata["musicDifficulty"]
        resource_path = f"/music/music_score/{song_id:04d}_01/{difficulty}.txt"
        url = asset_root + resource_path
        entry, error = _sync_asset(root, directory, difficulty, "sus", url, client, validate_sus,
                                  force=force, check_recent=check_recent, archived=archived,
                                  fingerprint=_asset_fingerprint(music, metadata),
                                  previous=previous.get("charts", {}).get(difficulty),
                                  previous_fingerprint=previous_fingerprints.get((song_id, difficulty)),
                                  fallback_urls=tuple(source + resource_path for source in fallback_asset_roots),
                                  stop_requested=stop_requested)
        if entry is not None:
            song["charts"][difficulty] = {**entry, "music_id": song_id, "difficulty": difficulty,
                                         "play_level": metadata["playLevel"], "total_note_count": metadata["totalNoteCount"]}
        if error:
            song["errors"].append({"kind": "chart", "difficulty": difficulty, "source_url": url, "message": error})
    if not catalog_entry["charts"]:
        song["errors"].append({"kind": "metadata", "message": "这首歌曲没有所选难度的谱面元数据"})
    bundle = music.get("assetbundleName", "")
    # assetbundleName 是封面名，不能用它拼接 music_score 的目录。
    if not isinstance(bundle, str) or not re.fullmatch(r"jacket_s_[0-9]+", bundle):
        song["errors"].append({"kind": "jacket", "message": "封面资源名无效"})
    else:
        _check_stop(stop_requested)
        resource_path = f"/music/jacket/{bundle}/{bundle}.png"
        url = asset_root + resource_path
        song["jacket"], error = _sync_asset(root, directory, "jacket", "png", url, client, _validate_jacket,
                                          force=force, check_recent=check_recent, archived=archived,
                                          fingerprint=_asset_fingerprint(music),
                                          previous=previous.get("jacket"),
                                          previous_fingerprint=previous_fingerprints.get((song_id, "jacket")),
                                          fallback_urls=tuple(source + resource_path for source in fallback_asset_roots),
                                          stop_requested=stop_requested)
        if error:
            song["errors"].append({"kind": "jacket", "source_url": url, "message": error})
    return song


def _summarize(songs: list[dict[str, Any]], *, indexed: int, unpublished: int) -> dict[str, int]:
    assets = [chart for song in songs for chart in song["charts"].values()]
    jackets = [song["jacket"] for song in songs if song["jacket"]]
    statuses = [asset["status"] for asset in [*assets, *jackets]]
    return {"indexed_songs": indexed, "stored_songs": len(songs),
            "songs_with_charts": sum(bool(song["charts"]) for song in songs),
            "charts": len(assets), "jackets": len(jackets), "skipped_unpublished": unpublished,
            "added": statuses.count("added"), "updated": statuses.count("updated"),
            "reused": statuses.count("reused"), "unchanged": statuses.count("unchanged"),
            "downloaded": sum(asset.get("downloaded_bytes", 0) > 0 for asset in [*assets, *jackets]),
            "downloaded_bytes": sum(asset.get("downloaded_bytes", 0) for asset in [*assets, *jackets]),
            "stale": statuses.count("stale"), "recoverable_errors": sum(len(song["errors"]) for song in songs),
            "fallback_assets": sum(asset["source_url"].startswith(FALLBACK_ASSET_ROOT + "/")
                                   for asset in [*assets, *jackets]),
            "fatal_errors": 0}


def sync_catalog(output_root: Path, *, client: HttpClient | None = None, workers: int = 6,
                 force: bool = False, check_recent: bool = False, difficulties: tuple[str, ...] = DIFFICULTIES,
                 song_ids: tuple[int, ...] | None = None, progress: Progress | None = None,
                 stop_requested: Callable[[], bool] | None = None,
                 asset_root: str = ASSET_ROOT, use_fallback: bool = True) -> dict[str, Any]:
    if not 1 <= workers <= 12 or not difficulties or set(difficulties) - set(DIFFICULTIES):
        raise ValueError("并发数须为 1–12，难度须为日服已有难度")
    stop = stop_requested or (lambda: False)
    client = client or HttpClient(stop_requested=stop)
    report = progress or (lambda _message: None)
    root = Path(output_root).resolve()
    # 自定义源不自动混入日服镜像，显式关闭时也不信任备用源缓存。
    fallback_asset_roots = (FALLBACK_ASSET_ROOT,) if use_fallback and asset_root == ASSET_ROOT else ()
    with catalog_lock(root):
        _check_stop(stop)
        previous_songs, previous_fingerprints = _previous_catalog(root, asset_root)
        mode = "force" if force else "check_recent" if check_recent else "incremental"
        report("读取日服 master 数据最新版本…")
        revision = _latest_revision(client)
        report(f"固定 master 快照 {revision[:12]}，读取歌曲及难度目录…")
        musics, music_body, music_url = _fetch_index(client, revision, "musics")
        difficulty_metadata, difficulty_body, difficulty_url = _fetch_index(client, revision, "musicDifficulties")
        entries, unpublished = _catalog_entries(musics, difficulty_metadata, int(time.time() * 1000), difficulties)
        all_entry_ids = {entry["music"]["id"] for entry in entries}
        if song_ids is not None:
            if not song_ids or any(song_id not in all_entry_ids for song_id in song_ids):
                raise ValueError("指定歌曲不存在或尚未公开")
            entries = [entry for entry in entries if entry["music"]["id"] in song_ids]
        if not entries:
            raise ValueError("日服 master 数据中没有可同步的已公开歌曲")
        master = {}
        for name, body, url in (("musics", music_body, music_url), ("musicDifficulties", difficulty_body, difficulty_url)):
            digest = _sha256(body)
            relative = Path("master") / f"{name}-{digest}.json"
            path = root / relative
            if not path.exists() or _sha256(path.read_bytes()) != digest:
                _write_atomic(path, body)
            master[name] = {"path": relative.as_posix(), "sha256": digest, "source_url": url}
        mode_text = {"incremental": "增量更新", "check_recent": "检查近三个月资源", "force": "强制获取全部资源"}[mode]
        report(f"开始{mode_text} {len(entries)} 首歌曲，跳过 {unpublished} 首未公开歌曲；难度：{', '.join(difficulties)}")
        songs = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_sync_song, root, entry, client, force=force, check_recent=check_recent,
                                       previous=previous_songs.get(entry["music"]["id"], {}),
                                       previous_fingerprints=previous_fingerprints, asset_root=asset_root,
                                       fallback_asset_roots=fallback_asset_roots,
                                       stop_requested=stop) for entry in entries]
            try:
                for future in as_completed(futures):
                    _check_stop(stop)
                    song = future.result()
                    songs.append(song)
                    assets = [*song["charts"].values(), *([song["jacket"]] if song["jacket"] else [])]
                    if song["errors"] or any(asset["status"] != "reused" for asset in assets):
                        report(f"[{len(songs)}/{len(entries)}] {song['id']} {song['title']} · "
                               f"谱面 {len(song['charts'])}，封面 {int(song['jacket'] is not None)}，"
                               f"复用 {sum(asset['status'] == 'reused' for asset in assets)}，"
                               f"备用源 {sum(asset['source_url'].startswith(FALLBACK_ASSET_ROOT + '/') for asset in assets)}，"
                               f"错误 {len(song['errors'])}")
                    for error in song["errors"]:
                        report(f"  失败 {song['id']} {error.get('difficulty', error['kind'])}：{error['message']}")
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        _check_stop(stop)
        songs.sort(key=lambda song: song["id"])
        manifest = {"schema_version": SCHEMA_VERSION, "game": "project-sekai", "server": "jp",
                    "generated_at": _utc_now(), "source": {"repository": "Sekai-World/sekai-master-db-diff",
                    "revision": revision, "asset_root": asset_root,
                    "fallback_asset_roots": list(fallback_asset_roots), "runtime_network_access": False},
                    "scope": {"difficulties": list(difficulties), "song_ids": list(song_ids) if song_ids is not None else None},
                    "sync": {"mode": mode, "automatic_remote_recheck": False,
                             "remote_recheck_months": REMOTE_RECHECK_MONTHS},
                    "master": master, "summary": _summarize(songs, indexed=len(musics), unpublished=unpublished),
                    "songs": songs}
        # 指定歌曲的验证快照独立保存，不能把全库 manifest 缩成少数歌曲。
        destination = root / ("manifest.json" if song_ids is None and difficulties == DIFFICULTIES else "manifest-selection.json")
        _write_json(destination, manifest)
        summary = manifest["summary"]
        report(f"同步结束：{summary['stored_songs']} 首 / {summary['charts']} 张谱面 / {summary['jackets']} 个封面；"
               f"新增 {summary['added']}，更新 {summary['updated']}，本地复用 {summary['reused']}，"
               f"联网未变 {summary['unchanged']}，备用源 {summary['fallback_assets']}，"
               f"旧版 {summary['stale']}，错误 {summary['recoverable_errors']}；"
               f"有效下载 {summary['downloaded']} 个 / {summary['downloaded_bytes'] / (1024 * 1024):.2f} MiB")
        if summary["recoverable_errors"]:
            report("未更新成功的资源（完整错误记录见本地 manifest）：")
            for song in songs:
                for error in song["errors"]:
                    report(f"  {song['id']} {song['title']} {error.get('difficulty', error['kind'])}：{error['message']}")
        return manifest


class ChartRepository:
    """只从 manifest 加载原始 SUS；不访问网络，也不负责谱面演奏与触控。"""

    def __init__(self, root: Path, *, manifest_name: str = "manifest.json") -> None:
        self.root = Path(root).resolve()
        self.manifest = _read_json(_safe_local_path(self.root, manifest_name))
        if (self.manifest.get("schema_version") != SCHEMA_VERSION or self.manifest.get("server") != "jp"
                or self.manifest.get("game") != "project-sekai"):
            raise ValueError("本地谱面库版本或区服不匹配")
        self.songs = {song["id"]: song for song in self.manifest["songs"]}

    def load_chart(self, song_id: int, difficulty: str) -> str:
        if difficulty not in DIFFICULTIES:
            raise ValueError("谱面难度无效")
        entry = self.songs[song_id]["charts"][difficulty]
        if entry.get("music_id") != song_id or entry.get("difficulty") != difficulty:
            raise ValueError("谱面歌曲或难度不匹配")
        path = _safe_local_path(self.root, entry["path"])
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("本地谱面超出允许大小")
        body = path.read_bytes()
        if len(body) != entry["size"] or _sha256(body) != entry["sha256"]:
            raise ValueError("本地谱面 SHA256 校验失败")
        validate_sus(body)
        return body.decode("utf-8-sig")
