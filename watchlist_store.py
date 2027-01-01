"""Persistent PC/Mobile Multi-Profile Watchlist synchronization backed by GitHub `data-history` branch.

Design principles:
- Supports zero-PIN one-click family profiles (`default` -> `data/watchlist.json`, `<uid>` -> `data/watchlist_<uid>.json`)
  so existing `본인` (`default`) watchlist items are 100% preserved while `BG` / `SM` remain cleanly isolated.
- Writes exclusively to `data-history` branch, NEVER `main` (prevents Streamlit Cloud redeploy loops)
  and NEVER touches sibling files on `data-history` (such as `data/estimate_snapshots.csv` or other profiles' JSON files).
- Auto-creates `refs/heads/data-history` from the repository default branch (`main`) if missing on first save (`404`/`422`).
- Retries once on `409 Conflict` by re-fetching the latest blob `sha`, and tags commits with `[skip ci]`.
- Gracefully falls back to `data/local_watchlist*.json` + `st.session_state` (`sync_mode = "local"`) when `GITHUB_TOKEN`
  is absent, unauthorized, or offline — zero unhandled exceptions.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config import (
    BASE_DIR,
    ESTIMATE_HISTORY_BRANCH,
    MAX_WATCHLIST_MEMO_LEN,
    WATCHLIST_JSON_RELPATH,
    get_github_repo,
    get_github_token,
    normalize_ticker,
    sanitize_profile_id,
)

logger = logging.getLogger(__name__)

WATCHLIST_BRANCH: str = ESTIMATE_HISTORY_BRANCH  # "data-history"
WATCHLIST_REMOTE_PATH: str = WATCHLIST_JSON_RELPATH
LOCAL_WATCHLIST_PATH: Path = BASE_DIR / "data" / "local_watchlist.json"
WATCHLIST_COMMIT_MESSAGE: str = "chore(watchlist): sync watchlist (default) [skip ci]"
GITHUB_API_BASE: str = "https://api.github.com"

_VALID_TICKER_RE = re.compile(r"^[A-Z0-9\-]{1,10}$")


def resolve_watchlist_paths(
    user_id: str = "default",
    base_dir: Path | None = None,
) -> tuple[str, str, Path]:
    """Return `(normalized_user_id, remote_relpath, local_fallback_path)` for `user_id`.

    - `'default'` (`본인`): `('default', 'data/watchlist.json', <base_dir>/data/local_watchlist.json)`
    - `'bg'` (`BG`): `('bg', 'data/watchlist_bg.json', <base_dir>/data/local_watchlist_bg.json)`
    - `'sm'` (`SM`): `('sm', 'data/watchlist_sm.json', <base_dir>/data/local_watchlist_sm.json)`
    """
    uid = sanitize_profile_id(user_id, fallback="default")
    root = base_dir if base_dir is not None else BASE_DIR
    if uid == "default":
        return uid, WATCHLIST_JSON_RELPATH, root / "data" / "local_watchlist.json"
    return uid, f"data/watchlist_{uid}.json", root / "data" / f"local_watchlist_{uid}.json"


def format_watchlist_commit_message(user_id: str = "default") -> str:
    """Return profile-tagged `[skip ci]` commit message for `data-history`."""
    uid = sanitize_profile_id(user_id, fallback="default")
    return f"chore(watchlist): sync watchlist ({uid}) [skip ci]"


# ---------------------------------------------------------------------------
# 1. Ticker Normalization & Deduplication
# ---------------------------------------------------------------------------
def normalize_watchlist_tickers(raw_tickers: Iterable[str] | str | None) -> list[str]:
    """Normalize tickers (`brk.b` -> `BRK-B`, `goog` -> `GOOGL`, trim, uppercase) while preserving order."""
    if raw_tickers is None:
        return []
    if isinstance(raw_tickers, str):
        candidates = re.split(r"[,;\s]+", raw_tickers.strip())
    else:
        candidates = []
        for item in raw_tickers:
            if item is None:
                continue
            s = str(item).strip()
            if not s:
                continue
            candidates.extend(re.split(r"[,;\s]+", s))

    seen: set[str] = set()
    cleaned: list[str] = []
    for cand in candidates:
        norm = normalize_ticker(cand)
        if norm and _VALID_TICKER_RE.fullmatch(norm) and norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_memo_text(raw_text: Any, max_len: int = MAX_WATCHLIST_MEMO_LEN) -> str:
    """Trim whitespace, collapse linebreaks, and cap watchlist memo text at `max_len` (120) characters."""
    if raw_text is None:
        return ""
    collapsed = re.sub(r"[\r\n\t]+", " ", str(raw_text)).strip()
    if not collapsed:
        return ""
    limit = max(1, int(max_len))
    return collapsed[:limit].strip()


def normalize_watchlist_memos(
    raw_memos: Mapping[str, Any] | None,
    active_tickers: Iterable[str] | str | None = None,
    max_len: int = MAX_WATCHLIST_MEMO_LEN,
) -> dict[str, str]:
    """Normalize `{TICKER: memo}` dictionary, stripping empty memos and any ticker absent from `active_tickers`."""
    if not isinstance(raw_memos, Mapping):
        return {}

    allowed_order: list[str] | None = (
        normalize_watchlist_tickers(active_tickers) if active_tickers is not None else None
    )
    allowed_set: set[str] | None = set(allowed_order) if allowed_order is not None else None

    cleaned_map: dict[str, str] = {}
    for raw_key, raw_val in raw_memos.items():
        if raw_key is None:
            continue
        norm_sym = normalize_ticker(str(raw_key))
        if not norm_sym or not _VALID_TICKER_RE.fullmatch(norm_sym):
            continue
        if allowed_set is not None and norm_sym not in allowed_set:
            continue
        memo_val = normalize_memo_text(raw_val, max_len=max_len)
        if memo_val:
            cleaned_map[norm_sym] = memo_val
        else:
            cleaned_map.pop(norm_sym, None)

    if allowed_order is not None:
        return {sym: cleaned_map[sym] for sym in allowed_order if sym in cleaned_map}
    return cleaned_map


def update_watchlist_memo(
    current_tickers: Iterable[str] | str | None,
    current_memos: Mapping[str, Any] | None,
    ticker: str,
    memo_text: Any,
) -> dict[str, str]:
    """Pure helper updating or deleting `ticker`'s memo while strictly pruning keys not in `current_tickers`."""
    norm_tickers = normalize_watchlist_tickers(current_tickers)
    base_memos = normalize_watchlist_memos(current_memos, active_tickers=norm_tickers)
    sym = normalize_ticker(ticker)
    if not sym or sym not in set(norm_tickers):
        return base_memos

    clean_txt = normalize_memo_text(memo_text)
    if clean_txt:
        base_memos[sym] = clean_txt
    else:
        base_memos.pop(sym, None)
    return normalize_watchlist_memos(base_memos, active_tickers=norm_tickers)


# ---------------------------------------------------------------------------
# 2. Local File Fallback (`data/local_watchlist*.json`)
# ---------------------------------------------------------------------------
def _read_local_watchlist(
    local_path: Path | None = None,
    user_id: str = "default",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    _, _, default_loc = resolve_watchlist_paths(user_id=user_id, base_dir=base_dir)
    target = local_path or default_loc
    if not target.exists():
        return {"tickers": [], "memos": {}, "updated_at": None}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            tickers = normalize_watchlist_tickers(raw.get("tickers", []))
            raw_memos = raw.get("memos") if isinstance(raw.get("memos"), Mapping) else None
            return {
                "tickers": tickers,
                "memos": normalize_watchlist_memos(raw_memos, active_tickers=tickers),
                "updated_at": raw.get("updated_at"),
            }
        if isinstance(raw, list):
            return {"tickers": normalize_watchlist_tickers(raw), "memos": {}, "updated_at": None}
    except Exception as exc:
        logger.debug("Local watchlist read skipped (%s): %s", target, exc)
    return {"tickers": [], "memos": {}, "updated_at": None}


def _write_local_watchlist(
    tickers: list[str],
    updated_at: str | None = None,
    local_path: Path | None = None,
    user_id: str = "default",
    base_dir: Path | None = None,
    memos: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _, _, default_loc = resolve_watchlist_paths(user_id=user_id, base_dir=base_dir)
    target = local_path or default_loc
    norm_list = normalize_watchlist_tickers(tickers)
    norm_memos = normalize_watchlist_memos(memos, active_tickers=norm_list)
    ts = updated_at or _utc_now_iso()
    payload = {"tickers": norm_list, "memos": norm_memos, "updated_at": ts}
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        logger.debug("Local watchlist write skipped (%s): %s", target, exc)
    return payload


def format_sync_status_caption(meta: dict[str, Any] | None) -> str:
    """Return user-facing sync status caption for the Watchlist section footer."""
    m = meta or {}
    mode = str(m.get("sync_mode", "local"))
    reason = str(m.get("reason", ""))
    if mode == "github":
        return "☁️ GitHub data-history 동기화됨"
    if reason == "missing_token":
        return "💾 로컬 임시 저장 중 — 클라우드 영구 동기화는 GITHUB_TOKEN 설정 필요"
    if reason in ("bad_credentials", "permission_denied"):
        return "💾 로컬 임시 저장 중 — GITHUB_TOKEN 유효성 및 Contents 쓰기 권한 확인 필요"
    return "💾 로컬 임시 저장 중 — GitHub 연결 확인 시 자동 복구"


# ---------------------------------------------------------------------------
# 3. GitHub REST Contents API Helpers (`data-history` Branch Only)
# ---------------------------------------------------------------------------
def _github_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _fetch_remote_watchlist_file(
    repo: str,
    token: str,
    branch: str = WATCHLIST_BRANCH,
    remote_path: str = WATCHLIST_REMOTE_PATH,
    timeout: float = 6.0,
    session: Any = None,
) -> dict[str, Any]:
    """Fetch profile watchlist JSON metadata & decoded payload from `branch` via GitHub Contents API."""
    http = session or requests
    url = f"{GITHUB_API_BASE}/repos/{repo}/contents/{remote_path}"
    resp = http.get(url, headers=_github_headers(token), params={"ref": branch}, timeout=timeout)

    if resp.status_code == 200:
        body = resp.json()
        sha = body.get("sha")
        raw_b64 = str(body.get("content") or "").replace("\n", "")
        decoded = base64.b64decode(raw_b64).decode("utf-8") if raw_b64 else "{}"
        parsed = json.loads(decoded)
        tickers = normalize_watchlist_tickers(parsed.get("tickers", []) if isinstance(parsed, dict) else parsed)
        raw_memos = parsed.get("memos") if isinstance(parsed, dict) and isinstance(parsed.get("memos"), Mapping) else None
        memos = normalize_watchlist_memos(raw_memos, active_tickers=tickers)
        updated_at = parsed.get("updated_at") if isinstance(parsed, dict) else None
        return {
            "status": 200,
            "exists": True,
            "sha": sha,
            "tickers": tickers,
            "memos": memos,
            "updated_at": updated_at,
        }

    if resp.status_code == 404:
        return {"status": 404, "exists": False, "sha": None, "tickers": [], "memos": {}, "updated_at": None}

    return {
        "status": resp.status_code,
        "exists": False,
        "sha": None,
        "tickers": [],
        "memos": {},
        "updated_at": None,
        "error": resp.text[:240],
    }


def _verify_repo_push_capable(repo: str, token: str, timeout: float = 5.0, session: Any = None) -> bool:
    """Verify `token` can access `repo` (used when `data-history/data/watchlist*.json` does not exist yet)."""
    http = session or requests
    resp = http.get(f"{GITHUB_API_BASE}/repos/{repo}", headers=_github_headers(token), timeout=timeout)
    if resp.status_code != 200:
        return False
    data = resp.json()
    perms = data.get("permissions")
    if isinstance(perms, dict) and perms.get("push") is False:
        return False
    return True


def _ensure_remote_branch_exists(
    repo: str,
    token: str,
    branch: str = WATCHLIST_BRANCH,
    timeout: float = 6.0,
    session: Any = None,
) -> bool:
    """Ensure `refs/heads/{branch}` exists on GitHub, creating it from the default branch (`main`) HEAD SHA if missing."""
    http = session or requests
    headers = _github_headers(token)

    ref_check = http.get(f"{GITHUB_API_BASE}/repos/{repo}/git/ref/heads/{branch}", headers=headers, timeout=timeout)
    if ref_check.status_code == 200:
        return True

    # Resolve default branch name (usually 'main') and its HEAD commit SHA
    default_branch = "main"
    repo_resp = http.get(f"{GITHUB_API_BASE}/repos/{repo}", headers=headers, timeout=timeout)
    if repo_resp.status_code == 200:
        default_branch = str(repo_resp.json().get("default_branch") or "main")

    base_sha: str | None = None
    base_ref_resp = http.get(
        f"{GITHUB_API_BASE}/repos/{repo}/git/ref/heads/{default_branch}",
        headers=headers,
        timeout=timeout,
    )
    if base_ref_resp.status_code == 200:
        obj = base_ref_resp.json().get("object") or {}
        base_sha = obj.get("sha")

    if not base_sha:
        commit_resp = http.get(
            f"{GITHUB_API_BASE}/repos/{repo}/commits/{default_branch}",
            headers=headers,
            timeout=timeout,
        )
        if commit_resp.status_code == 200:
            base_sha = commit_resp.json().get("sha")

    if not base_sha:
        return False

    create_resp = http.post(
        f"{GITHUB_API_BASE}/repos/{repo}/git/refs",
        headers=headers,
        json={"ref": f"refs/heads/{branch}", "sha": base_sha},
        timeout=timeout,
    )
    # 201 Created, or 422 Reference already exists (concurrent creation)
    return create_resp.status_code in (200, 201, 422)


# ---------------------------------------------------------------------------
# 4. Core Load / Save / Toggle API (Pure Functions — Unit-Testable Without Streamlit)
# ---------------------------------------------------------------------------
def load_watchlist_record(
    repo: str | None = None,
    token: str | None = None,
    local_path: Path | None = None,
    session: Any = None,
    user_id: str = "default",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Load profile watchlist from GitHub `data-history` branch when token is configured, else local fallback."""
    uid, eff_remote_path, default_loc = resolve_watchlist_paths(user_id=user_id, base_dir=base_dir)
    eff_local_path = local_path or default_loc
    eff_repo = (repo if repo is not None else get_github_repo()).strip()
    eff_token = (token if token is not None else (get_github_token() or "")).strip()

    if not eff_token or not eff_repo or "/" not in eff_repo:
        loc = _read_local_watchlist(local_path=eff_local_path, user_id=uid, base_dir=base_dir)
        res = {
            "user_id": uid,
            "remote_path": eff_remote_path,
            "tickers": loc["tickers"],
            "memos": loc["memos"],
            "updated_at": loc["updated_at"],
            "sha": None,
            "sync_mode": "local",
            "reason": "missing_token",
            "repo": eff_repo,
        }
        res["status_caption"] = format_sync_status_caption(res)
        return res

    try:
        rem = _fetch_remote_watchlist_file(
            eff_repo,
            eff_token,
            remote_path=eff_remote_path,
            session=session,
        )
        if rem["status"] == 200:
            _write_local_watchlist(
                rem["tickers"],
                updated_at=rem.get("updated_at"),
                local_path=eff_local_path,
                user_id=uid,
                base_dir=base_dir,
                memos=rem.get("memos"),
            )
            res = {
                "user_id": uid,
                "remote_path": eff_remote_path,
                "tickers": rem["tickers"],
                "memos": rem.get("memos", {}),
                "updated_at": rem.get("updated_at"),
                "sha": rem.get("sha"),
                "sync_mode": "github",
                "reason": "ok",
                "repo": eff_repo,
            }
            res["status_caption"] = format_sync_status_caption(res)
            return res

        if rem["status"] in (401, 403):
            loc = _read_local_watchlist(local_path=eff_local_path, user_id=uid, base_dir=base_dir)
            res = {
                "user_id": uid,
                "remote_path": eff_remote_path,
                "tickers": loc["tickers"],
                "memos": loc["memos"],
                "updated_at": loc["updated_at"],
                "sha": None,
                "sync_mode": "local",
                "reason": "bad_credentials" if rem["status"] == 401 else "permission_denied",
                "repo": eff_repo,
            }
            res["status_caption"] = format_sync_status_caption(res)
            return res

        if rem["status"] == 404 and _verify_repo_push_capable(eff_repo, eff_token, session=session):
            # Token & repo are valid; `data-history` or profile JSON file simply hasn't been created yet
            loc = _read_local_watchlist(local_path=eff_local_path, user_id=uid, base_dir=base_dir)
            res = {
                "user_id": uid,
                "remote_path": eff_remote_path,
                "tickers": loc["tickers"],
                "memos": loc["memos"],
                "updated_at": loc["updated_at"],
                "sha": None,
                "sync_mode": "github",
                "reason": "initialized_empty",
                "repo": eff_repo,
            }
            res["status_caption"] = format_sync_status_caption(res)
            return res
    except Exception as exc:
        logger.warning("GitHub watchlist load failed for user=%s, using local fallback: %s", uid, exc)

    loc = _read_local_watchlist(local_path=eff_local_path, user_id=uid, base_dir=base_dir)
    res = {
        "user_id": uid,
        "remote_path": eff_remote_path,
        "tickers": loc["tickers"],
        "memos": loc["memos"],
        "updated_at": loc["updated_at"],
        "sha": None,
        "sync_mode": "local",
        "reason": "api_fallback",
        "repo": eff_repo,
    }
    res["status_caption"] = format_sync_status_caption(res)
    return res


def save_watchlist_record(
    tickers: Iterable[str] | str | None,
    known_sha: str | None = None,
    repo: str | None = None,
    token: str | None = None,
    local_path: Path | None = None,
    session: Any = None,
    user_id: str = "default",
    base_dir: Path | None = None,
    memos: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist normalized profile watchlist & active-only memos to GitHub `data-history` (`data/watchlist[_<uid>].json`)."""
    uid, eff_remote_path, default_loc = resolve_watchlist_paths(user_id=user_id, base_dir=base_dir)
    eff_local_path = local_path or default_loc
    commit_msg = format_watchlist_commit_message(uid)

    norm_tickers = normalize_watchlist_tickers(tickers)
    if memos is None:
        existing_loc = _read_local_watchlist(local_path=eff_local_path, user_id=uid, base_dir=base_dir)
        norm_memos = normalize_watchlist_memos(existing_loc.get("memos"), active_tickers=norm_tickers)
    else:
        norm_memos = normalize_watchlist_memos(memos, active_tickers=norm_tickers)

    now_ts = _utc_now_iso()
    _write_local_watchlist(
        norm_tickers,
        updated_at=now_ts,
        local_path=eff_local_path,
        user_id=uid,
        base_dir=base_dir,
        memos=norm_memos,
    )

    eff_repo = (repo if repo is not None else get_github_repo()).strip()
    eff_token = (token if token is not None else (get_github_token() or "")).strip()

    if not eff_token or not eff_repo or "/" not in eff_repo:
        res = {
            "user_id": uid,
            "remote_path": eff_remote_path,
            "tickers": norm_tickers,
            "memos": norm_memos,
            "updated_at": now_ts,
            "sha": None,
            "sync_mode": "local",
            "reason": "missing_token",
            "repo": eff_repo,
        }
        res["status_caption"] = format_sync_status_caption(res)
        return res

    http = session or requests
    url = f"{GITHUB_API_BASE}/repos/{eff_repo}/contents/{eff_remote_path}"
    headers = _github_headers(eff_token)
    json_bytes = (
        json.dumps({"tickers": norm_tickers, "memos": norm_memos, "updated_at": now_ts}, ensure_ascii=False, indent=2)
        + "\n"
    ).encode("utf-8")
    b64_content = base64.b64encode(json_bytes).decode("ascii")

    def _put_once(sha_to_use: str | None) -> Any:
        body: dict[str, Any] = {
            "message": commit_msg,
            "content": b64_content,
            "branch": WATCHLIST_BRANCH,
        }
        if sha_to_use:
            body["sha"] = sha_to_use
        return http.put(url, headers=headers, json=body, timeout=8.0)

    try:
        curr_sha = known_sha
        if not curr_sha:
            probe = _fetch_remote_watchlist_file(
                eff_repo,
                eff_token,
                remote_path=eff_remote_path,
                session=http,
            )
            if probe["status"] in (401, 403):
                res = {
                    "user_id": uid,
                    "remote_path": eff_remote_path,
                    "tickers": norm_tickers,
                    "memos": norm_memos,
                    "updated_at": now_ts,
                    "sha": None,
                    "sync_mode": "local",
                    "reason": "bad_credentials" if probe["status"] == 401 else "permission_denied",
                    "repo": eff_repo,
                }
                res["status_caption"] = format_sync_status_caption(res)
                return res
            if probe["status"] == 200:
                curr_sha = probe.get("sha")
                if probe.get("tickers") == norm_tickers and probe.get("memos", {}) == norm_memos:
                    res = {
                        "user_id": uid,
                        "remote_path": eff_remote_path,
                        "tickers": norm_tickers,
                        "memos": norm_memos,
                        "updated_at": probe.get("updated_at") or now_ts,
                        "sha": curr_sha,
                        "sync_mode": "github",
                        "reason": "unchanged",
                        "repo": eff_repo,
                    }
                    res["status_caption"] = format_sync_status_caption(res)
                    return res

        put_resp = _put_once(curr_sha)

        # Branch `data-history` missing -> auto-create `refs/heads/data-history` from default branch and retry
        if put_resp.status_code in (404, 422):
            if _ensure_remote_branch_exists(eff_repo, eff_token, branch=WATCHLIST_BRANCH, session=http):
                probe_after_branch = _fetch_remote_watchlist_file(
                    eff_repo,
                    eff_token,
                    remote_path=eff_remote_path,
                    session=http,
                )
                curr_sha = probe_after_branch.get("sha") if probe_after_branch["status"] == 200 else None
                put_resp = _put_once(curr_sha)

        # Concurrency 409 Conflict (or stale SHA 422) -> refresh SHA once and retry
        if put_resp.status_code in (409, 422):
            latest_probe = _fetch_remote_watchlist_file(
                eff_repo,
                eff_token,
                remote_path=eff_remote_path,
                session=http,
            )
            latest_sha = latest_probe.get("sha") if latest_probe["status"] == 200 else None
            put_resp = _put_once(latest_sha)

        if put_resp.status_code in (200, 201):
            resp_json = put_resp.json()
            new_sha = (resp_json.get("content") or {}).get("sha") or curr_sha
            res = {
                "user_id": uid,
                "remote_path": eff_remote_path,
                "tickers": norm_tickers,
                "memos": norm_memos,
                "updated_at": now_ts,
                "sha": new_sha,
                "sync_mode": "github",
                "reason": "saved",
                "repo": eff_repo,
            }
            res["status_caption"] = format_sync_status_caption(res)
            return res

        logger.warning(
            "GitHub watchlist PUT (%s) returned HTTP %s (%s); falling back to local mode.",
            eff_remote_path,
            put_resp.status_code,
            str(put_resp.text)[:200],
        )
    except Exception as exc:
        logger.warning("GitHub watchlist save exception (%s), falling back to local mode: %s", eff_remote_path, exc)

    res = {
        "user_id": uid,
        "remote_path": eff_remote_path,
        "tickers": norm_tickers,
        "memos": norm_memos,
        "updated_at": now_ts,
        "sha": None,
        "sync_mode": "local",
        "reason": "api_fallback",
        "repo": eff_repo,
    }
    res["status_caption"] = format_sync_status_caption(res)
    return res


def compute_toggled_watchlist(current_tickers: Iterable[str] | None, ticker: str) -> tuple[list[str], bool]:
    """Pure helper toggling `ticker` inside `current_tickers`; returns `(updated_list, is_now_added)`."""
    curr = normalize_watchlist_tickers(current_tickers)
    sym = normalize_ticker(ticker)
    if not sym or not _VALID_TICKER_RE.fullmatch(sym):
        return curr, False
    if sym in curr:
        return [t for t in curr if t != sym], False
    return [*curr, sym], True


# ---------------------------------------------------------------------------
# 5. Streamlit Session State & 60s Per-Profile Cache Integration
# ---------------------------------------------------------------------------
try:
    import streamlit as st

    @st.cache_data(ttl=60, show_spinner=False)
    def _cached_load_watchlist_record(
        repo: str,
        has_token: bool,
        user_id: str = "default",
    ) -> dict[str, Any]:
        _ = (repo, has_token)
        uid = sanitize_profile_id(user_id, fallback="default")
        return load_watchlist_record(user_id=uid)

except Exception:  # pragma: no cover

    def _cached_load_watchlist_record(  # type: ignore[misc]
        repo: str,
        has_token: bool,
        user_id: str = "default",
    ) -> dict[str, Any]:
        _ = (repo, has_token)
        uid = sanitize_profile_id(user_id, fallback="default")
        return load_watchlist_record(user_id=uid)


def clear_watchlist_cache() -> None:
    """Clear the 60-second Streamlit `@st.cache_data` layer for watchlist reads."""
    clear_fn = getattr(_cached_load_watchlist_record, "clear", None)
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            pass


def init_watchlist_session(force_refresh: bool = False, user_id: str = "default") -> list[str]:
    """Initialize or switch `st.session_state['watchlist']` for `user_id` (or reload when `force_refresh=True`)."""
    import streamlit as st

    uid = sanitize_profile_id(user_id, fallback="default")
    st.session_state["active_profile_id"] = uid

    curr_meta = st.session_state.get("watchlist_meta")
    meta_uid = curr_meta.get("user_id") if isinstance(curr_meta, dict) else None
    profile_switched = meta_uid != uid

    if force_refresh:
        clear_watchlist_cache()
        rec = load_watchlist_record(user_id=uid)
        st.session_state["watchlist"] = list(rec["tickers"])
        st.session_state["watchlist_memos"] = dict(rec.get("memos") or {})
        st.session_state["watchlist_meta"] = rec
        st.session_state.pop("wl_quick_editor_ms", None)
        st.session_state.pop(f"wl_quick_editor_ms_{uid}", None)
        return list(st.session_state["watchlist"])

    if "watchlist" not in st.session_state or "watchlist_meta" not in st.session_state or profile_switched:
        repo = get_github_repo()
        has_tok = bool(get_github_token())
        rec = _cached_load_watchlist_record(repo, has_tok, uid)
        st.session_state["watchlist"] = list(rec["tickers"])
        st.session_state["watchlist_memos"] = dict(rec.get("memos") or {})
        st.session_state["watchlist_meta"] = rec
        if profile_switched:
            st.session_state.pop("wl_quick_editor_ms", None)
            st.session_state.pop(f"wl_quick_editor_ms_{uid}", None)
    elif "watchlist_memos" not in st.session_state:
        meta_memos = curr_meta.get("memos") if isinstance(curr_meta, dict) else None
        st.session_state["watchlist_memos"] = normalize_watchlist_memos(
            meta_memos if isinstance(meta_memos, Mapping) else None,
            active_tickers=st.session_state.get("watchlist", []),
        )

    return list(st.session_state.get("watchlist", []))


def get_watchlist_memos(user_id: str | None = None) -> dict[str, str]:
    """Return normalized `{TICKER: memo}` dictionary for the active profile's current watchlist."""
    import streamlit as st

    target_uid = sanitize_profile_id(
        user_id if user_id is not None else st.session_state.get("active_profile_id", "default"),
        fallback="default",
    )
    meta = st.session_state.get("watchlist_meta")
    active_list = st.session_state.get("watchlist", [])
    if isinstance(meta, dict) and meta.get("user_id", "default") == target_uid:
        raw_memos = st.session_state.get("watchlist_memos")
        if not isinstance(raw_memos, Mapping):
            raw_memos = meta.get("memos") if isinstance(meta.get("memos"), Mapping) else {}
        return normalize_watchlist_memos(raw_memos, active_tickers=active_list)
    return {}


def get_watchlist_meta(user_id: str | None = None) -> dict[str, Any]:
    """Return current session watchlist sync metadata (`user_id`, `remote_path`, `sync_mode`, `status_caption`)."""
    import streamlit as st

    target_uid = sanitize_profile_id(
        user_id if user_id is not None else st.session_state.get("active_profile_id", "default"),
        fallback="default",
    )
    meta = st.session_state.get("watchlist_meta")
    if isinstance(meta, dict) and meta.get("user_id", "default") == target_uid:
        return meta
    _, remote_rel, _ = resolve_watchlist_paths(user_id=target_uid)
    fallback = {
        "user_id": target_uid,
        "remote_path": remote_rel,
        "sync_mode": "local",
        "reason": "missing_token" if not get_github_token() else "ok",
    }
    fallback["status_caption"] = format_sync_status_caption(fallback)
    return fallback


def _purge_stale_memo_widget_keys(uid: str, active_tickers: Iterable[str]) -> None:
    """Remove session-state memo input drafts for tickers removed from `uid`'s watchlist."""
    import streamlit as st

    active_set = set(normalize_watchlist_tickers(active_tickers))
    prefixes = (f"wl_memo_input_{uid}_", f"_wl_memo_synced_{uid}_")
    stale_keys: list[str] = []
    for sk in list(st.session_state.keys()):
        sk_str = str(sk)
        for pfx in prefixes:
            if sk_str.startswith(pfx):
                rest = sk_str[len(pfx) :]
                if "_" in rest:
                    _, sym_part = rest.split("_", 1)
                    if sym_part not in active_set:
                        stale_keys.append(sk_str)
    for sk_del in stale_keys:
        st.session_state.pop(sk_del, None)


def set_watchlist_session(
    new_tickers: Iterable[str] | str | None,
    user_id: str | None = None,
    memos: Mapping[str, Any] | None = None,
) -> list[str]:
    """Immediately update `st.session_state['watchlist']` & `['watchlist_memos']`, persist for `user_id`, and clear cache."""
    import streamlit as st

    uid = sanitize_profile_id(
        user_id if user_id is not None else st.session_state.get("active_profile_id", "default"),
        fallback="default",
    )
    st.session_state["active_profile_id"] = uid
    norm_list = normalize_watchlist_tickers(new_tickers)

    prev_meta = st.session_state.get("watchlist_meta") or {}
    same_user = isinstance(prev_meta, dict) and prev_meta.get("user_id", "default") == uid
    known_sha = prev_meta.get("sha") if same_user else None
    prev_reason = str(prev_meta.get("reason", "")) if same_user else ""

    if memos is not None:
        eff_memos: Mapping[str, Any] | None = normalize_watchlist_memos(memos, active_tickers=norm_list)
    elif same_user:
        sess_memos = st.session_state.get("watchlist_memos")
        if not isinstance(sess_memos, Mapping):
            sess_memos = prev_meta.get("memos") if isinstance(prev_meta.get("memos"), Mapping) else None
        eff_memos = (
            normalize_watchlist_memos(sess_memos, active_tickers=norm_list)
            if isinstance(sess_memos, Mapping)
            else None
        )
    else:
        eff_memos = None

    st.session_state["watchlist"] = list(norm_list)
    if isinstance(eff_memos, Mapping):
        st.session_state["watchlist_memos"] = dict(eff_memos)
    _purge_stale_memo_widget_keys(uid, norm_list)

    if prev_reason in ("missing_token", "bad_credentials", "permission_denied"):
        rec = save_watchlist_record(norm_list, token="", user_id=uid, memos=eff_memos)
        rec["reason"] = prev_reason
        rec["status_caption"] = format_sync_status_caption(rec)
    else:
        rec = save_watchlist_record(norm_list, known_sha=known_sha, user_id=uid, memos=eff_memos)
    st.session_state["watchlist"] = list(rec["tickers"])
    st.session_state["watchlist_memos"] = dict(rec.get("memos") or {})
    st.session_state["watchlist_meta"] = rec
    clear_watchlist_cache()
    return list(rec["tickers"])


def set_watchlist_memo_session(
    ticker: str,
    memo_text: Any,
    user_id: str | None = None,
) -> dict[str, str]:
    """Update or clear `ticker`'s memo for `user_id` (only when `ticker` is in active watchlist) and sync storage."""
    import streamlit as st

    uid = sanitize_profile_id(
        user_id if user_id is not None else st.session_state.get("active_profile_id", "default"),
        fallback="default",
    )
    curr_tickers = normalize_watchlist_tickers(st.session_state.get("watchlist", []))
    curr_memos = get_watchlist_memos(user_id=uid)
    updated_memos = update_watchlist_memo(curr_tickers, curr_memos, ticker, memo_text)
    set_watchlist_session(curr_tickers, user_id=uid, memos=updated_memos)
    return dict(st.session_state.get("watchlist_memos") or {})


def toggle_watchlist_cb(ticker: str, user_id: str | None = None) -> None:
    """Streamlit `on_click` callback toggling `ticker` in active profile's watchlist and syncing storage."""
    import streamlit as st

    uid = sanitize_profile_id(
        user_id if user_id is not None else st.session_state.get("active_profile_id", "default"),
        fallback="default",
    )
    current = st.session_state.get("watchlist", [])
    updated, _ = compute_toggled_watchlist(current, ticker)
    set_watchlist_session(updated, user_id=uid)
    # Reset quick-editor multiselect widget state so it reflects the updated star state on this very rerun
    st.session_state.pop("wl_quick_editor_ms", None)
    st.session_state.pop(f"wl_quick_editor_ms_{uid}", None)
