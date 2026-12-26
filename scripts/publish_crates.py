#!/usr/bin/env python3
"""Topologically ordered crates.io publisher for the SynOP Rust workspace.

Stdlib-only (Python 3.11+ `tomllib`). Discovers all publishable workspace
members from `Cargo.toml`, computes a deterministic topological order from
their `[dependencies]` / `[build-dependencies]` DAG, skips versions already
live on crates.io, respects crates.io's new-crate burst limit via `--max-new`,
and optionally waits out HTTP 429 rate-limit windows via `--wait-rate-limit`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import heapq
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
CRATES_IO_API = "https://crates.io/api/v1/crates/{name}/{version}"
USER_AGENT = "synop-release-publisher/0.1.0 (+https://github.com/synop-rs/SynOP)"

# Preferred tie-break order within the same topological depth.
PREFERRED_ORDER = [
    "synop-dtype",
    "synop-opschema",
    "synop-hal",
    "synop-compute",
    "synop-tensor",
    "synop-io",
    "synop-graph",
    "synop-math",
    "synop-dist",
    "synop-nn",
    "synop-inspect",
    "synop-vision",
    "synop-audio",
    "synop-3d",
    "synop-model",
    "synop-serve",
    "synop-translate",
    "synop-framework",
    "synop",
    "synop-ffi",
]
PREFERRED_RANK = {name: idx for idx, name in enumerate(PREFERRED_ORDER)}

# Patterns emitted by Cargo / crates.io on HTTP 429 rate limits.
RETRY_AFTER_PATTERNS = [
    re.compile(r"Please try again after\s+([A-Za-z]{3},\s+\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2}\s+GMT)", re.I),
    re.compile(r"retry[- ]after[:\s]+(\d+)", re.I),
    re.compile(r"try again in\s+(\d+)\s*seconds?", re.I),
    re.compile(r"try again in\s+(\d+)\s*minutes?", re.I),
]


def _parse_cargo_toml_fallback(text: str) -> dict:
    """Minimal Cargo.toml parser for Python < 3.11 (stdlib-only fallback)."""
    data: dict = {"workspace": {"package": {}, "members": []}, "package": {}, "dependencies": {}, "build-dependencies": {}}
    section = ""
    in_members = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if in_members:
            if "]" in line:
                in_members = False
            for m in re.findall(r'"([^"]+)"', line):
                data["workspace"]["members"].append(m)
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "workspace" and line.startswith("members"):
            if "[" in line and "]" not in line:
                in_members = True
            for m in re.findall(r'"([^"]+)"', line):
                data["workspace"]["members"].append(m)
        elif section == "workspace.package" and line.startswith("version"):
            m = re.search(r'"([^"]+)"', line)
            if m:
                data["workspace"]["package"]["version"] = m.group(1)
        elif section == "package":
            if line.startswith("name"):
                m = re.search(r'"([^"]+)"', line)
                if m:
                    data["package"]["name"] = m.group(1)
            elif line.startswith("version.workspace"):
                data["package"]["version"] = {"workspace": "true" in line}
            elif line.startswith("version"):
                m = re.search(r'"([^"]+)"', line)
                if m:
                    data["package"]["version"] = m.group(1)
            elif line.startswith("publish"):
                if "false" in line or "[]" in line:
                    data["package"]["publish"] = False
        elif section in ("dependencies", "build-dependencies") and "=" in line:
            dep_key, rhs = [p.strip() for p in line.split("=", 1)]
            if "path" in rhs:
                spec: dict = {"path": True}
                pkg_m = re.search(r'package\s*=\s*"([^"]+)"', rhs)
                if pkg_m:
                    spec["package"] = pkg_m.group(1)
                data[section][dep_key] = spec
    return data


def _loads_toml(text: str) -> dict:
    if tomllib is not None:
        return tomllib.loads(text)
    return _parse_cargo_toml_fallback(text)


def load_workspace_crates(repo_root: Path) -> tuple[str, dict[str, dict]]:
    """Return `(workspace_version, publishable_crates_map)`."""
    root_toml = _loads_toml((repo_root / "Cargo.toml").read_text(encoding="utf-8"))
    ws_version = root_toml.get("workspace", {}).get("package", {}).get("version", "0.1.0")
    members = root_toml.get("workspace", {}).get("members", [])

    crates: dict[str, dict] = {}
    for member in members:
        manifest_path = (repo_root / member / "Cargo.toml").resolve()
        data = _loads_toml(manifest_path.read_text(encoding="utf-8"))
        pkg = data.get("package", {})
        if not pkg:
            continue
        publish_field = pkg.get("publish", True)
        if publish_field is False or publish_field == []:
            continue
        name = pkg["name"]
        version_field = pkg.get("version")
        version = ws_version if isinstance(version_field, dict) and version_field.get("workspace") else str(version_field)

        deps: set[str] = set()
        for section in ("dependencies", "build-dependencies"):
            for dep_name, dep_spec in data.get(section, {}).items():
                if isinstance(dep_spec, dict) and "path" in dep_spec:
                    deps.add(dep_spec.get("package", dep_name))

        crates[name] = {
            "name": name,
            "version": version,
            "manifest_path": manifest_path,
            "deps": deps,
        }

    # Restrict dependency edges to publishable workspace members.
    for info in crates.values():
        info["deps"] = {d for d in info["deps"] if d in crates}

    return ws_version, crates


def topological_order(crates: dict[str, dict]) -> list[str]:
    """Compute a deterministic Kahn topological order over publishable crates."""
    indegree: dict[str, int] = {name: len(info["deps"]) for name, info in crates.items()}
    dependents: dict[str, list[str]] = {name: [] for name in crates}
    for name, info in crates.items():
        for dep in info["deps"]:
            dependents[dep].append(name)

    heap: list[tuple[int, str]] = []
    for name, deg in indegree.items():
        if deg == 0:
            heapq.heappush(heap, (PREFERRED_RANK.get(name, 10_000), name))

    order: list[str] = []
    while heap:
        _, name = heapq.heappop(heap)
        order.append(name)
        for dep_of in dependents[name]:
            indegree[dep_of] -= 1
            if indegree[dep_of] == 0:
                heapq.heappush(heap, (PREFERRED_RANK.get(dep_of, 10_000), dep_of))

    if len(order) != len(crates):
        remaining = sorted(set(crates) - set(order))
        raise RuntimeError(f"Dependency cycle detected among workspace crates: {remaining}")
    return order


def is_version_live(name: str, version: str, timeout: float = 10.0) -> bool:
    """Return True if `name@version` is already published on crates.io."""
    url = CRATES_IO_API.format(name=name, version=version)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                return payload.get("version", {}).get("num") == version
            return False
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        print(f"[warn] crates.io lookup for {name}=={version} returned HTTP {exc.code}; assuming not live", file=sys.stderr)
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] crates.io lookup for {name}=={version} failed ({exc}); assuming not live", file=sys.stderr)
        return False


def parse_rate_limit_wait_seconds(output: str) -> int | None:
    """Parse crates.io HTTP 429 retry-after time from cargo stderr/stdout."""
    if "429" not in output and "too many" not in output.lower() and "rate limit" not in output.lower():
        return None

    for idx, pat in enumerate(RETRY_AFTER_PATTERNS):
        match = pat.search(output)
        if not match:
            continue
        raw = match.group(1)
        if idx == 0:
            try:
                target = email.utils.parsedate_to_datetime(raw)
                if target.tzinfo is None:
                    target = target.replace(tzinfo=dt.timezone.utc)
                now = dt.datetime.now(dt.timezone.utc)
                return max(10, int((target - now).total_seconds()) + 5)
            except Exception:  # noqa: BLE001
                continue
        val = int(raw)
        if idx == 3:
            return max(10, val * 60 + 5)
        return max(10, val + 5)

    # Fallback: crates.io new-crate window is typically 10 minutes.
    return 610


def publish_crate(
    repo_root: Path,
    crate_name: str,
    *,
    dry_run: bool,
    allow_dirty: bool,
    wait_rate_limit: bool,
) -> bool:
    """Run `cargo publish -p <crate_name>` and return True on success."""
    cmd = ["cargo", "publish", "--manifest-path", str(repo_root / "Cargo.toml"), "-p", crate_name]
    if dry_run:
        cmd.append("--dry-run")
    if allow_dirty:
        cmd.append("--allow-dirty")

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")

    while True:
        print(f"[run] {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=repo_root, env=env, text=True, capture_output=True)
        if proc.stdout:
            print(proc.stdout, end="", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr, flush=True)

        if proc.returncode == 0:
            return True

        combined = f"{proc.stdout}\n{proc.stderr}"
        if "already uploaded" in combined.lower() or "already exists" in combined.lower():
            print(f"[skip] {crate_name} is already uploaded on crates.io", flush=True)
            return True

        wait_secs = parse_rate_limit_wait_seconds(combined)
        if wait_secs is not None and wait_rate_limit and not dry_run:
            resume_at = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=wait_secs)).strftime("%Y-%m-%d %H:%M:%S UTC")
            print(f"[rate-limit] HTTP 429 for {crate_name}; sleeping {wait_secs}s (until {resume_at})...", flush=True)
            time.sleep(wait_secs)
            continue

        print(f"[error] cargo publish failed for {crate_name} (exit={proc.returncode})", file=sys.stderr, flush=True)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish SynOP workspace crates to crates.io in topological order.")
    parser.add_argument("--version", default=None, help="Expected version to publish (default: workspace.package.version)")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and run cargo publish --dry-run without uploading")
    parser.add_argument("--skip-live-check", action="store_true", help="Skip querying crates.io API before publishing")
    parser.add_argument("--max-new", type=int, default=None, help="Maximum number of crates to publish in this run (e.g. 5)")
    parser.add_argument("--wait-rate-limit", action="store_true", help="Sleep and retry automatically on crates.io HTTP 429")
    parser.add_argument("--allow-dirty", action="store_true", help="Pass --allow-dirty to cargo publish")
    parser.add_argument("--index-wait", type=int, default=20, help="Seconds to wait after each publish for index propagation (default: 20)")
    args = parser.parse_args(argv)

    ws_version, crates = load_workspace_crates(REPO_ROOT)
    target_version = args.version or ws_version
    order = topological_order(crates)

    mismatched = [name for name in order if crates[name]["version"] != target_version]
    if mismatched:
        print(f"[error] Version mismatch (expected {target_version}): {mismatched}", file=sys.stderr)
        return 2

    print(f"SynOP crates.io release plan (version={target_version}, publishable={len(order)}):")
    for idx, name in enumerate(order, start=1):
        deps = sorted(crates[name]["deps"])
        dep_str = ", ".join(deps) if deps else "(leaf)"
        print(f"  {idx:2d}. {name:18s} <- {dep_str}")

    published_count = 0
    for name in order:
        if args.max_new is not None and published_count >= args.max_new:
            print(f"[stop] Reached --max-new={args.max_new}; re-run to publish remaining crates.", flush=True)
            break

        if not args.skip_live_check and is_version_live(name, target_version):
            print(f"[skip] {name}=={target_version} is already live on crates.io", flush=True)
            continue

        ok = publish_crate(
            REPO_ROOT,
            name,
            dry_run=args.dry_run,
            allow_dirty=args.allow_dirty,
            wait_rate_limit=args.wait_rate_limit,
        )
        if not ok:
            return 1

        published_count += 1
        if not args.dry_run and args.index_wait > 0 and name != order[-1]:
            print(f"[wait] Waiting {args.index_wait}s for crates.io index propagation...", flush=True)
            time.sleep(args.index_wait)

    print(f"[done] Processed {published_count} crate(s) at version {target_version}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
