"""Regression tests for the ``fetch-data`` FSL package fallback.

Implements the test plan from ``csttool-atlas-fallback.md``: with the
direct FSL GitLab host unavailable, every Tier-2 file must install from
its pinned FSL conda package; each package is fetched at most once per
invocation (also when the fetch fails); a second run on a complete
installation makes zero network requests; a checksum mismatch on the
direct download falls back cleanly; and a corrupt package member yields
a failure status with diagnostics and no newly installed file.

All "downloads" are served from local archive fixtures by a stubbed
``urllib.request.urlretrieve`` -- no test touches the network.
"""

import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from csttool.cli.commands import fetch_data as fd
from csttool.data import manifest as manifest_mod

# ---------------------------------------------------------------------------
# Fixtures: a synthetic two-package Tier-2 manifest and local .tar.bz2
# archives whose members hash to the manifest entries.
# ---------------------------------------------------------------------------

STANDARD_PKG_URL = "https://example.test/noarch/fsl-data_standard-TEST-0.tar.bz2"
ATLASES_PKG_URL = "https://example.test/noarch/fsl-data_atlases-TEST-0.tar.bz2"

# manifest key -> (package url, archive member path)
KEYS = {
    "fmrib58_fa/FMRIB58_FA_1mm.nii.gz":
        (STANDARD_PKG_URL, "data/standard/FMRIB58_FA_1mm.nii.gz"),
    "fmrib58_fa/FMRIB58_FA-skeleton_1mm.nii.gz":
        (STANDARD_PKG_URL, "data/standard/FMRIB58_FA-skeleton_1mm.nii.gz"),
    "harvard_oxford/HarvardOxford-cort-maxprob-thr25-1mm.nii.gz":
        (ATLASES_PKG_URL,
         "data/atlases/HarvardOxford/HarvardOxford-cort-maxprob-thr25-1mm.nii.gz"),
    "harvard_oxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz":
        (ATLASES_PKG_URL,
         "data/atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz"),
    "harvard_oxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz":
        (ATLASES_PKG_URL,
         "data/atlases/HarvardOxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz"),
    "jhu/JHU-ICBM-labels-1mm.nii.gz":
        (ATLASES_PKG_URL, "data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz"),
}


def _content(key: str) -> bytes:
    return f"fixture-atlas-bytes:{key}".encode()


@pytest.fixture
def scene(tmp_path: Path):
    """Build local .tar.bz2 package fixtures and a synthetic manifest."""
    pkg_members = {STANDARD_PKG_URL: [], ATLASES_PKG_URL: []}
    entries = {}
    for key, (pkg_url, member) in KEYS.items():
        data = _content(key)
        entries[key] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "source_url": f"https://git.example.test/raw/{key}",
            "license": "FSL non-commercial",
            "version": "test",
            "fsl_tag": "TEST.0",
            "size_bytes": len(data),
            "package_url": pkg_url,
            "package_member": member,
        }
        pkg_members[pkg_url].append((member, data))

    pkg_paths = {}
    for pkg_url, members in pkg_members.items():
        path = tmp_path / pkg_url.rsplit("/", 1)[-1]
        with tarfile.open(path, "w:bz2") as tar:
            for member, data in members:
                info = tarfile.TarInfo(member)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        pkg_paths[pkg_url] = path

    data_dir = tmp_path / "csttool-data"
    data_dir.mkdir()

    return {
        "entries": entries,
        "pkg_paths": pkg_paths,
        "data_dir": data_dir,
        "contents": {k: _content(k) for k in KEYS},
    }


@pytest.fixture
def net(monkeypatch, scene):
    """A counting ``urlretrieve`` stub driven by a per-URL routing table.

    ``serve(url)`` decides per URL: ``None`` -> host unavailable (raises
    OSError), ``"good"`` -> correct fixture bytes, ``"bad"`` -> wrong
    bytes (checksum mismatch).
    """
    calls = []

    def install(serve):
        direct_urls = {e["source_url"]: k
                       for k, e in scene["entries"].items()}

        def stub(url, dest):
            calls.append(url)
            dest = Path(dest)
            if url in direct_urls:
                key = direct_urls[url]
                mode = serve(url)
                if mode == "package":  # direct host down, request package
                    raise OSError(f"simulated failure: host unavailable ({url})")
                data = scene["contents"][key] if mode == "good" else b"wrong-bytes"
                dest.write_bytes(data)
            elif url in scene["pkg_paths"]:
                mode = serve(url)
                if mode is None:
                    raise OSError(
                        f"simulated failure: package host unavailable ({url})")
                dest.write_bytes(scene["pkg_paths"][url].read_bytes())
            else:
                raise AssertionError(f"unexpected URL in test stub: {url}")

        monkeypatch.setattr("urllib.request.urlretrieve", stub)

    return {"calls": calls, "install": install}


@pytest.fixture
def patched(monkeypatch, scene):
    """Point fetch-data and the validation stamp at a temp data dir."""
    from csttool.data import loader as loader_mod

    monkeypatch.setattr(fd, "get_user_data_dir", lambda: scene["data_dir"])
    monkeypatch.setattr(manifest_mod, "DATA_MANIFEST", scene["entries"])
    monkeypatch.setattr(loader_mod, "_USER_DATA_DIR", scene["data_dir"])
    monkeypatch.setattr(loader_mod, "_VALIDATION_STAMP_FILE",
                        scene["data_dir"] / ".validated.json")
    return scene


def _run():
    return fd.cmd_fetch_data(SimpleNamespace(accept_fsl_license=True))


def _assert_all_installed(scene):
    for key, entry in scene["entries"].items():
        path = scene["data_dir"] / key
        assert path.exists(), key
        assert path.read_bytes() == scene["contents"][key], key


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def test_fallback_installs_all_files_when_direct_host_down(patched, net):
    """Empty data dir + dead direct host: every file installs from its
    package, and each package is fetched exactly once."""
    net["install"](lambda url: "package" if url in patched["pkg_paths"] else None)
    res = _run()
    assert res["status"] == "ok"
    _assert_all_installed(patched)
    # each package fetched exactly once
    pkg_calls = [u for u in net["calls"] if u in patched["pkg_paths"]]
    assert sorted(pkg_calls) == sorted(patched["pkg_paths"])
    # every direct URL was attempted before falling back
    direct_urls = {e["source_url"] for e in patched["entries"].values()}
    assert direct_urls == {u for u in net["calls"] if u not in patched["pkg_paths"]}
    # metadata and validation stamp written
    assert (patched["data_dir"] / ".metadata.json").exists()
    stamp = json.loads((patched["data_dir"] / ".validated.json").read_text())
    assert len(stamp) == len(patched["entries"])


def test_second_run_makes_zero_network_requests(patched, net):
    """A complete installation is skipped entirely: no network access."""
    net["install"](lambda url: "package")  # first run installs everything
    _run()
    before = len(net["calls"])

    def fail(url, dest):
        raise AssertionError(f"network request attempted: {url}")

    import urllib.request
    old = urllib.request.urlretrieve
    urllib.request.urlretrieve = fail
    try:
        res = _run()
    finally:
        urllib.request.urlretrieve = old
    assert res["status"] == "ok"
    assert len(net["calls"]) == before
    meta = json.loads((patched["data_dir"] / ".metadata.json").read_text())
    assert all(f["status"] == "already_installed" for f in meta["files"].values())


def test_direct_download_success_skips_fallback(patched, net):
    """When the direct URL serves valid bytes, no package is fetched."""
    net["install"](lambda url: "good")
    res = _run()
    assert res["status"] == "ok"
    _assert_all_installed(patched)
    assert [u for u in net["calls"] if u in patched["pkg_paths"]] == []
    meta = json.loads((patched["data_dir"] / ".metadata.json").read_text())
    assert all(f["status"] == "downloaded" for f in meta["files"].values())


def test_direct_checksum_mismatch_falls_back_to_package(patched, net):
    """Corrupted direct downloads are discarded; the package installs."""
    net["install"](lambda url: "package" if url in patched["pkg_paths"] else "bad")
    res = _run()
    assert res["status"] == "ok"
    _assert_all_installed(patched)
    meta = json.loads((patched["data_dir"] / ".metadata.json").read_text())
    assert all(f["status"] == "downloaded_via_package_fallback"
               for f in meta["files"].values())
    # no leftover temp files from the failed direct attempts
    assert list(patched["data_dir"].rglob("*.tmp")) == []


def test_corrupt_fallback_member_fails_cleanly(patched, net, capsys):
    """One corrupt package member: failure status, diagnostics, no install."""
    # Rebuild the atlases package with one wrong member (the JHU file).
    pkg_path = patched["pkg_paths"][ATLASES_PKG_URL]
    with tarfile.open(pkg_path, "w:bz2") as tar:
        for key, (pkg_url, member) in KEYS.items():
            if pkg_url != ATLASES_PKG_URL:
                continue
            data = (b"corrupt-member-bytes" if key.startswith("jhu")
                    else patched["contents"][key])
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    net["install"](lambda url: "package" if url in patched["pkg_paths"] else None)
    res = _run()
    assert res["status"] == "failed"
    assert list(res["failed_files"]) == ["jhu/JHU-ICBM-labels-1mm.nii.gz"]
    reasons = res["failed_files"]["jhu/JHU-ICBM-labels-1mm.nii.gz"]
    assert "direct download failed" in reasons["direct"]
    assert "checksum" in reasons["package"]
    # the corrupt member was not installed; the other files were
    assert not (patched["data_dir"] / "jhu/JHU-ICBM-labels-1mm.nii.gz").exists()
    for key in patched["entries"]:
        if key != "jhu/JHU-ICBM-labels-1mm.nii.gz":
            assert (patched["data_dir"] / key).exists(), key
    # diagnostics printed
    out = capsys.readouterr().out
    assert "Download failed for 1 file(s)" in out
    assert "direct download:" in out and "FSL package fallback:" in out
    # no temp files left behind
    assert list(patched["data_dir"].rglob("*.tmp")) == []


def test_failed_package_is_not_refetched_within_invocation(patched, net):
    """A failed package fetch is attempted once, not once per file."""
    net["install"](lambda url: None)  # every host down
    res = _run()
    assert res["status"] == "failed"
    assert len(res["failed_files"]) == len(patched["entries"])
    pkg_calls = [u for u in net["calls"] if u in patched["pkg_paths"]]
    assert sorted(pkg_calls) == sorted(patched["pkg_paths"])
    for reasons in res["failed_files"].values():
        assert "FSL package download failed" in reasons["package"]
    # nothing was installed and no temp files remain
    assert list(patched["data_dir"].rglob("*.tmp")) == []
    for key in patched["entries"]:
        assert not (patched["data_dir"] / key).exists()