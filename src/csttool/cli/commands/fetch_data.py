"""
CLI command to fetch FSL-licensed atlas data (Tier 2).

Each Tier-2 file has two sources, tried in order:

1. Its direct URL on the FSL GitLab instance
   (``git.fmrib.ox.ac.uk``). If the host is unreachable or the downloaded
   bytes fail the manifest checksum, the file is not installed.
2. The pinned official FSL conda package named by the manifest entry's
   ``package_url``. The package is fetched at most once per invocation,
   the mapped ``package_member`` is extracted to a temporary file, verified
   against the same per-file checksum, and only then atomically installed.

Installed files with a valid checksum are skipped, so a completed
installation makes no network requests.
"""

import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from ...data.manifest import get_tier2_files, verify_checksum, get_manifest_entry
from ...data.loader import get_user_data_dir

FSL_LICENSE_SUMMARY = """
╔══════════════════════════════════════════════════════════════════════════╗
║                       FSL LICENSE ACKNOWLEDGMENT                         ║
╔══════════════════════════════════════════════════════════════════════════╗

This command will download the following FSL-licensed data:
  • FMRIB58_FA template and skeleton
  • Harvard-Oxford cortical and subcortical atlases

LICENSE: FSL Non-Commercial Use Only

The FSL Software Library and associated data are provided free of charge for
NON-COMMERCIAL use only.

DEFINITION OF COMMERCIAL USE:
Commercial use includes, but is not limited to:
  • Use in connection with development, testing, or commercialization of
    products or services
  • Use in a commercial organization where the work contributes to
    commercial activities
  • Any use that results in monetary compensation

For academic research and non-commercial use, you may use this data freely.
For commercial use, you MUST obtain a commercial license from the University
of Oxford.

SOURCE: University of Oxford, FMRIB Centre
FULL LICENSE: https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html

╚══════════════════════════════════════════════════════════════════════════╝
"""


def _prompt_license_acceptance() -> bool:
    """
    Interactively prompt user to accept FSL license.

    Returns
    -------
    bool
        True if user accepts, False otherwise
    """
    print(FSL_LICENSE_SUMMARY)
    print("\nDo you accept the FSL non-commercial license terms?")
    print("By typing 'yes', you confirm that your use is non-commercial.")
    print()

    response = input("Accept FSL license? (yes/no): ").strip().lower()
    return response in ("yes", "y")


def _download_file(url: str, dest_path: Path, expected_sha256: str) -> str | None:
    """
    Download a file from its direct URL and verify its checksum.

    The download goes to a temporary file next to the destination and is
    renamed into place only after the checksum matches, so a failed or
    corrupted transfer never replaces an existing file.

    Parameters
    ----------
    url : str
        Source URL
    dest_path : Path
        Destination file path
    expected_sha256 : str
        Expected SHA256 checksum

    Returns
    -------
    str or None
        None on success, otherwise a short description of the failure.
    """
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        temp_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"  Downloading {dest_path.name}...")
        urllib.request.urlretrieve(url, temp_path)

        print("  Verifying checksum...")
        if not verify_checksum(temp_path, expected_sha256):
            reason = "direct download failed checksum verification"
            print(f"  ✗ {reason} for {dest_path.name}")
            print("    This may indicate a corrupted download or modified source file.")
            temp_path.unlink()
            return reason

        # replace, not rename: the destination can legitimately exist here
        # (an installed copy that failed verification), and Path.rename
        # cannot overwrite on Windows (WinError 183). Path.replace is
        # atomic on POSIX and overwrites everywhere.
        temp_path.replace(dest_path)
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"  ✓ Downloaded and verified {dest_path.name} ({size_mb:.2f} MB)")
        return None

    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        return f"direct download failed: {e}"


class _PackageCache:
    """Per-invocation cache of downloaded FSL conda packages.

    Each package URL is fetched at most once per invocation. A failed
    fetch is remembered: later requests for the same package fail fast
    with the recorded reason instead of retrying.
    """

    def __init__(self, temp_dir: Path):
        self.temp_dir = temp_dir
        self.paths: dict = {}
        self.errors: dict = {}

    def get(self, package_url: str) -> Path | None:
        """Return the local package path, downloading it if needed.

        Returns None if the package download has failed, now or earlier
        in this invocation.
        """
        if package_url in self.paths:
            return self.paths[package_url]

        dest = self.temp_dir / package_url.rsplit("/", 1)[-1]
        print(f"  Fetching FSL package {dest.name}...")
        try:
            urllib.request.urlretrieve(package_url, dest)
        except Exception as e:
            self.paths[package_url] = None
            self.errors[package_url] = str(e)
            if dest.exists():
                dest.unlink()
            print(f"  ✗ FSL package download failed: {e}")
            return None
        self.paths[package_url] = dest
        return dest


def _install_member_from_package(package_path: Path, member: str,
                                 dest_path: Path, expected_sha256: str) -> str | None:
    """
    Extract a single archive member and install it after verification.

    Only the mapped member is read from the package. It is written to a
    temporary file, verified against the manifest checksum, and renamed
    into place atomically; temporary files are removed on every failure
    path.

    Returns
    -------
    str or None
        None on success, otherwise a short description of the failure.
    """
    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            with tarfile.open(package_path, "r:bz2") as tar:
                try:
                    member_info = tar.getmember(member)
                except KeyError:
                    return f"member {member!r} not found in package"
                extracted = tar.extractfile(member_info)
                if extracted is None:
                    return f"member {member!r} could not be read as a regular file"
                with open(temp_path, "wb") as out:
                    shutil.copyfileobj(extracted, out)
        except tarfile.TarError as e:
            return f"could not read package archive: {e}"

        if not verify_checksum(temp_path, expected_sha256):
            return f"extracted member {member!r} failed checksum verification"

        # replace, not rename: the destination can legitimately exist here
        # (an installed copy that failed verification), and Path.rename
        # cannot overwrite on Windows (WinError 183).
        temp_path.replace(dest_path)
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"  ✓ Installed {dest_path.name} from package ({size_mb:.2f} MB)")
        return None
    finally:
        if temp_path.exists():
            temp_path.unlink()


def cmd_fetch_data(args) -> dict | None:
    """
    Fetch FSL-licensed atlas data (FMRIB58_FA, Harvard-Oxford).

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments

    Returns
    -------
    dict or None
        Result dictionary with download info, or None on failure
    """
    print("=" * 76)
    print("FETCH FSL-LICENSED ATLAS DATA")
    print("=" * 76)
    print()

    # Check license acceptance
    accept_license = getattr(args, "accept_fsl_license", False)

    if not accept_license:
        # Interactive prompt
        if not _prompt_license_acceptance():
            print("\n  ✗ License not accepted. Data download cancelled.")
            return None
    else:
        print("FSL license accepted via --accept-fsl-license flag.")
        print()

    # Get user data directory
    data_dir = get_user_data_dir()
    print(f"Installation directory: {data_dir}")
    print()

    # Get Tier 2 files from manifest
    tier2_files = get_tier2_files()
    print(f"Files to download: {len(tier2_files)}")
    print()

    # Download files: direct URL first, FSL package fallback second.
    results = {}
    failures = {}
    package_cache = None
    package_temp_dir = None

    try:
        for manifest_key, manifest_entry in tier2_files.items():
            url = manifest_entry["source_url"]
            sha256 = manifest_entry["sha256"]
            package_url = manifest_entry.get("package_url")
            package_member = manifest_entry.get("package_member")

            # Construct destination path
            dest_path = data_dir / manifest_key

            # Skip files whose installed copy already passes verification
            if dest_path.exists() and verify_checksum(dest_path, sha256):
                print(f"  → {dest_path.name} already exists and is valid (skipping)")
                results[manifest_key] = {
                    "source_url": url,
                    "sha256": sha256,
                    "sha256_verified": True,
                    "size_bytes": dest_path.stat().st_size,
                    "status": "already_installed",
                }
                continue

            # Source 1: direct download from the manifest URL
            direct_reason = _download_file(url, dest_path, sha256)
            if direct_reason is None:
                results[manifest_key] = {
                    "source_url": url,
                    "sha256": sha256,
                    "sha256_verified": True,
                    "size_bytes": dest_path.stat().st_size,
                    "status": "downloaded",
                }
                print()
                continue

            # Source 2: the pinned FSL conda package
            print(f"  → Falling back to FSL package for {dest_path.name}")
            if not package_url or not package_member:
                package_reason = "no FSL package fallback is mapped for this file"
            else:
                if package_cache is None:
                    package_temp_dir = Path(
                        tempfile.mkdtemp(prefix="csttool-fsl-packages-")
                    )
                    package_cache = _PackageCache(package_temp_dir)
                package_path = package_cache.get(package_url)
                if package_path is None:
                    package_reason = (
                        f"FSL package download failed: "
                        f"{package_cache.errors[package_url]}"
                    )
                else:
                    package_reason = _install_member_from_package(
                        package_path, package_member, dest_path, sha256
                    )

            if package_reason is None:
                results[manifest_key] = {
                    "source_url": url,
                    "sha256": sha256,
                    "sha256_verified": True,
                    "size_bytes": dest_path.stat().st_size,
                    "status": "downloaded_via_package_fallback",
                }
            else:
                failures[manifest_key] = {
                    "direct": direct_reason,
                    "package": package_reason,
                }
            print()
    finally:
        if package_temp_dir is not None:
            shutil.rmtree(package_temp_dir, ignore_errors=True)

    # A file is missing only when both sources failed for it.
    if failures:
        print("=" * 76)
        print(f"✗ Download failed for {len(failures)} file(s):")
        for key, reasons in failures.items():
            print(f"  - {key}")
            print(f"      direct download: {reasons['direct']}")
            print(f"      FSL package fallback: {reasons['package']}")
        print("=" * 76)
        return {
            "status": "failed",
            "failed_files": failures,
        }

    # Write .metadata.json
    metadata_path = data_dir / ".metadata.json"
    metadata = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "csttool_version": version("csttool"),
        "fsl_data_standard_tag": "2208.0",
        "fsl_data_atlases_tag": "2103.0",
        "files": results,
        "license_accepted": "FSL non-commercial",
        "license_accepted_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✓ Metadata written to {metadata_path}")

    # Write .validated stamp
    from ...data.loader import _save_validation_stamp

    stamp_data = {}
    for manifest_key in results.keys():
        file_path = data_dir / manifest_key
        stamp_data[str(file_path)] = {
            "size": file_path.stat().st_size,
            "mtime": file_path.stat().st_mtime,
            "sha256_ok": True,
        }

    _save_validation_stamp(stamp_data)
    print("  ✓ Validation stamp written")
    print()

    # Summary
    print("=" * 76)
    print("✓ DATA FETCH COMPLETE")
    print("=" * 76)
    print()
    print(f"Downloaded {len(results)} file(s) to {data_dir}")
    total_size_mb = sum(r["size_bytes"] for r in results.values()) / (1024 * 1024)
    print(f"Total size: {total_size_mb:.2f} MB")
    print()
    print("You can now run csttool commands that require FSL atlas data.")
    print()

    return {
        "status": "ok",
        "data_dir": str(data_dir),
        "files_downloaded": len(results),
        "total_size_bytes": sum(r["size_bytes"] for r in results.values()),
    }
