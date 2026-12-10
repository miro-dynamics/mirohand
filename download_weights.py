"""Download the assets for MiroHand 1.0 and verify their SHA256 hashes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download, list_repo_tree
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
from huggingface_hub.hf_api import RepoFile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install_file(target, digest, repo, revision, source=None, *, subfolder=None, find_by_digest=False):
    if source is None:
        if target.is_file() and sha256(target) == digest:
            return
        try:
            source = Path(hf_hub_download(repo, target.name, revision=revision, subfolder=subfolder))
        except EntryNotFoundError as error:
            if not find_by_digest or isinstance(error, LocalEntryNotFoundError):
                raise
            # Identify the task checkpoint by content when its Hub filename differs.
            entries = list_repo_tree(repo, path_in_repo=subfolder, revision=revision)
            match = next((entry for entry in entries if isinstance(entry, RepoFile)
                          and Path(entry.path).suffix == target.suffix
                          and entry.lfs and entry.lfs.sha256 == digest), None)
            if match is None:
                raise
            source = Path(hf_hub_download(repo, match.path, revision=revision))
    if sha256(source) != digest:
        raise ValueError(f"Unexpected SHA256 for {source}")
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def checkout(url, commit, directory):
    directory.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(directory)]
    if not (directory / ".git").exists():
        subprocess.run([*git, "init", "--quiet"], check=True)
    present = subprocess.run(
        [*git, "cat-file", "-e", commit + "^{commit}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if present.returncode:
        subprocess.run([*git, "fetch", "--depth", "1", url, commit], check=True)
    subprocess.run([*git, "checkout", "--detach", "--quiet", commit], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-weights", type=Path, help="Use a local copy of the release checkpoint")
    parser.add_argument("--caption", type=Path, help="Use an existing fixed conditioning tensor")
    parser.add_argument("--backbone", type=Path, help="Use an existing directory of Wan base files")
    parser.add_argument("--onnx-variant", help="Download a specific MiroHand ONNX variant")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text())
    release = manifest["release"]
    assets = ROOT / "weights"
    subfolder = release.get("subfolder")
    dependencies = manifest["source_dependencies"]
    if "onnx" in manifest and args.task_weights is None and args.caption is None:
        onnx = manifest["onnx"]
        variant = args.onnx_variant or onnx["default"]
        if variant not in onnx["variants"]:
            parser.error(f"Unknown ONNX variant {variant!r}. Available variants: {', '.join(onnx['variants'])}")
        for filename, sha in onnx["variants"][variant]["files"].items():
            install_file(assets / filename, sha, release["repo"], onnx.get("revision", "main"),
                         subfolder=onnx["subfolder"])
        dependency_names = ("manopth", "VideoX-Fun")
    else:
        install_file(assets / manifest["checkpoint_filename"], manifest["checkpoint_sha256"],
                     release["repo"], release["revision"], args.task_weights,
                     subfolder=subfolder, find_by_digest=True)
        install_file(ROOT / "caption.safetensors", manifest["caption_sha256"],
                     release["repo"], release["revision"], args.caption, subfolder=subfolder)
        dependency_names = dependencies

    for name in dependency_names:
        dependency = dependencies[name]
        checkout(dependency["url"], dependency["commit"], ROOT / "_deps" / name)

    backbone = manifest["backbone"]
    backbone_directory = assets / "Wan2.2-Fun-5B-Control"
    for asset in backbone["files"]:
        filename = asset["filename"]
        source = args.backbone / filename if args.backbone else None
        install_file(backbone_directory / filename, asset["sha256"],
                     backbone["repo"], backbone["revision"], source)
    print("MiroHand 1.0 assets are ready.")


if __name__ == "__main__":
    main()
