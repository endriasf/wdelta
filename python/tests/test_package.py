"""Tests for the wdelta Python package. Offline by default; set WDELTA_NET_TESTS=1 to also
run the Hugging Face round trip (downloads about 3 GB).

    WDELTA_BIN=target/release/wdelta pytest python/tests -q
"""
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import wdelta


def write_st(path, tensors):
    hdr, off, blobs = {"__metadata__": {"format": "pt"}}, 0, []
    for name, (dtype, arr) in tensors.items():
        b = arr.tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def bf16(x):
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A two-shard base and fine-tune with config/tokenizer files, plus an isolated cache."""
    monkeypatch.setenv("WDELTA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(wdelta, "CACHE", tmp_path / "cache")
    rng = np.random.default_rng(0)
    base, ft = tmp_path / "base", tmp_path / "ft"
    base.mkdir(); ft.mkdir()
    for shard in (1, 2):
        w = rng.standard_normal((256, 512)).astype(np.float32) * 0.02
        dw = rng.standard_normal(w.shape).astype(np.float32) * 1e-4 * (rng.random(w.shape) < 0.6)
        same = rng.standard_normal(1000).astype(np.float32)
        name = f"model-0000{shard}-of-00002.safetensors"
        write_st(base / name, {f"l{shard}.w": ("BF16", bf16(w)), f"l{shard}.same": ("BF16", bf16(same))})
        extra = {"head.w": ("BF16", bf16(rng.standard_normal(5000)))} if shard == 2 else {}
        write_st(ft / name, {f"l{shard}.w": ("BF16", bf16(w + dw)), f"l{shard}.same": ("BF16", bf16(same)),
                              f"l{shard}.ids": ("I64", np.arange(10, dtype=np.int64)), **extra})
    for d in (base, ft):
        (d / "config.json").write_text(json.dumps({"model_type": "test"}))
    (ft / "tokenizer.json").write_text('{"version": "1.0"}')
    (ft / "sub").mkdir()
    (ft / "sub" / "notes.txt").write_text("nested file")
    # files that are not top-level safetensors must survive too
    (ft / "training_args.bin").write_bytes(rng.bytes(3000))
    (ft / "pytorch_model.bin").write_bytes(rng.bytes(5000))
    (ft / "optimizer.pt").write_bytes(rng.bytes(700))
    (ft / "extra.pth").write_bytes(rng.bytes(300))
    # a component in a subfolder that the base also has (coded against base/unet) ...
    for d, scale in ((base, 0), (ft, 1e-4)):
        (d / "unet").mkdir()
        u = np.linspace(-1, 1, 4096, dtype=np.float32)
        write_st(d / "unet" / "diffusion.safetensors", {"l1.w": ("BF16", bf16(u + scale))})
    # ... and one the base doesn't have (coded without a base)
    (ft / "vision").mkdir()
    write_st(ft / "vision" / "model.safetensors", {"v.w": ("BF16", bf16(rng.standard_normal(4096)))})
    (ft / ".gitattributes").write_text("hidden: not packed")
    return base, ft, tmp_path


def visible_files(d):
    return sorted(f.relative_to(d) for f in Path(d).rglob("*")
                  if f.is_file() and not any(p.startswith(".") for p in f.relative_to(d).parts))


def test_pack_unpack_round_trip_is_byte_identical(models):
    base, ft, tmp = models
    m = wdelta.pack(str(ft), str(base), str(tmp / "packed"), base_id="test/base")
    assert m["base"]["repo"] == "test/base" and len(m["shards"]) == 4
    assert m["packed_bytes"] < m["bytes"]
    out = wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(base))
    # every visible file comes back, byte-identical, and nothing else appears
    assert visible_files(out) == visible_files(ft)
    for rel in visible_files(ft):
        assert sha(ft / rel) == sha(out / rel), f"{rel} differs"
    assert not (out / ".gitattributes").exists()


def test_subfolder_shards_use_the_matching_base_subfolder(models):
    base, ft, tmp = models
    m = wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    by_file = {s["file"]: s for s in m["shards"]}
    assert by_file["unet/diffusion.safetensors"]["base_dir"] == "unet"
    assert by_file["vision/model.safetensors"]["base_dir"] == ""
    assert by_file["model-00001-of-00002.safetensors"]["base_dir"] == ""
    assert (tmp / "packed" / "unet" / "diffusion.safetensors.wdz").exists()


def test_other_files_are_copied_with_hashes(models):
    base, ft, tmp = models
    m = wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    extras = {e["file"]: e for e in m["extras"]}
    for name in ("training_args.bin", "pytorch_model.bin", "optimizer.pt", "extra.pth",
                 "config.json", "tokenizer.json", "sub/notes.txt"):
        assert extras[name]["sha256"] == sha(ft / name), name
    assert m["extra_bytes"] == sum(e["bytes"] for e in m["extras"])
    assert ".gitattributes" not in extras


def test_damaged_extra_file_is_rejected(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    (tmp / "packed" / "training_args.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="training_args.bin"):
        wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(base))
    assert not (tmp / "restored").exists()


def test_missing_extra_file_is_rejected(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    (tmp / "packed" / "optimizer.pt").unlink()
    with pytest.raises(FileNotFoundError, match="optimizer.pt"):
        wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(base))
    assert not (tmp / "restored").exists()


def test_older_manifest_without_extra_hashes_still_unpacks(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    mf = tmp / "packed" / "wdelta.json"
    m = json.loads(mf.read_text())
    del m["extras"], m["extra_bytes"]
    for s in m["shards"]:
        del s["base_dir"]
    m["shards"] = [s for s in m["shards"] if "/" not in s["file"]]
    mf.write_text(json.dumps(m))
    out = wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(base))
    assert sha(out / "training_args.bin") == sha(ft / "training_args.bin")


def test_manifest_records_shard_hashes(models):
    base, ft, tmp = models
    m = wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    for s in m["shards"]:
        assert s["sha256"] == sha(ft / s["file"])
        assert (tmp / "packed" / s["wdz"]).exists()
    assert wdelta.info(str(tmp / "packed"))["shards"] == m["shards"]


def test_unpack_finds_local_base_recorded_at_pack_time(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))  # label = local base path
    out = wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"))
    assert sha(out / "model-00001-of-00002.safetensors") == sha(ft / "model-00001-of-00002.safetensors")


def test_from_pretrained_caches_and_returns_a_loadable_folder(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    p1 = wdelta.from_pretrained(str(tmp / "packed"), base=str(base))
    assert (Path(p1) / "config.json").exists() and (Path(p1) / "model-00002-of-00002.safetensors").exists()
    mtime = (Path(p1) / "model-00001-of-00002.safetensors").stat().st_mtime
    p2 = wdelta.from_pretrained(str(tmp / "packed"), base=str(base))
    assert p1 == p2 and (Path(p2) / "model-00001-of-00002.safetensors").stat().st_mtime == mtime


def test_wrong_base_is_rejected_and_leaves_no_output(models):
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    with pytest.raises(RuntimeError, match="base mismatch|missing from the supplied base"):
        wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(ft))
    assert not (tmp / "restored").exists()
    assert not any(p.name.startswith(".wdelta-") for p in tmp.iterdir())


def test_damaged_packed_file_is_rejected(models):
    base, ft, tmp = models
    m = wdelta.pack(str(ft), str(base), str(tmp / "packed"))
    wdz = tmp / "packed" / m["shards"][0]["wdz"]
    data = bytearray(wdz.read_bytes())
    data[len(data) // 2] ^= 0x10
    wdz.write_bytes(bytes(data))
    with pytest.raises(RuntimeError):
        wdelta.unpack(str(tmp / "packed"), str(tmp / "restored"), base=str(base))
    assert not (tmp / "restored").exists()


def test_wrong_base_gives_a_warning_and_right_base_does_not(models, recwarn, capsys):
    from wdelta.__main__ import main
    base, ft, tmp = models
    wdelta.pack(str(ft), str(base), str(tmp / "good"))
    assert not [w for w in recwarn if "explains almost nothing" in str(w.message)]
    rng = np.random.default_rng(5)
    other, one = tmp / "other", tmp / "one"
    other.mkdir(); one.mkdir()
    for d in (other, one):
        write_st(d / "model.safetensors", {"l.w": ("BF16", bf16(rng.standard_normal((512, 512)) * 0.02))})
    with pytest.warns(UserWarning, match="explains almost nothing"):
        wdelta.pack(str(one), str(other), str(tmp / "bad"))
    main(["pack", str(one), "--base", str(other), "-o", str(tmp / "bad2")])
    assert "--base-revision" in capsys.readouterr().err


def test_base_revision_is_resolved_to_a_full_commit(models, monkeypatch):
    from wdelta.__main__ import main
    base, ft, tmp = models
    asked = []
    monkeypatch.setattr(wdelta.hub, "commit_of", lambda repo, rev=None: asked.append((repo, rev)) or "f" * 40)
    monkeypatch.setattr(wdelta.hub, "download", lambda repo, dest, patterns=None, revision=None: asked.append(revision) or base)
    main(["pack", str(ft), "--base", "org/base", "--base-revision", "abc123", "-o", str(tmp / "packed")])
    assert asked == [("org/base", "abc123"), "f" * 40]
    assert wdelta.info(str(tmp / "packed"))["base"] == {"repo": "org/base", "revision": "f" * 40}


def test_command_line(models, capsys):
    from wdelta.__main__ import main
    base, ft, tmp = models
    main(["pack", str(ft), "--base", str(base), "--base-id", "test/base", "-o", str(tmp / "packed")])
    main(["unpack", str(tmp / "packed"), "-o", str(tmp / "restored"), "--base", str(base)])
    main(["info", str(tmp / "packed")])
    out = capsys.readouterr().out
    assert "packed 4 shards" in out and "other files uncompressed" in out and "unpacked to" in out and '"test/base"' in out
    assert sha(tmp / "restored" / "model-00002-of-00002.safetensors") == sha(ft / "model-00002-of-00002.safetensors")


@pytest.mark.skipif(not os.environ.get("WDELTA_NET_TESTS"), reason="set WDELTA_NET_TESTS=1 to run Hub tests")
def test_hub_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(wdelta, "CACHE", tmp_path / "cache")
    wdelta.pack("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base", str(tmp_path / "packed"))
    monkeypatch.setattr(wdelta, "CACHE", tmp_path / "cache2")  # fresh cache: base must be downloaded
    out = wdelta.unpack(str(tmp_path / "packed"), str(tmp_path / "restored"))
    m = wdelta.info(str(tmp_path / "packed"))
    assert sha(out / "model.safetensors") == m["shards"][0]["sha256"]
