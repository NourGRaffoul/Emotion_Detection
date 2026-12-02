"""Per-clip feature + quality extraction for the `clean` and `cond` (assigned condition) variants.

Outputs (under paths.features, `prefix` is '' for CREMA-D, 'elderreact_' for ElderReact):
    {prefix}audio_{SET}_{variant}   clip_id + openSMILE functionals
    {prefix}video_{variant}         clip_id + 104 blendshape functionals
    {prefix}quality_{variant}       clip_id, avail_a, avail_v (effective), q indicators, diagnostics
and face crops under paths.crops/{prefix}{variant}/{clip_id}.npz (frames uint8 (T,S,S,3), mask (T,)).
"""
from __future__ import annotations

import hashlib
import json
import logging
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import path as cfg_path
from ..data.corruptions import corrupt_audio, corrupt_video
from ..io import save_table
from . import audio as A
from . import quality as Q
from . import video as V

log = logging.getLogger(__name__)


def _audio_block(x, sr, sets, qcfg) -> tuple[dict, dict]:
    feats = {s: A.functionals(x, sr, s) for s in sets}
    q = Q.audio_quality(x, sr, qcfg["snr_db_range"], qcfg["frame_ms"], qcfg["hop_ms"])
    return feats, q


def _video_block(frames, analyzer, vcfg, qcfg) -> dict:
    found, boxes, bs, crops, gray = [], [], [], [], []
    import cv2
    for f in frames:
        ok, box, b = analyzer.analyze(f)
        found.append(ok)
        boxes.append(box)
        if ok:
            c = V.crop_face(f, box, vcfg["crop_size"], vcfg["crop_margin"])
            crops.append(c)
            gray.append(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY))
            if b is not None:
                bs.append(b)
        else:
            crops.append(np.zeros((vcfg["crop_size"], vcfg["crop_size"], 3), np.uint8))
    q = Q.video_quality(gray, len(frames), qcfg["log10_lapvar_range"],
                        qcfg.get("flat_block_std", 0.5), qcfg.get("flat_frac_zero", 0.5))
    return dict(feats=V.blendshape_functionals(bs), q=q, boxes=boxes, found=np.array(found, bool),
                crops=np.stack(crops) if crops else None, n_face=int(sum(found)))


def _process_chunk(rows: list[dict], cfg: dict, variants: tuple, clean_sets: list, cond_sets: list,
                   babble_paths: dict, crops_dir: str | None, crops_variant: str):
    import logging as _lg
    _lg.basicConfig(level=_lg.INFO)
    sr = cfg["features"]["sample_rate"]
    vcfg = cfg["features"]["video"]
    qa, qv = cfg["quality"]["audio"], cfg["quality"]["video"]
    analyzer = V.FaceAnalyzer(cfg_path(cfg, "face_landmarker_model"))

    @lru_cache(maxsize=256)
    def load_babble(cid):
        return A.load_audio(babble_paths[cid], sr)

    out = []
    for row in rows:
        rec = {v: {"clip_id": row["clip_id"], "error": ""} for v in variants}
        try:
            # AUDIO
            src = row.get("wav_path") or row.get("video_path")
            x = A.load_audio(src, sr)
            clean_a = None
            if "clean" in variants:
                clean_a = _audio_block(x, sr, clean_sets, qa)
                rec["clean"].update(audio=clean_a[0], qa=clean_a[1], avail_a=1)
            if "cond" in variants:
                if not row.get("avail_a", 1):
                    rec["cond"].update(audio={s: None for s in cond_sets}, qa=Q.missing_quality("a"), avail_a=0)
                elif row.get("condition") == "audio_noisy":
                    xc = corrupt_audio(x, row, load_babble)
                    f, q = _audio_block(xc, sr, cond_sets, qa)
                    rec["cond"].update(audio=f, qa=q, avail_a=1)
                else:
                    f, q = clean_a if clean_a is not None else _audio_block(x, sr, cond_sets, qa)
                    rec["cond"].update(audio={s: f[s] for s in cond_sets}, qa=q, avail_a=1)

            # VIDEO
            vpath = row.get("video_path") or ""
            frames = V.read_frames(vpath, vcfg["n_frames"]) if vpath else []
            clean_v = _video_block(frames, analyzer, vcfg, qv) if frames else None
            if "clean" in variants:
                if clean_v is None:
                    rec["clean"].update(video=None, qv=Q.missing_quality("v"), avail_v=0, n_face=0)
                else:
                    rec["clean"].update(video=clean_v["feats"], qv=clean_v["q"],
                                        avail_v=int(clean_v["n_face"] > 0), n_face=clean_v["n_face"],
                                        _crops=(clean_v["crops"], clean_v["found"]))
            if "cond" in variants:
                if clean_v is None or not row.get("avail_v", 1):
                    rec["cond"].update(video=None, qv=Q.missing_quality("v"), avail_v=0, n_face=0)
                elif row.get("condition") == "video_degraded":
                    fc = corrupt_video(frames, row, clean_v["boxes"])
                    vb = _video_block(fc, analyzer, vcfg, qv)
                    rec["cond"].update(video=vb["feats"], qv=vb["q"], avail_v=int(vb["n_face"] > 0),
                                       n_face=vb["n_face"], _crops=(vb["crops"], vb["found"]))
                else:
                    rec["cond"].update(video=clean_v["feats"], qv=clean_v["q"],
                                       avail_v=int(clean_v["n_face"] > 0), n_face=clean_v["n_face"],
                                       _crops=(clean_v["crops"], clean_v["found"]))
        except Exception as e:  # REPORT AND TREAT AS MISSING
            log.error("clip %s failed: %s\n%s", row["clip_id"], e, traceback.format_exc(limit=2))
            for v in variants:
                rec[v]["error"] = repr(e)[:200]

        # WORKER WRITES CROPS ITSELF
        if crops_dir and crops_variant in rec and "_crops" in rec[crops_variant]:
            crops, found = rec[crops_variant]["_crops"]
            if crops is not None:
                p = Path(crops_dir) / f"{row['clip_id']}.npz"
                np.savez_compressed(p, frames=crops, mask=found)
        for v in variants:
            rec[v].pop("_crops", None)
        out.append(rec)
    analyzer.close()
    return out


def _table(records, variant, key, names):
    mat = np.full((len(records), len(names)), np.nan, np.float32)
    for i, r in enumerate(records):
        vec = r[variant].get(key)
        if vec is not None:
            mat[i] = vec
    df = pd.DataFrame(mat, columns=names)
    df.insert(0, "clip_id", [r[variant]["clip_id"] for r in records])
    return df


def _records_to_tables(records, variants, clean_sets, cond_sets, prefix) -> dict[str, pd.DataFrame]:
    """Turn per-clip records into the output tables, keyed by table name."""
    tables = {}
    for v in variants:
        for s in (clean_sets if v == "clean" else cond_sets):
            names = A.feature_names(s)
            mat = np.full((len(records), len(names)), np.nan, np.float32)
            for i, r in enumerate(records):
                vec = (r[v].get("audio") or {}).get(s)
                if vec is not None:
                    mat[i] = vec
            df = pd.DataFrame(mat, columns=names)
            df.insert(0, "clip_id", [r[v]["clip_id"] for r in records])
            tables[f"{prefix}audio_{s}_{v}"] = df
        tables[f"{prefix}video_{v}"] = _table(records, v, "video", V.VIDEO_FEATURE_NAMES)
        qrows = []
        for r in records:
            d = r[v]
            qa = d.get("qa") or Q.missing_quality("a")
            qv = d.get("qv") or Q.missing_quality("v")
            ok = d["error"] == ""
            qrows.append({"clip_id": d["clip_id"],
                          "avail_a": int(ok and d.get("avail_a", 0)),
                          "avail_v": int(ok and d.get("avail_v", 0)),
                          **{k: qa.get(k, 0.0) for k in (*Q.AUDIO_Q, "snr_est_db")},
                          **{k: qv.get(k, 0.0) for k in (*Q.VIDEO_Q, "lapvar", "flat_frac")},
                          "n_face": d.get("n_face", 0), "error": d["error"]})
        tables[f"{prefix}quality_{v}"] = pd.DataFrame(qrows)
    return tables


def _archive_crops(crops_dir: Path, clip_ids, archive: Path) -> None:
    """Pack one chunk's crop files into a single tar (Drive handles one big file far better
    than thousands of small ones)."""
    import tarfile
    tmp = archive.with_suffix(".tar.tmp")
    with tarfile.open(tmp, "w") as tf:
        for cid in clip_ids:
            f = crops_dir / f"{cid}.npz"
            if f.exists():
                tf.add(f, arcname=f"{crops_dir.name}/{f.name}")
    tmp.replace(archive)


# INDEX COLUMNS THAT DECIDE A CLIP'S EXTRACTED OUTPUTS (IDENTITY + ASSIGNED CORRUPTION)
_FINGERPRINT_COLS = ("clip_id", "condition", "avail_a", "avail_v", "a_noise", "a_snr_db", "v_kind",
                     "v_severity", "corr_seed", "babble_ids")


def _chunk_fingerprint(rows: list[dict], settings: dict) -> str:
    """Hash of a chunk's clips, their assigned corruption and the extraction settings, stored in
    the chunk's .done marker so a resume never reuses a chunk built from a different index."""
    blob = json.dumps({"rows": [[str(r.get(c, "")) for c in _FINGERPRINT_COLS] for r in rows],
                       "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def run_extraction(index: pd.DataFrame, cfg: dict, variants=("clean", "cond"), n_jobs: int = 1,
                   prefix: str = "", crops_variant: str = "cond", chunk_size: int = 100,
                   crops_archive: str | Path | None = None, wav_lookup: dict | None = None) -> None:
    """Resumable extraction. Clips are processed in fixed chunks of `chunk_size`; every finished
    chunk is written to {features}/_parts/ immediately (and its crops tarred to `crops_archive`
    if given). Re-running skips finished chunks; the final tables are assembled once all exist.
    `wav_lookup` (clip_id -> wav path) must cover the babble talkers: pass the full index's
    mapping when `index` is a subset (e.g. --limit)."""
    from joblib import Parallel, delayed

    fdir = cfg_path(cfg, "features")
    parts = fdir / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    clean_sets = list(cfg["features"]["audio_sets"])
    cond_sets = [cfg["features"]["p1_audio_set"]]
    crops_dir = None
    if cfg["features"]["video"]["save_crops"] and crops_variant in variants:
        crops_dir = cfg_path(cfg, "crops") / f"{prefix}{crops_variant}"
        crops_dir.mkdir(parents=True, exist_ok=True)
    if crops_archive is not None:
        crops_archive = Path(crops_archive)
        crops_archive.mkdir(parents=True, exist_ok=True)

    rows = index.to_dict("records")
    babble_paths = wav_lookup if wav_lookup is not None else \
        dict(zip(index["clip_id"], index.get("wav_path", pd.Series([""] * len(index)))))
    chunks = [rows[i:i + chunk_size] for i in range(0, len(rows), chunk_size)]
    tag = f"{prefix}{'-'.join(variants)}"

    def done_marker(k):
        return parts / f"{tag}_chunk{k:04d}.done"

    # STALE-CHUNK GUARD: A .done MARKER HOLDS THE FINGERPRINT OF WHAT IT WAS BUILT FROM
    fc = cfg["features"]
    settings = {"variants": list(variants), "audio_sets": clean_sets, "cond_sets": cond_sets,
                "sample_rate": fc["sample_rate"], "quality": cfg["quality"],
                "video": {k: fc["video"][k] for k in ("n_frames", "crop_size", "crop_margin")}}
    fps = [_chunk_fingerprint(c, settings) for c in chunks]
    marks = {k: done_marker(k).read_text().strip() for k in range(len(chunks)) if done_marker(k).exists()}
    stale = [k for k, fp in marks.items() if fp and fp != fps[k]]
    if stale:
        raise RuntimeError(
            f"{len(stale)} finished chunk(s) of '{tag}' (first: {stale[0]}) were built from a different index, "
            f"chunk size or extraction settings. Delete {parts} (or those .done markers) and rerun.")
    legacy = sum(1 for fp in marks.values() if not fp)
    if legacy:
        log.warning("%d finished chunks have an empty .done marker (older version): cannot verify they "
                    "match the current index; assuming they do", legacy)

    todo = [k for k in range(len(chunks)) if not done_marker(k).exists()]
    log.info("%d clips in %d chunks; %d already done, %d to do (n_jobs=%d)",
             len(rows), len(chunks), len(chunks) - len(todo), len(todo), n_jobs)

    gen = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_process_chunk)(chunks[k], cfg, tuple(variants), clean_sets, cond_sets, babble_paths,
                                str(crops_dir) if crops_dir else None, crops_variant)
        for k in todo)
    for n, (k, records) in enumerate(zip(todo, gen), 1):
        for name, df in _records_to_tables(records, variants, clean_sets, cond_sets, prefix).items():
            df.to_csv(parts / f"{name}__chunk{k:04d}.csv.gz", index=False)
        if crops_dir is not None and crops_archive is not None:
            _archive_crops(crops_dir, [r["clip_id"] for r in chunks[k]],
                           crops_archive / f"{prefix}{crops_variant}_chunk{k:04d}.tar")
        done_marker(k).write_text(fps[k])  # WRITTEN LAST: INTERRUPTED CHUNKS ARE REDONE
        n_err = sum(r[variants[0]]["error"] != "" for r in records)
        log.info("chunk %d saved (%d/%d this run, %d errors)", k, n, len(todo), n_err)

    # MERGE CHUNK PARTS
    names = sorted({p.name.split("__chunk")[0] for p in parts.glob("*__chunk*.csv.gz")})
    for name in names:
        if not name.startswith(prefix) or (prefix == "" and name.startswith("elderreact_")):
            continue
        files = [parts / f"{name}__chunk{k:04d}.csv.gz" for k in range(len(chunks))]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            log.warning("table %s incomplete (%d chunks missing); not assembled", name, len(missing))
            continue
        df = pd.concat([pd.read_csv(f, dtype={"clip_id": str}) for f in files], ignore_index=True)
        if df["clip_id"].tolist() != [str(r["clip_id"]) for r in rows]:  # PARTS FROM ANOTHER INDEX
            raise RuntimeError(f"table {name}: chunk parts do not match the current clip list; "
                               f"delete {parts} and rerun")
        save_table(df, fdir / name)
    log.info("final tables written to %s", fdir)
