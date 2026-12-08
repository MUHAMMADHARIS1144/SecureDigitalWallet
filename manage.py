#!/usr/bin/env python3
"""SecureDigitalWallet command-line entry point.

    python manage.py init-db            create the SQLite schema + audit genesis
    python manage.py build-corpus       generate the synthetic candidate corpus
    python manage.py train-detector     train the deepfake classifier
    python manage.py gpu-check          report CUDA / MPI / model status
    python manage.py run                start the Flask web app
    python manage.py benchmark          run the PDC performance evaluation
    python manage.py audit-tamper-demo  prove tamper detection (on a copy)
    python manage.py demo-seed          create a demo account + register seeds
    python manage.py test               run the pytest suite
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_init_db(_a) -> int:
    from sdw.db import init_db
    init_db()
    print("database initialised")
    return 0


def cmd_build_corpus(a) -> int:
    from corpus.build_corpus import build
    build(total_scenes=a.scenes, seed=a.seed)
    return 0


def cmd_train(a) -> int:
    from sdw_cuda.train_detector import train
    train(n_pairs=a.pairs, epochs=a.epochs, seed=a.seed)
    return 0


def cmd_gpu_check(_a) -> int:
    import shutil
    import torch
    from sdw_cuda.preprocess import device_report
    from sdw.config import MODEL_WEIGHTS_PATH
    rep = device_report()
    print("== GPU / CUDA ==")
    print(f"  torch              : {torch.__version__} (CUDA build {torch.version.cuda})")
    print(f"  torch.cuda         : {torch.cuda.is_available()}")
    print(f"  numba CUDA device  : {rep}")
    if torch.cuda.is_available():
        print(f"  device             : {torch.cuda.get_device_name(0)}")
    else:
        print("  >>> NO NVIDIA GPU VISIBLE. CPU fallback will be used and "
              "labelled as such. GPU timings cannot be produced here.")
    print("== MPI ==")
    print(f"  mpirun             : {shutil.which('mpirun')}")
    try:
        from mpi4py import MPI
        print(f"  library            : {MPI.Get_library_version().strip().splitlines()[0]}")
    except Exception as exc:                       # noqa: BLE001
        print(f"  mpi4py             : unavailable ({exc})")
    print("== Model ==")
    print(f"  weights            : {MODEL_WEIGHTS_PATH} "
          f"({'present' if MODEL_WEIGHTS_PATH.exists() else 'MISSING'})")
    return 0


def cmd_run(a) -> int:
    from sdw import create_app
    app = create_app()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)
    return 0


def cmd_benchmark(a) -> int:
    from benchmarks.run_benchmarks import main as bench_main
    return bench_main(["--trials", str(a.trials)]
                      + (["--repeat", str(a.repeat)] if a.repeat else [])
                      + (["--ranks", *map(str, a.ranks)] if a.ranks else [])
                      + (["--parts", *a.parts] if a.parts else []))


def cmd_audit_demo(_a) -> int:
    import tempfile
    from sdw import audit
    from sdw.db import connect, init_db
    path = Path(tempfile.mkdtemp()) / "demo.db"
    conn = connect(path)
    init_db(conn)
    for i in range(8):
        audit.append_record(conn, "alice", "IMAGE_REGISTERED",
                            {"image": f"IMG-{i}", "sha256": f"{i:064x}"})
    d = audit.demonstrate_tamper(conn, 5)
    print(json.dumps({k: d[k] for k in (
        "records", "target_record_id", "detected_modification",
        "detected_deletion", "real_log_untouched")}, indent=2))
    print("before :", "INTACT" if d["before"]["valid"] else "BROKEN")
    print("modify :", "BROKEN at record", d["after_modify"]["first_break_id"])
    print("delete :", [b["kind"] for b in d["after_delete"]["breaks"]])
    return 0 if d["detected_modification"] and d["detected_deletion"] else 1


def cmd_demo_seed(a) -> int:
    """Create a demo account and register the corpus's protected images."""
    from sdw import audit, create_app
    from sdw.config import CORPUS_MANIFEST, VAULT_DIR, THUMB_DIR
    from sdw.db import connect
    from sdw.security import hash_password, encrypt_to_vault
    from sdw.fingerprint import fingerprint_bytes
    from sdw.exif_forensics import extract_exif_from_bytes
    import io, secrets
    from datetime import datetime, timezone
    from PIL import Image
    if not CORPUS_MANIFEST.exists():
        print("build the corpus first: python manage.py build-corpus")
        return 1
    generated = a.password is None
    if generated:
        a.password = secrets.token_urlsafe(12) + "aA1!"
    app = create_app()
    conn = connect(app.config["DATABASE"])
    now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    row = conn.execute("SELECT id FROM users WHERE username=?", (a.username,)).fetchone()
    if row is None:
        cur = conn.execute("INSERT INTO users (username,password_hash,created_at) VALUES (?,?,?)",
                           (a.username, hash_password(a.password), now()))
        conn.commit(); uid = cur.lastrowid
        audit.append_record(conn, actor=a.username, action="USER_REGISTERED",
                            subject=f"user:{uid}",
                            payload={"username": a.username, "via": "demo-seed"})
    else:
        uid = row["id"]
        generated = False            # existing account: password unchanged
    m = json.loads(CORPUS_MANIFEST.read_text())
    added = 0
    for sd in m["protected_seeds"]:
        data = (ROOT / sd["path"]).read_bytes()
        fp = fingerprint_bytes(data)
        if conn.execute("SELECT 1 FROM images WHERE owner_id=? AND sha256=?", (uid, fp.sha256)).fetchone():
            continue
        iuid = "IMG-" + secrets.token_hex(6).upper()
        obj = secrets.token_hex(16) + ".bin"
        encrypt_to_vault(data, VAULT_DIR / obj)
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB"); im.thumbnail((360, 360)); b = io.BytesIO(); im.save(b, "JPEG", quality=82)
        encrypt_to_vault(b.getvalue(), THUMB_DIR / ("t_" + obj))
        ex = extract_exif_from_bytes(data)
        conn.execute("""INSERT INTO images (owner_id,image_uid,original_name,sha256,phash,width,height,
            pillow_format,mode,size_bytes,vault_object,thumb_object,exif_json,registered_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (uid, iuid, sd["filename"], fp.sha256, fp.phash_hex, fp.width, fp.height,
             fp.pillow_format, fp.mode, fp.size_bytes, obj, "t_" + obj,
             json.dumps(ex.to_dict(False)), now()))
        conn.commit()
        audit.append_record(conn, actor=a.username, action="IMAGE_REGISTERED",
                            subject=iuid,
                            payload={"sha256": fp.sha256, "phash": fp.phash_hex,
                                     "via": "demo-seed"})
        added += 1
    print(f"demo user '{a.username}' ready; {added} protected image(s) registered")
    if generated:
        print(f"one-time password for this local demo account: {a.password}")
    return 0


def cmd_test(a) -> int:
    return subprocess.call([sys.executable, "-m", "pytest", *a.pytest_args], cwd=ROOT)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "test":
        # Hand everything after `test` straight to pytest: argparse cannot
        # forward a leading option such as `-m "not slow"` from a subcommand.
        return subprocess.call([sys.executable, "-m", "pytest", *argv[1:]], cwd=ROOT)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db").set_defaults(fn=cmd_init_db)
    p = sub.add_parser("build-corpus"); p.add_argument("--scenes", type=int, default=600)
    p.add_argument("--seed", type=int, default=20260426); p.set_defaults(fn=cmd_build_corpus)
    p = sub.add_parser("train-detector"); p.add_argument("--pairs", type=int, default=1500)
    p.add_argument("--epochs", type=int, default=24); p.add_argument("--seed", type=int, default=20260426)
    p.set_defaults(fn=cmd_train)
    sub.add_parser("gpu-check").set_defaults(fn=cmd_gpu_check)
    p = sub.add_parser("run"); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("benchmark"); p.add_argument("--trials", type=int, default=5)
    p.add_argument("--repeat", type=int, default=0); p.add_argument("--ranks", type=int, nargs="*")
    p.add_argument("--parts", nargs="*", choices=["mpi", "cuda", "correctness"])
    p.set_defaults(fn=cmd_benchmark)
    sub.add_parser("audit-tamper-demo").set_defaults(fn=cmd_audit_demo)
    p = sub.add_parser("demo-seed"); p.add_argument("--username", default="demo")
    p.add_argument("--password", default=None, help="default: random, printed once"); p.set_defaults(fn=cmd_demo_seed)
    p = sub.add_parser("test"); p.add_argument("pytest_args", nargs=argparse.REMAINDER); p.set_defaults(fn=cmd_test)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
