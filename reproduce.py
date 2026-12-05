"""Extract the packaged public data and verify the saved numerical results."""
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def main():
    root = Path(__file__).resolve().parent
    families = {"public_data", "iteration_data", "mechanism_data", "results"}
    with zipfile.ZipFile(root / "data.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("The data archive failed its CRC check.")
        rows = list(csv.DictReader(io.StringIO(archive.read("DATA_SHA256.csv").decode("utf-8"))))
        expected = {row["file"] for row in rows}
        if len(rows) != len(expected) or set(archive.namelist()) != expected | {"DATA_SHA256.csv"}:
            raise ValueError("The data manifest does not match the archive.")
        targets = []
        for row in rows:
            name = Path(row["file"])
            target = (root / name).resolve()
            if (len(name.parts) < 3 or name.parts[0] != "replication" or name.parts[1] not in families
                    or ".." in name.parts or not target.is_relative_to(root.resolve())
                    or name.suffix.lower() not in {".csv", ".json"}):
                raise ValueError("Unexpected data path: " + row["file"])
            content = archive.read(row["file"])
            if len(content) != int(row["bytes"]) or sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Data checksum mismatch: " + row["file"])
            if target.exists() and sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                raise FileExistsError("Existing data differ from the public baseline; no files overwritten: " + str(target))
            targets.append((target, row["file"]))
        for target, name in targets:
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(name))
    print(f"Verified and prepared {len(rows)} public data/result files.", flush=True)
    cache = root / ".cache"
    (cache / "temp").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLCONFIGDIR=str(cache / "matplotlib"), TEMP=str(cache / "temp"), TMP=str(cache / "temp"))
    for script in ["panel.py", "check.py"]:
        subprocess.run([sys.executable, str(root / "replication" / script)], cwd=root, env=env, check=True)
    print("Numerical checks passed. Use replication/plot_figures.py to redraw the figures.")


if __name__ == "__main__":
    main()
