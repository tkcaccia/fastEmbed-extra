"""Regenerate the sealed local Ada Table S2 A4 launch controls."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TRANSFER = "611dac35940a1f1b8d5fa8559cd05e2b823c8f38e138f684fa2e017f3c43b914"


def replay(companion, output):
    if output.exists() or output.is_symlink() or output.is_relative_to(companion):
        raise ValueError("Use a new output directory outside the companion checkout.")
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "a4"
        subprocess.run(["python3", "-B", HERE.parent / "prepare.py",
                        companion, stage, "--replay-a3"], check=True)
        for path in (stage / "runtime").iterdir():
            if path.name != "submit-benchmark.sh":
                path.unlink()
        subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=error-all",
                        HERE / "deployment.patch"],
                       cwd=stage, check=True)
        manifest = stage / "TRANSFER.sha256"
        if sha256(manifest.read_bytes()).hexdigest() != TRANSFER:
            raise ValueError("Ada A4 transfer manifest does not match the deployed seal.")
        subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                       cwd=stage, check=True)
        listed = {line.split(maxsplit=1)[1].removeprefix("./")
                  for line in manifest.read_text().splitlines()}
        observed = {path.relative_to(stage).as_posix() for path in stage.rglob("*")
                    if path.is_file() and path != manifest}
        if listed != observed:
            raise ValueError("Ada A4 control files differ from the deployed inventory.")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("companion", type=Path, help="Verified fastEmbed-extra checkout")
    parser.add_argument("output", type=Path, help="New local output directory")
    args = parser.parse_args()
    try:
        if args.output.is_symlink():
            raise ValueError("The output may not be a symbolic link.")
        replay(args.companion.resolve(strict=True), args.output.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Ada A4 replay refused. {error}\n")
