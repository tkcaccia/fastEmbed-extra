# External faissR package checks

This controller runs a single faissR source archive on configured hosts.
The native R, shell and PowerShell scripts stay in the
[faissR harness](https://github.com/tkcaccia/faissR/tree/main/.github/package-check).
See the [lab setup](https://github.com/tkcaccia/faissR/blob/main/docs/package-testing.md)
for dependency and platform requirements.

Use Python 3.11 or later on the controller. Define the paths below in the same
shell. Keep the private configuration and all outputs outside both repositories.
The example has placeholder aliases. Replace them locally with trusted SSH
aliases and host paths. Use existing SSH configuration and never put secrets in
the JSON. The macOS target runs on the controller itself. Linux and Windows
use SSH and SCP. Windows `scp_root` is the SFTP path corresponding to `root`.

```sh
checks=/absolute/fastEmbed-extra/tools/faissR-package-check
pkg=/absolute/faissR
lab=/absolute/private-lab
mkdir -p -m 700 "$lab"
cp -n "$checks/hosts.example.json" "$lab/hosts.json"
# Edit the private copy before running this example.
python3 -B "$checks/matrix.py" "$lab/hosts.json" \
  "$lab/faissR_VERSION.tar.gz" "$lab/runs/UNIQUE_RUN" \
  --faissr-root "$pkg" --commit SOURCE_COMMIT
python3 -B "$checks/summarize.py" "$lab/runs/UNIQUE_RUN" \
  --expect macos-arm64,debian13-bundled,ubuntu24,windows-x64
```

Build the archive from the specified checkout. Record the actual source commit
and any local patch. Each run directory must be new. The controller records
the archive checksum and a manifest of the native runtime files. It sends
these files and the archive to configured remote hosts. Local configuration
and controller scripts stay on the controller. Results include private paths
and logs. Do not commit them. Keep failed runs and rerun selected profiles
with `--only` in a fresh directory. Use the collector's `--select` option to
identify the accepted runs explicitly.

Run `python3 -B "$checks/test_matrix.py"` for offline controller tests.
These tests use temporary fixtures and simulated transfers. They provide no
evidence that a platform built or ran the R package.
