## Remote experiment deployment

- Remote training and evaluation jobs run on `zyh@10.82.1.221` (port `8864`) in `/home/gwj_sdc/zyh/z_guided`.
- Before uploading any `.sh` file from this Windows workspace, convert its line endings to Unix LF. After upload, run `bash -n <script>` on the server before launching a `screen` job.
- Treat an evaluation as successful only when all expected `*_metrics.json` files exist; a completed `screen` session or exit code alone is not sufficient.
