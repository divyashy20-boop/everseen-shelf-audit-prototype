# Local dashboard and browser QA

See `docs/DEMO_DASHBOARD.md` for source scope, walkthrough and launch commands. This is local Python/HTML development, not Sites hosting or a public deployment.

```powershell
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard build --output runs/demo-dashboard-repeat
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/verify.py --bundle runs/demo-dashboard-repeat
.\.venv-gpu\Scripts\python.exe -m shelf_audit.demo_dashboard serve --bundle runs/demo-dashboard-repeat --port 8798
```

For isolated QA, use `prepare_ui_smoke.py --source runs/demo-dashboard-repeat --output runs/demo-dashboard-qa-repeat`, then serve that folder on an unused port with the same serve command. Run headless Edge with an isolated workspace profile, `--virtual-time-budget=6000`, screenshot path and URL `http://127.0.0.1:PORT/?view=simulation&nonce=UNIQUE_HEX_NONCE`. Repeat the four view names and a 500-pixel narrow window. On Windows, dump-DOM stdout was empty; same-origin nonce callbacks persist results in server stderr, with expected 404 responses.

Place a `capture-records.json` list in the QA folder with entries `name`, `nonce`, `view`, requested `size`, browser `exit_code`, and preserve `NAME.png` per capture. Run:

```powershell
.\.venv-gpu\Scripts\python.exe experiments/demo_dashboard/capture_ui_smoke.py --bundle runs/demo-dashboard-qa-repeat --log PATH_TO_QA_STDERR
```

Checks deliberately use the current 18-box/six-match fixture. Different evidence requires reviewed expectation updates. No human labels are created. Use fresh QA folders or `--records` / `--report` filenames to preserve additional capture histories.
