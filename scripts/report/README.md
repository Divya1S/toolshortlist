# Progress report generator

Builds the PDF progress report from the result files. No number in the report is typed by hand.

```
python3 scripts/report/figures.py . /tmp/report            # figures + numbers.json from results/, runs/
python3 scripts/report/build_report.py . /tmp/report /tmp/report/report.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf=docs/progress-report-stages-0-2.pdf file:///tmp/report/report.html
```

`figures.py` needs matplotlib; `build_report.py` reads `results/diagnostics/*.txt` (written by `scripts/diagnostics/`)
and embeds `docs/stage1-steps.png`.

`build_summary.py` takes the same arguments plus an optional font size in points (default 9.9) and produces the
two-page summary (`docs/summary-two-pages.pdf`); it is printed to PDF the same way.

## Second report (`docs/Report2-full.pdf`, and the part sent as `docs/Report2.pdf`)

```
python3 scripts/report/build_report2.py . /tmp/report2 /tmp/report2/report2.html
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --no-pdf-header-footer --print-to-pdf=docs/Report2-full.pdf file:///tmp/report2/report2.html
```

`build_report2.py` draws its own figures and reads `results/*.json`, `runs/*/summary.json` and the files in
`results/diagnostics/` (see `scripts/diagnostics/README.md` for the script behind each file). Every sentence
that depends on the sign or size of a number is guarded by an `assert`, so the build fails if the files no
longer support the text.

The second report is sent in parts. `build_update.py` takes the same three arguments plus a part number, runs
`build_report2.py` and assembles one part under its own summary; print its HTML to PDF the same way.

- part 1 → `docs/Report2.pdf`: review, corrections to the first report, the headline under two averages
- part 2 → `docs/Report3.pdf`: why hard negatives hurt (the key-name shortcut)

The date of each part is in the `DATE` table at the top of `build_update.py`.
