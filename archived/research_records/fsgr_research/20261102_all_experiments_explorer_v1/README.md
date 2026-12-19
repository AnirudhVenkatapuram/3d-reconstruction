# FSGR experiment explorer

Open `index.html` for the complete interactive snapshot. Scores/settings are embedded in the HTML; images and raw-source links use this folder's symlinks to shared workspace artifacts. Keep the folder and scratch paths accessible. No external JavaScript/CDN is required.

Tabs cover follow-up priorities, every94-fit campaign task, the complete evaluation ledger, seed consistency, exact rendered images, and coverage/definitions. Click a row for settings, controls and per-view scores. CSV and JSON exports are linked on the page.

`REVIEW.md` gives the interpretation; `FINDINGS.md` lists three-seed native-relative mean wins; `INTEGRITY.json` and `BROWSER_QA.json` record checks. Unscored attempts and historical metadata gaps are retained.

If file links are restricted by your viewer, serve this folder with Python's local HTTP server and open index.html through a forwarded port. Do not publish the folder externally.

To refresh this derived report, run `python build_explorer.py` in this folder, then `/home/qzf7nj/.conda/envs/ns2/bin/python browser_qa.py`. This inventories existing artifacts and scheduler states; it launches no training or metric evaluation. Current prose conclusions must be rechecked if newly completed results change them. Existing experiment directories are never modified.
