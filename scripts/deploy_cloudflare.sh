#!/usr/bin/env bash
# Build the static report and deploy it to Cloudflare Pages.
# Auth: either `wrangler login` beforehand, or export CLOUDFLARE_API_TOKEN (+ CLOUDFLARE_ACCOUNT_ID).
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="${CF_PAGES_PROJECT:-taiwan-tongues-cv-audit}"
python3 scripts/build_site.py --out site
if ! wrangler pages project list 2>/dev/null | grep -q "^│ *${PROJECT} "; then
  wrangler pages project create "${PROJECT}" --production-branch main
fi
wrangler pages deploy site --project-name "${PROJECT}" --branch main --commit-dirty=true
