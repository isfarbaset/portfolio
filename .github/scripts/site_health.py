"""Daily check that the portfolio and every project site are up and not flagged.

Google Safe Browsing judges the whole isfarbaset.github.io domain, so one
flagged project takes the portfolio down with it. This script asks the
official Safe Browsing Lookup API (v4) about the domain and every site, and
confirms each site loads. Exits non-zero with a summary on stdout if anything
is wrong.

Needs a Google Cloud API key with the Safe Browsing API enabled, in the
SAFE_BROWSING_API_KEY environment variable. Without it, the Safe Browsing part
is skipped with a warning and the per-site checks still run.
"""
import json
import os
import sys
import time
import urllib.request

DOMAIN = "isfarbaset.github.io"
SITES = [
    "portfolio/",
    "netflix-recap/",
    "github-insights/",
    "almanac/",
    "dmv-blooms/",
    "fall-2024-project-team-29/",
    "story-project/",
    "ev-insights/",
]

SAFE_BROWSING_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find?key="
THREAT_TYPES = ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION"]

# Words that make a github.io page look like brand phishing to Safe Browsing.
BRAND_WORDS = ["sign in", "log in", "verify your account", "netflix", "paypal", "apple id"]

# Things a project page must never carry: another company's logo, or a field
# that collects a secret. Any of these fails the check.
RED_FLAGS = {
    "m8 0c3.58 0 0 3.58 0 8": "GitHub's Octocat logo (SVG path)",
    "octicon-mark-github": "GitHub's Octocat logo (icon class)",
    'type="password"': "a password field",
    "personal access token": "a request for an access token",
    "github token": "a request for a GitHub token",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "site-health-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode("utf-8", "ignore")


def safe_browsing(urls, key):
    """Return {url: [threat types]} for every URL Safe Browsing has flagged."""
    body = {
        "client": {"clientId": "site-health-check", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": THREAT_TYPES,
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": u} for u in urls],
        },
    }
    req = urllib.request.Request(
        SAFE_BROWSING_URL + key,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        result = json.load(r)
    flagged = {}
    for m in result.get("matches", []):  # no matches -> {}
        flagged.setdefault(m["threat"]["url"], []).append(m["threatType"])
    return flagged


problems = []

key = os.environ.get("SAFE_BROWSING_API_KEY", "").strip()
check_urls = [f"https://{DOMAIN}/"] + [f"https://{DOMAIN}/{p}" for p in SITES]
if not key:
    print("::warning::SAFE_BROWSING_API_KEY is not set; skipped the Safe Browsing check.")
else:
    flagged, err = None, None
    for attempt in range(2):
        try:
            flagged = safe_browsing(check_urls, key)
            break
        except Exception as e:
            err = e
            if attempt == 0:
                time.sleep(10)
    if flagged is None:
        # Redact the key, which sits in the request URL.
        print(f"::warning::Safe Browsing API call failed: {str(err).replace(key, '***')}")
    elif not flagged:
        print(f"Safe Browsing: no threats on {DOMAIN} or its {len(SITES)} sites")
    else:
        for url, types in flagged.items():
            problems.append(f"Google Safe Browsing flags {url} as {', '.join(types)}. "
                            "Check Search Console > Security issues.")

for path in SITES:
    url = f"https://{DOMAIN}/{path}"
    try:
        code, body = get(url)
    except Exception as e:
        problems.append(f"{url} failed to load: {e}")
        continue
    print(f"{code} {url}")
    lower = body.lower()
    for needle, what in RED_FLAGS.items():
        if needle in lower:
            problems.append(f"{url} contains {what}. Remove it: brand marks and "
                            "credential fields get the whole domain flagged.")
    hits = [w for w in BRAND_WORDS if w in lower]
    if hits:
        print(f"  note: page mentions {hits} (fine in a disclaimer, risky in a heading or button)")

if problems:
    print("\n".join(["", "PROBLEMS:"] + problems))
    sys.exit(1)
