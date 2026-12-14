# Security policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report them privately with
GitHub's **"Report a vulnerability"** button on the repository's **Security** tab
(private vulnerability reporting). Include the steps to reproduce and the impact.
You should get a first answer within 7 days.

## Supported versions

Only the latest version on the `main` branch receives security fixes.

## How the project protects users

- **Uploads are untrusted.** Photos, videos and CSV files are checked for size, type and
  pixel count before processing ([`src/safetyai/uploads.py`](src/safetyai/uploads.py)),
  including protection against "decompression bomb" images.
- **Public demo privacy.** In demo mode each visitor's photos and incidents are stored in a
  private, temporary folder (random 128-bit ID) and deleted after 3 hours. Uploaded videos
  are deleted right after the check.
- **Model integrity.** The PPE model is downloaded over HTTPS and used only if its SHA-256
  matches the pinned value, because PyTorch `.pt` files can run code when loaded.
- **Safe output.** All text shown in the dashboard is HTML-escaped, and database queries
  use parameters (no SQL built from user input).
- **No secrets in code.** Webhook URLs come from environment variables.
- **Automated checks.** Dependabot watches dependencies, and CodeQL scans the code on every
  push.

## Deployment advice

The API has no login. Run it only on a trusted network, or put it behind a reverse proxy
with authentication and HTTPS. Do not expose camera streams or the API directly to the
internet.
