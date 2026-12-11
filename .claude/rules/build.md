---
paths:
  - "Dockerfile"
  - ".dockerignore"
  - "env.yaml"
  - "env.lock"
  - "requirements*.txt"
  - "requirements.lock"
  - "spike/lock.py"
  - "tests/test_lock.py"
  - "cloudbuild.yaml"
  - ".github/workflows/**"
---

# Build

Each entry here was measured or negotiated, not defaulted.

**Model files are curled from the GitHub release**, not fetched with
`mfa model download`, because that goes through the unauthenticated GitHub
API and rate-limits CI builds. The acoustic zip is pre-extracted so nothing
unpacks per request. The dictionary asset lands as
`english_us_arpa.base.dict`; the file the aligner loads is built from it.
That layer is first in the Dockerfile because it depends on nothing else, so
it survives every dependency change.

**The build is locked (#22).** The shipped stage installs only `env.lock` and
`requirements.lock`, which `spike/lock.py` writes by solving `env.yaml` and
`requirements.txt` in the Dockerfile's base image (about 30 s). Rerun it after
editing an input, and only then: every package the inputs leave unpinned can
move. It re-solves `env.lock` only when `env.yaml` has changed since the lock
was written, so a `requirements.txt` edit can't move a conda package; delete
`env.lock` to force a conda re-solve. `requirements.lock` is re-solved every
run because pip resolves against the conda environment. Measured on November 7,
2026, a solve a few hours after that morning's build differed from it in 18 of
287 conda packages, the BLAS/LAPACK metapackage builds among them (libopenblas
itself stayed at 0.3.34), and pip picked FastAPI 0.162.2 and Pydantic 2.14.3
over the image's 0.162.0 and 2.14.2. `requirements.lock` holds only what pip
installs over the conda environment, read from `pip install --dry-run --report`
after the conda install, so pip never replaces a conda package.
`--require-hashes` turns a dependency missing from it into a failed build
instead of an unpinned download. Don't add `pip check` to the build: it already
fails on MFA's `seaborn` requirement, which the conda package doesn't install.
micromamba checks each package's md5 from the explicit lock (a wrong one aborts
the install). Each lock's first line carries the sha256 of its input, and
`tests/test_lock.py` fails when it no longer matches; the `test` stage copies
the inputs and locks so CI runs that check. The base image is pinned by its
index digest and the two model assets by sha256. GitHub's API has no digest for
those 2024 assets, so their hashes were computed from the downloads. The apt
packages (`ca-certificates`, `curl`, `unzip`) stay unpinned because they only
fetch and unpack files whose checksums are checked. `requirements-dev.txt`
stays unlocked because it only adds pytest, httpx, and their dependencies to
the `test` stage, which doesn't ship. The local `.venv` installs
`requirements.txt` unlocked, so it can run a newer FastAPI than the image.

**CI deploys `main` to Cloud Run (#50).** The Workload Identity provider
accepts only this repository's ID, `refs/heads/main`, and `push` events, and the
deployer account holds only the roles the README's setup lists, each on its one
resource. So nothing short of a merge to `main` exercises the deploy job; on a
pull request it shows as skipped. The repo's Actions logs and artifacts are public:

- The project ID and the provider are secrets, not variables, so they're masked
  wherever they appear, including inside the image path and the deployer's email.
  The project ID is also the client's name.
- The project number is masked, read from the provider. The service's legacy
  `…-uw.a.run.app` URL doesn't contain it, so the deploy runs with user output
  off rather than printing that URL.
- `DOCKER_BUILD_SUMMARY` and `DOCKER_BUILD_RECORD_UPLOAD` are off because the
  `.dockerbuild` artifact names the image unmasked.

The deploy passes only `--image`, so CPU, memory, the secret, and the rest stay
as they were set by hand. The concurrency group stops deploys from overlapping
but doesn't order them, so the deploy step skips when `main` has moved past its
commit. A rollback with `update-traffic --to-revisions` pins traffic, and later
deploys serve nothing until `--to-latest`. `provenance: false` keeps the push a
single amd64 manifest like Cloud Build's.
