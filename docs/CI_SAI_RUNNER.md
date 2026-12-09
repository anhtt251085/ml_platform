# CI with SAI + QEMU on a private self-hosted runner

The hosted CI (`.github/workflows/tests.yml`) never has the SAI compiler: SAI-dependent tests skip there. The
workflow `.github/workflows/sai-selfhosted.yml` runs the **whole** suite with SAI, the MCU toolchains and QEMU on a
machine you control, which holds a pre-installed SAI checkout. SAI Core is proprietary and must never become public:
the workflow never checks out, caches, installs, downloads or uploads it, and only a redacted test report leaves the
machine.

## What the job does

| | |
|---|---|
| Runs on | `runs-on: [self-hosted, sai]`: only a runner you registered with the `sai` label |
| Runs for | manual runs (*Actions → SAI + QEMU (self-hosted) → Run workflow*, needs write access); pull requests **whose branch is in this repository** (not drafts, not documentation-only changes; nothing runs on a plain push or after a merge to `main`). A pull request from a fork is skipped (`github.event.pull_request.head.repo.full_name == github.repository`); the workflow has no `pull_request_target` trigger |
| Enabled by | the repository variable `SAI_RUNNER_ENABLED=true` (*Settings → Secrets and variables → Actions → Variables*). Without it the job is skipped, so nothing waits for a runner that does not exist |
| Blocking | no: `continue-on-error: true` until you make it required (below) |
| SAI | `SAI_REPO` from the runner's environment; SAI runs in place through `bin/sai` (the job sets `SAI_BIN` empty so a `sai` on `PATH` is not used). The job checks the checkout's git state before and after the run and fails if it changed |
| Output | console: totals and the ids of failing tests only (`pytest --tb=no`); artifact `junit-sai-qemu`: test names, times and outcomes, without messages, tracebacks or captured output (`tools/ci_junit_redact.py`), kept 14 days |
| Cleanup | the test data directory (`$RUNNER_TEMP/saiplat`: SAI builds, packages, firmware) and untracked workspace files are deleted at the end of every run, failed or not |

The full pytest log and the unredacted JUnit report are written on the runner only, under `SAI_CI_LOG_DIR` (if
set; otherwise `$RUNNER_TEMP`, which the runner wipes after the job). Read failures there.

## Setting up the runner machine

Linux x86-64, 4+ cores, 16 GB RAM, ~20 GB disk; a dedicated machine or VM that runs nothing else, owned by the
SAI team (it holds the SAI source).

1. **System packages** (Ubuntu 24.04):

       sudo apt-get install -y git python3 python3-venv build-essential \
           gcc-arm-none-eabi libnewlib-arm-none-eabi qemu-system-arm qemu-system-misc

   `arm-none-eabi-gcc` and `qemu-system-arm` (Cortex-M7 MPS2-AN500 board), `qemu-system-riscv32` (MD6605 virt board).

2. **xPack RISC-V GCC 13.2.0-2** (MD6605 builds), pinned and checksummed as in the hosted `toolchains` job:

       curl -fsSL -o /tmp/xp.tgz https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v13.2.0-2/xpack-riscv-none-elf-gcc-13.2.0-2-linux-x64.tar.gz
       echo "52545afb900200fbf65fe05f7ce7090b8a42c64091f4f5d43cae6bb68ea2434a  /tmp/xp.tgz" | sha256sum -c -
       sudo mkdir -p /opt/xpack && sudo tar -xzf /tmp/xp.tgz -C /opt/xpack

3. **The SAI checkout**, cloned by a person with access, outside any runner work directory, read-only for the runner
   user:

       sudo mkdir -p /srv/sai && sudo chown sai-admin /srv/sai
       git clone <private SAI remote> /srv/sai/mcu_edge_ai        # as sai-admin, not as the runner user
       sudo chmod -R a-w /srv/sai/mcu_edge_ai                       # the runner may read and run it, not change it

   Update it deliberately (`git pull` by the SAI team), never from a workflow. The runner user needs no git
   credentials for it.

4. **A dedicated runner user** without sudo: `sudo useradd -m -s /bin/bash gh-runner`.

5. **Register the runner** (*Settings → Actions → Runners → New self-hosted runner*, Linux x64) as `gh-runner`,
   with the `sai` label, then install it as a service:

       ./config.sh --url https://github.com/<owner>/<repo> --token <registration token> \
           --labels sai --name sai-qemu-01 --unattended
       sudo ./svc.sh install gh-runner && sudo ./svc.sh start

   Prefer a runner registered to this repository only (or a runner group limited to it), never one shared with
   public repositories.

6. **Runner environment**: the `.env` file in the runner directory is read by the runner service and becomes the
   environment of every job:

       SAI_REPO=/srv/sai/mcu_edge_ai
       SAI_MD6605_GCC=/opt/xpack/xpack-riscv-none-elf-gcc-13.2.0-2/bin/riscv-none-elf-gcc
       SAI_CI_VENV=/home/gh-runner/sai-ci-venv          # optional: persistent Python venv (default ~/sai-ci-venv)
       SAI_CI_LOG_DIR=/home/gh-runner/sai-ci-logs       # optional: keep full logs on the machine

   Restart the service after editing it (`sudo ./svc.sh stop && sudo ./svc.sh start`). `SAI_REPO` is a path on
   the runner, not a GitHub secret: nothing about SAI is stored in GitHub.

7. **Turn it on**: set the repository variable `SAI_RUNNER_ENABLED` to `true`, then run the workflow manually once
   and check it passes (about 25 minutes on 4 cores; the first run also creates the venv and installs CPU torch).

### Python

The job keeps a venv at `SAI_CI_VENV` and runs `pip install -r requirements.txt` (and CPU torch) into it on every
run, which is quick once installed. Python 3.12 or newer. To start clean, delete the directory.

### Optional: PostgreSQL

Not needed. To also run the PostgreSQL-only tests there, give the runner a local PostgreSQL 16 and add
`SAI_TEST_PG_URL=postgresql://user@localhost:5432/postgres` to `.env` (`tests/test_production.py` and
`tests/test_concurrency_stress.py` create and drop their own databases).

## Making it a required check

Once the runner has passed for a while:

1. remove `continue-on-error: true` from the `sai-qemu` job;
2. *Settings → Branches → Branch protection (or Rulesets) for `main` → Require status checks*: add
   `full suite with SAI + QEMU (self-hosted)`.

Pull requests from forks never run the job, so a required check would block them: maintainers re-run such a change
from a branch in this repository after reviewing it (push the reviewed commits to a branch here, or merge it into a
staging branch), which runs the job on trusted code.

## Security notes

- **Why fork pull requests must never reach the runner.** A pull request's workflow runs the pull request's own code:
  its tests, its `conftest.py`, its version of the workflow file. On a fork, anyone on the internet writes that
  code. On this runner it would run as the runner user next to the SAI checkout, and could read and exfiltrate SAI
  Core (send it to any host, print it into a public log, upload it as an artifact), plant a backdoor for later
  runs (the runner is persistent, unlike hosted runners), or steal the runner's registration. The job condition
  skips fork pull requests; never add `pull_request_target`, `workflow_run` or `issue_comment` triggers to this
  workflow, and never check out a fork's head in it.
- **Fork workflow approvals are not enough.** GitHub's "require approval for fork pull requests" is a useful second
  layer (*Settings → Actions → General → Fork pull request workflows*: require approval for all outside
  collaborators), but an approval is easy to give by mistake: the job condition is the guard.
- **People with write access are trusted.** A branch in this repository and a manual run both come
  from people with write access, who could also change this workflow. Keep write access to the people who may see
  SAI Core, and protect `main`.
- **Outputs.** Test failures can quote SAI output (plans, generated C, compiler messages, paths of the checkout):
  the console shows totals and failing test ids only, the uploaded report is redacted, and the data directory with
  SAI builds is deleted after each run. Do not add steps that print SAI output, upload other files, or cache
  directories from the runner. If the repository is public, its Actions logs and artifacts are public too.
- **Least privilege.** The workflow token is read-only (`permissions: contents: read`) and the checkout does not
  persist it. The runner user has no sudo, cannot write the SAI checkout, and the machine should allow outbound
  traffic only to GitHub and the package registries the job installs from.
- **One job at a time, nothing left behind.** One runner process runs one job at a time; the workspace is cleaned
  (`git clean -ffdx`) and the test data removed after each job. Re-image the machine if it might have run untrusted
  code.
