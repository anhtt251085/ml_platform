# Lab setup: connecting the first real board

This is the procedure for adding a physical **NUCLEO-H753ZI (Cortex-M7)** or **Sanken MD6605 EVB** to the board
farm, checking it, and calibrating the latency model with it. Until now every farm run has been on QEMU
(`qemu-mps2-an500`, `qemu-virt-rv32`): outputs are checked bit-exactly, but QEMU counts instructions, not cycles,
so no latency estimate on the platform is `measured` or `calibrated` yet. The first physical board changes that.

Protocol details: [BOARD_AGENT_PROTOCOL.md](BOARD_AGENT_PROTOCOL.md). Agent code: `agent/board_agent.py`.

## 0. What you need

| | NUCLEO-H753ZI (`cortex-m7`) | MD6605 EVB (`md6605`) |
|---|---|---|
| Harness port | `stm32h753-nucleo` | `md6605-evb` |
| Flash / debug | on-board ST-LINK V3, **pyOCD** (`driver: pyocd`) | SEGGER **J-Link** over JTAG (`driver: jlink`) |
| UART | ST-LINK virtual COM port, `/dev/ttyACM*`, 115200 8N1 | USB-UART adapter on the EVB UART, `/dev/ttyUSB*` |
| Cross compiler | `arm-none-eabi-gcc` (Arm GNU Toolchain) | `riscv-none-elf-gcc` (xPack 13.x; or `SAI_MD6605_GCC`) |
| Reference clock | 480 MHz (rev V; rev Y silicon tops out at 400 MHz) | 66.67 MHz |
| Cycle counter | DWT `CYCCNT` | `mcycle` |

A Linux PC (Ubuntu 22.04+/Debian 12 tested) with Python 3.10+, the board on USB, and network access to the
platform. OpenOCD is **not** needed: the agent flashes with pyOCD or J-Link Commander. `uhubctl` with a
per-port-power USB hub is optional (a failing board is power-cycled once before the run is reported failed).

## 1. Create an agent token

Platform → **Admin → Lab agents → Create**. The token is shown once; keep it for step 2. (Partner labs: fill in
the partner name; their agent then only gets runs that target its own boards.)

## 2. Install the agent

From a checkout of this repository on the lab PC:

```bash
# NUCLEO-H753ZI
sudo agent/install.sh --server https://platform.example --token "$SAI_AGENT_TOKEN" \
     --target cortex-m7 --serial /dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_...-if02 --uid <pyocd uid>

# MD6605 EVB
sudo agent/install.sh --server https://platform.example --token "$SAI_AGENT_TOKEN" \
     --target md6605 --serial /dev/serial/by-id/usb-FTDI_... --riscv-gcc /opt/xpack/.../riscv-none-elf-gcc
```

Without board flags (and without `--boards FILE`) the installer asks for each field (guided prompt). Run it with
`--dry-run` first to see every step; nothing is changed and the token is never printed. What it does:

1. checks Linux and Python 3.10+;
2. copies `agent/`, `backend/hil.py` and `harness/` to `/opt/sai-agent` (`--prefix`);
3. creates a venv with `numpy`, `pyserial`, `pyocd`;
4. lists the cross toolchains and probe tools it finds;
5. writes `/etc/sai-agent/boards.json` (`board_agent.py init`, validated against the harness ports);
6. stores the server URL in `/etc/sai-agent/agent.env` (mode 600, root only) and the token in
   `/etc/sai-agent/token/agent.token` (mode 600, owned by the service user, `SAI_AGENT_TOKEN_FILE`), so the agent can
   rotate its own token before it expires (90 days by default, see [OPERATIONS.md](OPERATIONS.md)); the token never
   appears on a command line;
7. registers the boards once (`board_agent.py register`) so a wrong URL or token fails now, not later;
8. installs and starts the `sai-agent` systemd service (user = the sudo caller, added to `dialout`);
9. runs `board_agent.py doctor` and stops with a list of fixes if anything fails.

Install the toolchains and probe software yourself (the installer only checks them):
the Arm GNU Toolchain or `apt install gcc-arm-none-eabi`, the xPack RISC-V toolchain, the SEGGER J-Link Software
Pack (`.deb`, includes the udev rules), and pyOCD's udev rules for ST-LINK
(`pyocd` docs, `udev/*.rules` → `/etc/udev/rules.d/`, then `udevadm control --reload`).

Manual alternative: `python agent/board_agent.py init ...` to write `boards.json`, then
`SAI_AGENT_TOKEN=... python agent/board_agent.py run --server URL --boards boards.json`.

## 3. Doctor

```bash
/opt/sai-agent/venv/bin/python /opt/sai-agent/agent/board_agent.py doctor \
    --boards /etc/sai-agent/boards.json --server https://platform.example      # token from $SAI_AGENT_TOKEN
```

prints a checklist (`[ OK ]`, `[WARN]`, `[FAIL]`, `[SKIP]`, each failure with its fix) and exits 1 when something
blocks runs:

| Group | Checks |
|---|---|
| python | interpreter ≥ 3.10, numpy, pyserial |
| boards | every `boards.json` entry: target, driver, harness port, port ↔ target ↔ driver consistency, unique ids |
| toolchain | the board's cross gcc (version), objcopy (J-Link flashing), QEMU for emulated boards |
| probes | `pyocd list` and the configured probe uid; `JLinkExe` `ShowEmuList`; uhubctl when power cycling is configured; openocd (informational) |
| serial | candidate ports (`/dev/serial/by-id`, `ttyACM`, `ttyUSB`), the configured port exists and is read/write for this user |
| clock | the port's clock vs the reference clock SAI plans for (off-clock runs are stored as `measured_off_clock` and never calibrate); MD6605 UART status |
| platform | `/api/health` reachable, agent token accepted |

`doctor --json` gives the same rows for scripts. With no `--boards` it surveys every toolchain and probe tool
(warnings only).

## 4. Bring-up items only real hardware can settle

* **MD6605 EVB UART**: `harness/ports/md6605_evb.c` has no UART transmit yet (`MD6605_UART_TX` is a stub; doctor
  warns). Fill `port_putc` from the MD6605 SDK (`MDproject` firmware) and check that the core runs at
  66.67 MHz; the port's `CFG` line reports `clock=66666666` as a constant, so correct it if the EVB runs otherwise.
* **NUCLEO-H753ZI clock**: the port programs PLL1 for 480 MHz (VOS0 overdrive, rev V) and reports the clock it
  reached in the `CFG` line. A rev Y part reports 400 MHz: its runs are recorded as `measured_off_clock`, which
  never calibrate (the platform plans for 480 MHz). The register sequences follow RM0433 and are unvalidated on
  silicon until this first board.
* **J-Link interface**: the driver uses `-if JTAG -speed 4000`; change it in `JLinkDriver` if the EVB is wired
  for another interface.
* The first run of each port should be watched on the UART (`screen /dev/ttyACM0 115200`): the harness prints
  `SAI-HIL 1 ...`, `OUT`, `CYC`, `STACK`, `DONE ok`.

## 5. See the board in the farm

Board Farm lists the board within a few seconds (kind `physical`, health = the probe status the agent reports).
`journalctl -u sai-agent -f` shows the agent. A board that fails 3 runs in a row is quarantined until **Reset**.

## 6. Calibrate

Board Farm → **Calibration** → pick the board → **Run calibration** (or `POST /api/boards/{id}/calibrate`, farm
admins). The `calibration` job:

1. builds the reference set for the board's target with SAI: tiny variants of five built-in model types
   (gas-sense, battery-soh, dcdc-fault, bearing-fault, thermal-presence), on Cortex-M7 also MLPerf Tiny AD FC-AE
   and KWS DS-CNN, each under every plan objective (fast, min-ram, min-code); plus two C front ends ahead of a
   small model: the streaming int16 log-band spectrogram and streaming integer MiniRocket (raw windows → front
   end → model);
2. queues one board run per program on that board and waits for the agent (bit-exact output check as for any run);
3. fits per target: `cycles = a·MACs + b` per plan objective and cycles per counted operation per front-end kind,
   stored with the board id and the evidence (`calibration_points`, `calibration_fits`).

Evidence comes from the board's registration (`boards` row), never from the agent's result:
physical at the reference clock → `measured`; QEMU → `emulated_instructions` (RV32 `mcycle` under `-icount`) or
`emulated_icount` (Cortex-M7 SysTick on QEMU's instruction clock). Emulated points never become `measured` and
never enter the latency model. Physical points also go through the normal run path (`boards.complete`): the
`calibration`, `frontend_calibration` and `measurements` tables, so plan latencies switch from `heuristic` /
`sai_cost_model` to `calibrated` (and `measured` for exactly these programs) as soon as the job finishes.

## 7. Emulated vs measured

Board Farm → **Calibration: emulated vs measured** (`GET /api/calibration/report?target=`): per target and
reference program, the emulated count, the fitted estimate (measured fit when a physical board reported, else
the emulated one), the platform's current planning estimate and the physical measurement, with the errors against
the measurement; per objective / front end, the emulated and measured cycles per MAC (or per op) and how far
emulation is off. Run the calibration once on the emulated board of the same target (Board Farm lists
`QEMU-*` boards) and once on the physical board to fill both columns.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `doctor`: serial port no read/write permission | `sudo usermod -aG dialout $USER`, log in again (the service already runs with `dialout`) |
| `pyocd list` shows no probe | udev rules, USB cable (data, not charge-only), ST-LINK firmware update (STM32CubeProgrammer) |
| run fails `board did not finish` | wrong `serial` port, baud, or the UART TX not implemented (MD6605); watch the UART by hand |
| run succeeds but no `measured` | the `CFG` clock is not the reference clock (see step 4), or the board was registered as emulated |
| `agent token rejected` | the token was revoked or mistyped: create a new one (Admin → Lab agents), update `/etc/sai-agent/agent.env`, `systemctl restart sai-agent` |
