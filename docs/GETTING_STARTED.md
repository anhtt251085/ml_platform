# Getting started

This guide walks a new user from an empty account to a first model running on a microcontroller. The app links to its sections from every page's help text; it is served by the app at `/docs/getting-started`.

## First-run guide

The first time you sign in, the app opens **Getting started**: four short steps that end with a trained model and its numbers on your board. Your progress is saved on the server, so you can leave and come back from any device. Dismiss it at any time; reopen it from **Getting started** in the menu.

1. **Pick a board.** Choose the microcontroller you will deploy on. Each card shows its RAM, flash and clock, and how much of that a model may use.
2. **Get data.** Upload a CSV, record live from a sensor, or start from a sample (synthetic demo data).
3. **Train a first model.** One click trains the smallest model size for a short run, so it finishes in a few minutes.
4. **See the results.** Accuracy, and the model's RAM, flash and latency on your board against that board's budget, with next steps.

## Tours

**AutoML**, **Board Farm** and **Model Studio** each have a short tour that points at the parts of the page, one at a
time. It starts by itself the first time you open the page. Move with **Next** and **Back** (or the arrow keys while
the tour card has focus), close it with **Esc** or the close button. The page stays usable while a tour is open, and
a step whose part is not on your page (a button your role does not have) is skipped.

Each tour is remembered for your account, on any device. Replay it with **Take the tour** next to the page's
**Help** link, or from the list of tours at the top of **Getting started**.

## Welcome email

When your administrator creates your account, or when you first sign in with single sign-on, you may get a welcome
email with these next steps (if your platform sends email). It never contains your password or a sign-in link.
Turn the platform's emails off under **Security › Email**.

## Boards

A board's **budget** is the part of its memory a model may use; the rest stays free for your application.

- **Sanken MD6605**: small RISC-V power-control MCU, 8 KB RAM, 128 KB flash, 66.7 MHz. A model may use up to 6 KB of RAM and 64 KB of flash. Good for simple sensor models (gas sensing, motor current, small vibration models).
- **STM32H753 (Arm Cortex-M7)**: 512 KB RAM, 2 MB flash, 480 MHz. A model may use up to 260 KB of RAM and 1 MB of flash. Good for audio, larger vibration and activity models, or several models at once.

More boards are on the roadmap; they show as *coming soon* in the catalog. The **Compiler & targets** page lists every target the platform supports.

## Data

The **Data** page lists every dataset of your organisation: uploaded, recorded, imported or generated. Ways to bring data in:

- **Upload a file**: a CSV with one row per sample (one column per sensor channel, plus a `label` column), an NPZ with arrays `X` and `y`, or for audio a ZIP of `<label>/<clip>.wav` folders. The new-project wizard shows the exact columns each model type expects.
- **Record live**: on **Data → Recordings & labelling**, start a live capture, stream samples from a sensor board or gateway, mark what is happening as it happens, then cut the recording into a training dataset.
- **From a link, a cloud bucket or a database**: HTTPS links, S3 / GCS / Azure Blob, InfluxDB and PostgreSQL (**Data → Cloud & database**).
- **Synthetic demo data**: every model type can generate a demo dataset with the physics of its task, so you can try the whole pipeline before you have data.

Licences matter: data marked *research-only* trains models that are evaluation only.

## Sample projects

Sample projects create a synthetic dataset and a pre-filled first project in one click. They exist for every use case the model pool covers, among them:

- **Vibration: bearing fault**: inner-race, outer-race and ball defects from a 3-axis accelerometer.
- **Audio: keyword spotting**: a few command words in one second of 16 kHz audio.
- **Gas sensing**: odour classes from an 8-sensor metal-oxide array.
- Vibration anomaly detection, motor current faults, DC arc faults, DC/DC converter faults, battery state of health, activity and fall detection, ECG rhythm and thermal presence.

All sample data is **synthetic demo data**, labelled as such everywhere it appears. The pipeline, plans and resource numbers you get are real; the accuracy says nothing about how a model will do on your machines. Clicking a sample twice reuses its dataset and the project already training on it.

## Projects

A project is one end-to-end run: train several model sizes, quantize to INT8, find the best plan for each board, compile, verify the deployed C program bit-exactly, and build a package. Start one from **New project** (model type, data, preprocessing, board and goal, review) or from a sample. Open a project to follow its training monitor and log, then see:

- **Accuracy** of the float model, the INT8 model and the deployed C program.
- **RAM, flash and latency** on each board, each with an evidence label (exact, measured, calibrated or estimate).
- What-if sliders, battery-life estimates and a comparison with other runtimes.

## Results

The results step of the first-run guide shows the model's RAM and flash next to the board's budget as a bar: under 100 % fits. Latency is compared with the time between two windows of your signal: below it, the model keeps up with the sensor in real time. When the compiler is not installed on a server (some trial and on-premises installs), training still finishes and the guide shows rough estimates, clearly marked.

## AutoML

**AutoML** (research role) searches model families, sizes and training settings for your dataset under the board's memory and latency limits, and shows the accuracy / resource trade-off as a Pareto front. Start a study from a dataset; a preview shows what the study will try and a prior accuracy range before it starts. Freeze a selection to turn it into a project.

## Board farm

The **Board Farm** runs your compiled model on real or emulated boards: it builds a test harness around the package, checks outputs bit-exactly against the deployed program and, on physical boards, measures cycles and stack. Start a run from a finished project's page (**Flash & measure**). Emulated boards run the real firmware but do not measure latency.

## Model Studio

**Model Studio** (research role) is where researchers design new model types for the pool: the input contract, labels and layer lists per size. A fit check builds the model for every board in seconds, before any training. Published model types appear in the pool for everyone.

## Packages

**Compiled packages** lists every package your projects produced: C sources, runtime, headers, manifest, memory certificate and signature, with the model and the report. Packages leave the platform after a manager's approval: request a download from the project page; a manager approves it on this page. Every request, decision and download is audited.

## Admin

Organisation admins manage users and roles (engineer, researcher, manager, admin), single sign-on, two-factor sign-in, API tokens, the IP allowlist and lab agents on the **Admin** page. Invite your team there: engineers build projects, managers approve package downloads, researchers use AutoML and Model Studio. The **Onboarding** tab shows how far each of your users got in Getting started (and, for the whole organisation, how many reached each step), so you can help those who are stuck.

## Getting help

Every page has a short help line and a link back to the matching section of this guide. Your SAI contact can upgrade your plan, add boards to the farm or help with your data.
