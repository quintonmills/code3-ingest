# Code3 Ingest

Code3 Ingest is a local YouTube content preparation and publishing tool for Airport Bodycam and Traffic Stops. It discovers candidates manually, prepares them in two stages, presents source screenshots and AI-generated copy for human approval, creates a final thumbnail and cold open, and only then prepares the video for a separate human upload approval.

The upload worker never publishes a video without an explicit approval marked from the **Pipeline & Queue** view.

> [!WARNING]
> The upload step is immediate and public. Only approve a video after reviewing the preview, 10-second intro, audio, thumbnail, title, description, and tags.

## Features

- Pipeline and Agent Dashboard views
- Manual paired Airport Bodycam and Traffic Stops Scout
- YouTube searches for `"body cam airport"` and `"bodycam traffic"`, filtered to Today and sorted by view count
- Sequential candidate triage and processing
- Three full-resolution source screenshots for pre-render review
- `yt-dlp` download of the original YouTube video
- No automatic watermark rejection; every discovered candidate is staged for human inspection
- Local faster-whisper transcription
- Intro/outro and post-production content detection
- AI-generated 10-second cold open with synthesized voice
- AI-generated title, description, chapters, tags, and thumbnail text
- Automatically selected and styled thumbnail
- Separate pre-render, post-render, and upload approval stages
- Delete controls for every Pipeline job state
- Automated YouTube Studio upload using separate persistent Chromium profiles
- Progress and error details stored beside each staged video

## Agent Dashboard

![Agent Dashboard](docs/assets/agent-dashboard.png)

The **Agent Dashboard** tab is for manual Scout discovery and pre-render review:

1. Click **Run Scout Now**.
2. Scout searches both niches, skips seen videos and blocked source channels, and triages candidates sequentially.
3. Up to one qualifying video per channel is downloaded to `staging/<channel_id>/<video_id>/`.
4. Scout generates draft packages for the **Pre-Render Approval Queue**.
5. Review the three screenshots, title, description, narration script, and optional natural-language visual edit.
6. Choose **Approve & Render Video** or **Reject & Delete**.

Scout never runs in the background or from a timer.

The Agent Dashboard activity feed refreshes every second. It shows download byte
counts for each stream, transcription progress, and streamed OpenAI triage,
metadata, and trim output. Updates are throttled and represent data received by
the application, not individual network bytes or the model's internal timing.
The latest update for each stage is retained in `agent_config/activity_log.json`,
including generated text.

### Scout Scope

Scout uses **`body cam airport`** and **`bodycam traffic`**, with YouTube filters for videos uploaded today and 4-20 minutes long, sorted by view count. Source videos must be between **10:00 and 15:00**, inclusive; live videos and candidates whose duration cannot be verified are skipped. This limit applies to Scout, not manual URL submissions.

It prioritizes genuine POV bodycam or dashcam footage involving airport law enforcement or roadside traffic stops, respectively. It rejects documentaries, news reports, narrated compilations, CCTV-only footage, reenactments, pranks, travel clips, and unrelated entertainment. Seen IDs and blocked source channels are shared across both searches.

### Fixed Tags

Airport metadata uses this fixed tag set:

```text
#bodycam#bodycamfootage#policebodycam#arrest#airportbodycam#airport
```

Traffic metadata uses `#bodycam#bodycamfootage#policebodycam#arrest#trafficstop#trafficstops`.

## Requirements

- macOS
- Python 3
- FFmpeg and FFprobe
- Homebrew, for automatic FFmpeg installation
- Chromium, installed by Playwright
- An OpenAI API key
- A YouTube account with access to YouTube Studio

## Public portfolio deployment on Render

The included `render.yaml` deploys the existing dashboard and Agent Dashboard as
one Render Docker web service. It uses a paid Standard instance and a paid 1 GB
persistent disk; review Render's current prices before deploying. The disk holds
only the daily usage counter. Jobs, videos, configuration changes, and activity
are temporary and may disappear on restart or deployment. Jobs older than 24
hours are removed when another Scout or ingest starts.

1. Push the repository to GitHub without `.env`, browser profiles, staging files,
   or logs. The Docker build excludes local runtime data.
2. In Render, create a Blueprint from the repository and review the service and
   disk charges. Set `OPENAI_API_KEY` in Render when prompted, not in Git.
3. Deploy and open the service's Render URL. `/healthz` is the health check.

This mode is public and shared: visitors can see and delete one another's jobs.
It performs real downloads, transcription, OpenAI calls, and rendering, but YouTube
publishing is disabled. A single task runs at a time; requests while busy are
rejected. There are at most three Scout/manual-ingest starts and three render
starts per UTC day. Scout checks up to five candidates per channel. Source
videos must have a known duration of at most 20 minutes and a source download
size of at most 500 MiB; Scout retains its existing 10–15 minute filter.

The daily counter survives restarts on the attached disk. These limits are not a
hard dollar cap: one Scout run can make multiple API calls, and Render, OpenAI,
and network usage can still incur charges. Configure provider-side spending
limits and alerts where available. If the quota disk is unavailable, the service
fails to start rather than bypassing the counter. Do not scale this configuration
to multiple instances or workers. YouTube may restrict downloads from cloud IPs;
check the activity feed and service logs if a download fails.

The hosted settings apply only when `PORTFOLIO_MODE=1`. The normal macOS local
workflow, including YouTube publishing, is unchanged.

The provided `setup.sh` script creates a virtual environment, installs Python dependencies, and installs Playwright Chromium. The `start.sh` script installs FFmpeg with Homebrew when it is missing and starts the services.

## Installation

Clone the repository, enter it, and run:

```bash
./setup.sh
./start.sh
```

Setup creates `.venv` if it does not exist, installs packages from `requirements.txt`, and installs Playwright Chromium. Re-run `./setup.sh` when dependencies change or Chromium needs to be installed again.

Startup installs FFmpeg and FFprobe with Homebrew if needed, copies `.env.example` to `.env` when `.env` is missing, and starts the dashboard and upload worker.

On first run, open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Configuration

Create or edit `.env` in the project root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Do not commit `.env`. It is ignored by Git along with browser profiles, staging files, logs, databases, and virtual environments.

## YouTube Sign-In

The upload worker needs an authenticated YouTube session for each channel. Sign in separately:

```bash
.venv/bin/python upload_worker.py --login --channel airport
.venv/bin/python upload_worker.py --login --channel traffic
```

Each command opens its own Chromium profile under `profiles/`. Complete sign-in, select the intended YouTube channel, return to youtube.com, and press Enter. The dashboard reports whether sign-in was verified at the last login; this is not a guarantee that the session remains valid or that the correct YouTube channel is selected.

On startup, an existing `chrome_profile/` is copied to `profiles/airport/` if the destination does not exist. Stop the old upload worker and close its browser first: migration is deferred while the old profile is open. Restart the services afterward. Existing single-channel staging folders are moved to `staging/airport/` on startup, preserving their contents.

Re-run sign-in whenever YouTube requires authentication or the session has expired.

## Usage

Start the dashboard and upload worker:

```bash
./start.sh
```

Then:

1. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).
2. Use **Pipeline & Queue** for direct URLs and all staged jobs; choose the destination channel for each URL.
3. Use **Agent Dashboard** for the manual Scout and pre-render approvals.
4. Watch Stage 1 create screenshots and a draft package without starting FFmpeg.
5. Review and approve the draft to enter Stage 2.
6. Review the rendered video and metadata in **Pipeline & Queue**.
7. Choose **Approve for Upload** to mark it for YouTube publication, or **Reject & Delete** to remove it.

Use the channel filter pills to filter cards in either view. Upload approval starts the browser using that channel's configured profile; the worker also checks both channel folders every 10 seconds for approved jobs. Sign in in the browser if prompted. Jobs disappear from the Pipeline view after YouTube confirms publication or confirms the video will be public after processing. Before retrying a failed upload, check YouTube Studio for a previously published copy; an interrupted upload is not retried automatically.

## Processing Pipeline

For each channel and YouTube video ID, the system creates `staging/<channel_id>/<video_id>/`.

### Stage 1: Draft

1. Reads source metadata.
2. Downloads `raw.mp4` with `yt-dlp`.
3. Extracts screenshots at 15%, 50%, and 85% of the source duration.
4. Transcribes timestamped audio locally with faster-whisper.
5. Generates title, description, chapters, tags, thumbnail text, narration, and trim boundaries.
6. Saves `draft_plan.json` and stops before FFmpeg rendering.

Stage 1 never rejects a video for a watermark. Watermarks are inspected only by the human reviewer.

### Stage 2: Render

1. Applies a human-edited title, description, narration, and optional visual-edit instruction.
2. Trims the source to the detected boundaries.
3. Applies an optional blur or bottom-crop visual edit.
4. Synthesizes the approved narration with OpenAI TTS.
5. Builds the cold open and final `1920x1080` MP4.
6. Builds the thumbnail and metadata.
7. Places the completed video in the Pipeline **Ready** state without automatically creating `approved.flag`.

### Upload Approval

No upload begins until the human clicks **Approve for Upload** in **Pipeline & Queue**. The worker then uploads the approved job sequentially through YouTube Studio.

## Staged Files

Each job in `staging/<channel_id>/<video_id>/` may contain:

- `raw.mp4` - downloaded source before Stage 2
- `preview_1.jpg`, `preview_2.jpg`, `preview_3.jpg` - human-review screenshots
- `draft_plan.json` - Stage 1 metadata and trim plan awaiting pre-render approval
- `video.mp4` - final preview and upload candidate
- `thumbnail.jpg` - generated thumbnail
- `meta.json` - title, description, tags, chapters, and quality notes
- `progress.json` - current processing status
- `approved.flag` - explicit Pipeline upload approval marker
- `upload_attempted.flag` - prevents automatic retry after an interrupted upload
- `error.json` - processing or upload error details
- `upload_error.png` - screenshot captured after an upload failure

The dashboard moves active jobs between processing, ready, approved, and failed states based on these files. Successfully uploaded jobs and their staging folders are removed immediately.

## Running Components Individually

Run the web dashboard:

```bash
.venv/bin/python -m uvicorn dashboard:app --host 127.0.0.1 --port 8000
```

Run the upload worker:

```bash
.venv/bin/python upload_worker.py
```

Prepare a draft directly:

```bash
.venv/bin/python -c "from ingest_worker import prepare_draft; prepare_draft('https://www.youtube.com/watch?v=VIDEO_ID')"
```

Run the manual Scout:

```bash
.venv/bin/python scout_agent.py --run-now
```

## Logs

Runtime logs are written to:

- `logs/dashboard.log`
- `logs/upload.log`

`start.sh` rotates log files before launching the services.

Processing errors are also stored in `staging/<channel_id>/<video_id>/error.json`. Upload failures include `upload_error.png` when Chromium can capture a screenshot.

## Project Structure

- `dashboard.py` - FastAPI dashboard and job API
- `templates/index.html` - approval dashboard interface
- `channel_registry.py` and `agent_config/channels.json` - JSON channel definitions and profile migration
- `scout_agent.py` - manual paired discovery and triage
- `ingest_worker.py` - two-stage download, transcription, metadata, and thumbnail pipeline
- `intro_builder.py` - cold-open script, voice, and video assembly
- `quality_gate.py` - watermark and intro/outro quality checks
- `upload_worker.py` - approved-job polling and YouTube Studio automation
- `setup.sh` - Python environment and Chromium setup
- `start.sh` - local service launcher
- `staging/` - per-channel, per-video processing and preview files
- `profiles/` - separate persistent YouTube browser sessions

## Troubleshooting

### Dashboard does not open

Make sure the process is running and visit [http://127.0.0.1:8000](http://127.0.0.1:8000). Review `logs/dashboard.log`.

### FFmpeg or FFprobe is missing

Install them manually:

```bash
brew install ffmpeg
```

Then verify:

```bash
ffmpeg -version
ffprobe -version
```

### OpenAI authentication fails

Confirm `.env` contains a valid `OPENAI_API_KEY`, then restart the services.

### YouTube upload fails or does not find buttons

YouTube Studio interface changes can break selectors. Re-authenticate with `upload_worker.py --login --channel airport` or `--channel traffic`, review `upload_error.png` and `error.json`, and check `logs/upload.log`.

### A job is stuck processing

Open its `progress.json` or `error.json` in `staging/<channel_id>/<video_id>/`, and inspect `logs/dashboard.log`.
