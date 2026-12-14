# Code3 Ingest

Code3 Ingest is a local YouTube content preparation and publishing tool for Airport Bodycam and Traffic Stops. It discovers candidates manually, prepares them in two stages, presents source screenshots and AI-generated copy for human approval, assembles a five-part video and thumbnail, and only then prepares the video for a separate human upload approval.

The upload worker never publishes a video without an explicit approval marked from the **Pipeline & Queue** view.

> [!WARNING]
> The upload step is immediate and public. Only approve a video after reviewing the entire render, captions, audio, profanity bleeps, factual claims, thumbnail, title, description, and tags.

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
- Five-part video with an approved opening, mid-video analysis, and outro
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

### Five-part assembly

After draft approval, the renderer applies the approved source trim and visual
edit, transcribes word timestamps locally, and asks GPT-4o for a turning point,
profanity timestamps, middle analysis, and outro. The approved opening script is
used exactly as written, even if its length is outside 25–35 words. OpenAI
`tts-1-hd` generates the three voiceovers. The render contains a preview hook,
bodycam Part A, freeze-frame analysis, bodycam Part B, and a blurred outro.
Captions appear only on the three voiceover segments. Detected profanity is
muted and covered by a tone, including in the preview.

Extended silence is removed where possible without trimming a render that would
otherwise be under eight minutes below that threshold. The final length is
best-effort and can fall outside 8–12 minutes. Transcript and profanity detection
are imperfect, and generated commentary can be wrong: review the entire video
before approving an upload. Transcript and metadata are sent to OpenAI for
planning, and scripts are sent for speech synthesis.

The Agent Dashboard polls the existing activity log for stage and render progress;
no Redis service is needed. Structured events, the transcript, plan, and
voiceovers are cached under the job's `assembly/` directory. Failed renders
remain in the pre-render queue for retry with the approved edits; unchanged
intermediates are reused. The original source and edited footage are retained
until the render and thumbnail succeed.

### Scout Scope

Scout uses **`body cam airport`** and **`bodycam traffic`**, with YouTube filters for videos uploaded today, sorted by view count. Source videos must be no longer than **12:59** (779 seconds); live videos and candidates whose duration cannot be verified are skipped. This limit applies to Scout, not manual URL submissions.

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

The provided `start.sh` script creates a virtual environment, installs Python dependencies, installs Playwright Chromium, and installs FFmpeg with Homebrew when it is missing.

## Installation

Clone the repository, enter it, and run:

```bash
./start.sh
```

The script:

1. Creates `.venv` if it does not exist.
2. Installs packages from `requirements.txt`.
3. Installs Playwright Chromium.
4. Installs FFmpeg and FFprobe with Homebrew if needed.
5. Copies `.env.example` to `.env` when `.env` is missing.
6. Starts the dashboard and upload worker.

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
4. Transcribes words, plans the analysis and outro, and synthesizes all three voiceovers.
5. Trims extended silence, bleeps detected profanity, and builds the five-part `1920x1080` MP4.
6. Builds the thumbnail and metadata.
7. Places the completed video in the Pipeline **Ready** state without automatically creating `approved.flag`.

### Upload Approval

No upload begins until the human clicks **Approve for Upload** in **Pipeline & Queue**. The worker then uploads the approved job sequentially through YouTube Studio.

## Staged Files

Each job in `staging/<channel_id>/<video_id>/` may contain:

- `raw.mp4` - downloaded source before Stage 2
- `preview_1.jpg`, `preview_2.jpg`, `preview_3.jpg` - human-review screenshots
- `draft_plan.json` - Stage 1 metadata and trim plan awaiting pre-render approval
- `assembly/` - cached transcript, plan, voiceovers, and structured progress events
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
- `video_assembly.py` - five-part narrative planning, voiceovers, sanitization, and assembly
- `quality_gate.py` - watermark and intro/outro quality checks
- `upload_worker.py` - approved-job polling and YouTube Studio automation
- `start.sh` - environment setup and local service launcher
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
