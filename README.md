# Code3 Ingest

Code3 Ingest is a local YouTube content preparation and publishing tool. It downloads a YouTube video, inspects and edits the footage, transcribes and generates metadata with OpenAI, creates a thumbnail and a short AI-generated cold open, and prepares the result for human approval in a web dashboard.

After approval, a Playwright browser worker can publish the video publicly through YouTube Studio.

> [!WARNING]
> The upload step is immediate and public. Only approve a video after reviewing the preview, 10-second intro, audio, thumbnail, title, description, and tags.

## Features

- Web dashboard for ingesting YouTube URLs and reviewing staged jobs
- `yt-dlp` download of the original YouTube video
- Third-party watermark detection
- Local faster-whisper transcription
- Intro/outro and post-production content detection
- AI-generated 10-second cold open with synthesized voice
- AI-generated title, description, chapters, tags, and thumbnail text
- Automatically selected and styled thumbnail
- Approval, retry, delete, and status polling
- Automated YouTube Studio upload using a persistent Chromium profile
- Progress and error details stored beside each staged video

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

The upload worker needs an authenticated YouTube session. Sign in manually once:

```bash
.venv/bin/python upload_worker.py --login
```

This opens Chromium using the local `chrome_profile/` profile. Complete the YouTube sign-in in the browser, then return to the terminal and press Enter to close the browser.

Re-run sign-in whenever YouTube requires authentication or the session has expired.

## Usage

Start the dashboard and upload worker:

```bash
./start.sh
```

Then:

1. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).
2. Paste a YouTube video URL and choose **Process Video**.
3. Watch the job progress through download, transcription, editing, metadata generation, and thumbnail creation.
4. Preview the staged video and generated metadata.
5. Approve and publish only after confirming the result.

The browser worker checks `staging/` every 10 seconds for approved jobs.

## Processing Pipeline

For each YouTube video ID, the system creates `staging/<video_id>/` and:

1. Reads source metadata.
2. Downloads the original video with `yt-dlp`.
3. Rejects footage containing detected third-party creator branding or watermarks.
4. Transcribes timestamped audio locally with faster-whisper.
5. Detects unwanted opening, closing, or post-production segments and trims them.
6. Generates and renders a 10-second cold open with OpenAI text and speech.
7. Transcribes the final video and generates title, description, chapters, and tags.
8. Builds a thumbnail and prepares the job for approval.

## Staged Files

Each job in `staging/<video_id>/` may contain:

- `raw.mp4` - downloaded source before processing
- `video.mp4` - final preview and upload candidate
- `thumbnail.jpg` - generated thumbnail
- `meta.json` - title, description, tags, chapters, and quality notes
- `progress.json` - current processing status
- `approved.flag` - approval marker used by the upload worker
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

Process a video directly:

```bash
.venv/bin/python -c "from ingest_worker import ingest_single_url; ingest_single_url('https://www.youtube.com/watch?v=VIDEO_ID')"
```

## Logs

Runtime logs are written to:

- `logs/dashboard.log`
- `logs/upload.log`

`start.sh` rotates log files before launching the services.

Processing errors are also stored in `staging/<video_id>/error.json`. Upload failures include `upload_error.png` when Chromium can capture a screenshot.

## Project Structure

- `dashboard.py` - FastAPI dashboard and job API
- `templates/index.html` - approval dashboard interface
- `ingest_worker.py` - download, transcription, metadata, and thumbnail pipeline
- `intro_builder.py` - cold-open script, voice, and video assembly
- `quality_gate.py` - watermark and intro/outro quality checks
- `upload_worker.py` - approved-job polling and YouTube Studio automation
- `start.sh` - environment setup and local service launcher
- `staging/` - per-video processing and preview files
- `chrome_profile/` - persistent YouTube browser session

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

YouTube Studio interface changes can break selectors. Re-authenticate with `upload_worker.py --login`, review `upload_error.png` and `error.json`, and check `logs/upload.log`.

### A job is stuck processing

Open its `progress.json` or `error.json` in `staging/<video_id>/`, and inspect `logs/dashboard.log`.
