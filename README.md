# podcast-summarizer

Five Python scripts that turn what piles up every day into short summaries: new podcast episodes, YouTube videos, and unread Gmail and Outlook mail. Whisper transcribes on your computer; Cohere writes the summaries.

| Script | What it does | Needs |
|---|---|---|
| `fetchpodcastinfo.py` | Finds the new episodes of the podcasts you follow on Spotify, downloads them from their RSS feeds, transcribes and summarizes them | Spotify, Cohere, an NVIDIA GPU |
| `wk-onepodcasttranscript.py` | Downloads and transcribes one episode of a podcast you follow | Spotify, ffmpeg |
| `my-youtube-suscriptions.py` | Summarizes today's videos from your YouTube subscriptions, using their captions or, if there are none, the audio | Google, Cohere, ffmpeg. For videos without captions, an NVIDIA GPU, or `ALLOW_CPU_FALLBACK=1` in `.env` to use the processor (slow) |
| `gmail-summarizer.py` | Summarizes unread Gmail messages | Google, Cohere |
| `summarize_outlook.py` | Summarizes unread Outlook or Hotmail messages | Microsoft, Cohere |

## Setup

You need Python 3.10 or newer, and [ffmpeg](https://ffmpeg.org/download.html) for the scripts that say so.

```bash
git clone https://github.com/Davidtar12/podcast-summarizer.git
cd podcast-summarizer
python -m venv venv
venv\Scripts\activate          # macOS or Linux: source venv/bin/activate
pip install -r requirements.txt
```

On Windows, `pip` installs PyTorch without GPU support. To use an NVIDIA GPU, install it first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

Then copy `.env.example` to `.env` and fill in only what your scripts need:

- **Cohere:** a key from the [dashboard](https://dashboard.cohere.com/api-keys).
- **Spotify:** an app from the [developer dashboard](https://developer.spotify.com/dashboard), with `http://127.0.0.1:8888/callback` as its redirect URI.
- **Google:** a Google Cloud project with the Gmail API or the YouTube Data API turned on, and an OAuth client of type "Desktop app". Save its JSON in this folder as `client_secret.json`.
- **Microsoft:** a public client app in Azure with the delegated permission `Mail.Read` (`Mail.ReadWrite` if you use `--mark-read`).

## Usage

```bash
# New episodes since yesterday
python fetchpodcastinfo.py --days-back 1

# One episode: list your podcasts, then choose by number or by part of the name
python wk-onepodcasttranscript.py --list-shows
python wk-onepodcasttranscript.py --show 3 --episode 1 --model small

# Today's videos from your subscriptions
python my-youtube-suscriptions.py --max-videos 5

# Unread mail from the last 2 days
python gmail-summarizer.py --days 2 --max-emails 10
python summarize_outlook.py --days 2
```

`--help` shows the rest of the options of each script. With `--skip-promotions`, the two mail scripts leave out promotional messages; add your own senders to the `PROMO_SENDER_SUBSTRINGS` list at the top of each one.

## Your data

- Audio never leaves your computer. The text does: transcripts and e-mail bodies go to Cohere to be summarized.
- The scripts save their results next to them, as JSON, along with your login tokens. `summarize_outlook.py` also keeps the e-mails it read in `.email_cache.json`. `.gitignore` keeps all of that out of git.
- Your mail stays unread unless you pass `--mark-read`.

## What was tested

On Windows with Python 3.10 and 3.12, each script from start to end, with fake accounts, made-up e-mails, a podcast feed and a video served from the same computer, and fake answers from Cohere. yt-dlp, ffmpeg and Whisper were the real ones, with Whisper on the processor.

Not tested: real Spotify, Google, Microsoft and Cohere accounts, a GPU, macOS and Linux.

## Built with

Python · OpenAI Whisper · faster-whisper · Cohere API · Gmail API · YouTube Data API · Microsoft Graph API · Spotify API
AI-assisted development (Claude, GitHub Copilot) — architecture, requirements, QA validation and debugging by me.

## License

[MIT](LICENSE). Two scripts import `html2text`, which is GPL-3.0-or-later: if you distribute a program that includes it, the whole program follows the GPL.
