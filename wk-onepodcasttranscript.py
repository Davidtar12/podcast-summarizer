#!/usr/bin/env python3
"""
wk-onepodcasttranscript.py

– List your followed Spotify podcasts
– Select a show and episode (by index or name)
– Find the show's RSS feed and download the full episode
– Transcribe with OpenAI Whisper
"""
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth

import torch
import whisper
import requests
import feedparser
import urllib.parse
from typing import Optional

# load credentials
load_dotenv()
CLIENT_ID     = os.getenv('SPOTIPY_CLIENT_ID')
CLIENT_SECRET = os.getenv('SPOTIPY_CLIENT_SECRET')
REDIRECT_URI  = os.getenv('SPOTIPY_REDIRECT_URI', 'http://127.0.0.1:8888/callback')
DOWNLOAD_DIR  = Path(__file__).resolve().parent / 'downloads'
DOWNLOAD_DIR.mkdir(exist_ok=True, parents=True)

def get_spotify_client():
    if not CLIENT_ID or not CLIENT_SECRET:
        sys.exit("Set SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET in your .env")
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            redirect_uri=REDIRECT_URI,
            scope='user-library-read'
        )
    )

def paginate(func, *args, limit=50, **kwargs):
    items, offset = [], 0
    while True:
        resp = func(*args, limit=limit, offset=offset, **kwargs)
        batch = resp.get('items', [])
        if not batch: break
        items += batch
        if len(batch) < limit: break
        offset += limit
    return items

def list_shows(sp):
    shows = paginate(sp.current_user_saved_shows)
    for i, slot in enumerate(shows, 1):
        print(f"{i:2d}. {slot['show']['name']}")
    return shows

def list_episodes(sp, show_id):
    eps = paginate(sp.show_episodes, show_id)
    for i, ep in enumerate(eps, 1):
        print(f"{i:2d}. {ep['name']} [{ep['release_date']}]")
    return eps

def choose(items, identifier, keyfunc):
    # try index
    if identifier and identifier.isdigit():
        idx = int(identifier)-1
        if 0 <= idx < len(items):
            return items[idx]
    # try substring
    if identifier:
        matches = [it for it in items if identifier.lower() in keyfunc(it).lower()]
        if len(matches)==1:
            return matches[0]
        if len(matches)>1:
            sys.exit(f"Ambiguous '{identifier}' matches {len(matches)} items")
    # default
    return items[0] if items else None

def search_itunes_feed(show_name: str) -> Optional[str]:
    """Search iTunes API for podcast feed URL by show name."""
    query = urllib.parse.quote(show_name)
    url = f"https://itunes.apple.com/search?term={query}&entity=podcast&limit=5"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json().get('results', [])
        # find best match by exact name or first result
        for res in data:
            if res.get('collectionName', '').lower() == show_name.lower():
                return res.get('feedUrl')
        if data:
            return data[0].get('feedUrl')
    except Exception:
        pass
    return None

def transcribe(mp3_path, model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"▶ Transcribing on {device} with '{model}'")
    m = whisper.load_model(model, device=device)
    res = m.transcribe(str(mp3_path))
    txt = mp3_path.with_suffix(".txt")
    txt.write_text(res.get("text",""), encoding="utf-8")
    print("✔ Transcript →", txt)
    return txt

def download_with_feed(feed_url: str, episode_name: str) -> Path:
    """Fetch RSS feed, find episode by title, download via HTTP."""
    feed = feedparser.parse(feed_url)
    audio_url = None
    for entry in feed.entries:
        if entry.get('title','').strip().lower() == episode_name.strip().lower():
            if entry.enclosures:
                audio_url = entry.enclosures[0].href
                break
    if not audio_url:
        sys.exit(f"Episode '{episode_name}' not found in RSS feed.")

    # sanitize filename
    safe = "".join(c for c in episode_name if c.isalnum() or c in " -_").strip()
    out = DOWNLOAD_DIR / f"{safe}.mp3"
    print(f"Downloading via HTTP: {audio_url}")
    with requests.get(audio_url, stream=True) as r:
        r.raise_for_status()
        with open(out, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1<<16):
                if chunk:
                    f.write(chunk)
    return out

def main():
    p = ArgumentParser(prog="spotify_podcast_transcribe")
    p.add_argument("--list-shows",      action="store_true", help="Show your podcasts then exit")
    p.add_argument("--show",           metavar="SHOW",        help="Index or name substring of podcast")
    p.add_argument("--list-episodes",  action="store_true", help="List episodes of selected show")
    p.add_argument("--episode",        metavar="EP",          help="Index or name substring of episode")
    p.add_argument("--model",          default="medium",     help="Whisper model: tiny, base, small, medium, large")
    args = p.parse_args()

    sp = get_spotify_client()

    # select show
    shows = list_shows(sp)
    if args.list_shows: return
    slot = choose(shows, args.show, lambda s: s['show']['name'])
    show = slot['show']
    print("Selected podcast:", show['name'])

    # select episode
    eps = list_episodes(sp, show['id'])
    if args.list_episodes: return
    ep = choose(eps, args.episode, lambda e: e['name'])
    print("Selected episode:", ep['name'])

    # download from the show's RSS feed & transcribe
    feed_url = search_itunes_feed(show['name'])
    if not feed_url:
        sys.exit(f"RSS feed not found for podcast '{show['name']}'.")
    mp3 = download_with_feed(feed_url, ep['name'])
    transcribe(mp3, args.model)

if __name__ == "__main__":
    main()