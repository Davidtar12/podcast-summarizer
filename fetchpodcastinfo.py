#!/usr/bin/env python3
"""
fetchpodcastinfo.py

Fetch, transcribe, and summarize followed Spotify podcast episodes.
Uses faster-whisper on GPU (WHISPER_MODEL, base by default) for transcription and Cohere for summarization.
Improvements:
- Enforces GPU-only transcription (no CPU fallback)
- Safe filename sanitization
- requests-based download (no shell)
- Merge new podcast summaries into podcast_summaries.json
- Better Spotify response guards
"""


import os
import sys
import datetime
import json
import re
import argparse
from pathlib import Path
from dotenv import load_dotenv
import shutil
from typing import Optional, Dict, List, Any, Tuple, Set
import urllib.parse
import time
import requests
import concurrent.futures

# Optional heavy dependencies (allow script to run --retry-missing without them installed)
try:
    import feedparser  # type: ignore
except ImportError:
    feedparser = None  # type: ignore

try:
    from faster_whisper import WhisperModel  # type: ignore
except ImportError:  # pragma: no cover
    WhisperModel = None  # type: ignore

try:
    import spotipy  # type: ignore
    from spotipy.oauth2 import SpotifyOAuth  # type: ignore
    from spotipy.exceptions import SpotifyException  # type: ignore
except ImportError:
    spotipy = None  # type: ignore
    SpotifyOAuth = None  # type: ignore
    SpotifyException = Exception  # fallback

# Load the .env next to this script
_script_dir = Path(__file__).resolve().parent
_env_path = _script_dir / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=str(_env_path))
else:
    # fallback to current working dir or system env
    load_dotenv()

import os
COHERE_API_KEY = os.getenv('COHERE_API_KEY')
COHERE_MODEL   = os.getenv('COHERE_MODEL')

# (Spotipy imported conditionally above)

# Whisper + torch (optional for retry-missing)
try:
    import torch  # type: ignore
    import warnings
    warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated as an API.*")
except ImportError:  # allow running minimal modes
    torch = None  # type: ignore

# Direct Cohere summarizer using .env credentials
def summarize_podcast_transcript(text: str, target_sentences: int = 6) -> str:
    """Summarize podcast transcript using Cohere API directly with verbose debug logging.

    This function will attempt multiple response parsing strategies and print debugging
    information (model in use, request payload size, HTTP status
    and a truncated response body) to help diagnose why summarization might be failing.
    """
    debug = os.getenv('SUMMARIZE_DEBUG', '1') != '0'

    if not COHERE_API_KEY:
        raise RuntimeError("Cohere API key not configured. Set COHERE_API_KEY in .env")

    if not text or text.strip() == "":
        return "The text does not contain relevant information."

    # Trim text if too long
    max_chars = 20000
    trimmed = text if len(text) <= max_chars else text[:max_chars] + "\n\n[truncated]"

    # Build podcast-specific prompt
    prompt = (
        f"You are a podcast summarizer. Summarize the provided podcast transcription body.\n"
        f"Rules:\n"
        f"1. Length: {target_sentences} sentences (rich detail, no filler).\n"
        f"2. Use only facts present in the text. No invented people, numbers, links, or events.\n"
        f"3. If info is missing/unclear -> output exactly: The text does not contain relevant information.\n"
        f"4. Neutral, professional voice.\n"
        f"5. Separate by bullet points by topic.\n"
        f"Output ONLY the summary text.\n\n"
        f"PODCAST TRANSCRIPTION:\n{trimmed}"
    )

    model_to_use = COHERE_MODEL or "command-r7b-12-2024"
    if debug:
        print(f"[debug] Cohere model: {model_to_use}")
        print(f"[debug] Prompt length: {len(prompt)} chars (trimmed to {max_chars})")

    payload = {
        "model": model_to_use,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.2,
    }

    headers = {"Authorization": f"Bearer {COHERE_API_KEY}", "Content-Type": "application/json"}
    url = "https://api.cohere.com/v2/chat"

    try:
        r = requests.post(url, json=payload, headers=headers, timeout=60)
        if debug:
            print(f"[debug] HTTP status: {r.status_code}")
            try:
                jr = r.json()
                print(f"[debug] Response JSON (truncated): {json.dumps(jr)[:1500]}")
            except Exception:
                print(f"[debug] Response text (truncated): {r.text[:1500]}")
        r.raise_for_status()
        j = r.json()

        # Try multiple extraction strategies to handle different Cohere response shapes
        candidates = []

        # v2/chat: {message: {content: [{type: 'text', text: '...'}]}}
        msg = j.get('message') if isinstance(j, dict) else None
        if isinstance(msg, dict):
            content = msg.get('content')
            if isinstance(content, list):
                for seg in content:
                    if isinstance(seg, dict):
                        if seg.get('type') == 'text' and seg.get('text'):
                            candidates.append(seg.get('text'))
                        elif seg.get('text'):
                            candidates.append(seg.get('text'))
            elif isinstance(content, str):
                candidates.append(content)

        # Older/alternate shapes
        if not candidates and isinstance(j, dict):
            # check for 'output' or 'generations'
            out = j.get('output')
            if isinstance(out, list):
                for o in out:
                    if isinstance(o, dict):
                        text_o = o.get('text') or o.get('content')
                        if text_o:
                            candidates.append(text_o)
                    elif isinstance(o, str):
                        candidates.append(o)

        if not candidates and isinstance(j, dict):
            gens = j.get('generations')
            if isinstance(gens, list):
                for g in gens:
                    if isinstance(g, dict):
                        t = g.get('text') or g.get('response')
                        if t:
                            candidates.append(t)

        if candidates:
            out_text = "\n".join([c for c in candidates if c])
            if debug:
                print(f"[debug] Extracted text (truncated): {out_text[:1000]}")
            return out_text.strip()

        if debug:
            print("[debug] No text segments found in response; returning JSON for inspection.")
        return json.dumps(j)

    except Exception as e:
        import traceback
        print(f"[debug] Cohere API error: {e}")
        traceback.print_exc()
        return None

# Configuration
SPOTIPY_CLIENT_ID     = os.getenv('SPOTIPY_CLIENT_ID')
SPOTIPY_CLIENT_SECRET = os.getenv('SPOTIPY_CLIENT_SECRET')
SPOTIPY_REDIRECT_URI  = os.getenv('SPOTIPY_REDIRECT_URI', 'http://127.0.0.1:8888/callback')

DOWNLOAD_DIR = Path(__file__).resolve().parent / 'downloads'
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

FASTER_WHISPER_MODEL_NAME = os.getenv('WHISPER_MODEL', 'base').lower()
if FASTER_WHISPER_MODEL_NAME not in {"tiny","base","small","medium","large","large-v2","large-v3"}:
    FASTER_WHISPER_MODEL_NAME = 'base'

_whisper_model = None

def print_env_diagnostics():
    print('--- Environment diagnostics ---')
    print(f'Current directory: {os.getcwd()}')
    print(f'Python: {sys.version.split()[0]}')
    if torch is not None:
        try:
            print(f'torch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
            if torch.cuda.is_available():
                try:
                    print('GPU:', torch.cuda.get_device_name(0))
                except Exception:
                    pass
        except Exception:
            print('torch diagnostics failed')
    else:
        print('torch not installed (retry modes still work)')
    print('faster_whisper model target:', FASTER_WHISPER_MODEL_NAME)
    print('--------------------------------')

def check_credentials():
    if not SPOTIPY_CLIENT_ID or not SPOTIPY_CLIENT_SECRET:
        print('Error: Spotify credentials missing. Set SPOTIPY_CLIENT_ID & SPOTIPY_CLIENT_SECRET in .env')
        return False
    return True

def sanitize_filename(name, maxlen=200):
    name = re.sub(r'[\\/*?:"<>|]', '', name)
    name = re.sub(r'\s+', ' ', name).strip()
    if len(name) > maxlen:
        name = name[:maxlen].rstrip()
    return name or "item"

def unique_path(base_path: Path):
    """Return a unique path by appending _1, _2 ... if exists."""
    p = Path(base_path)
    if not p.exists():
        return p
    stem = p.stem
    parent = p.parent
    suffix = p.suffix
    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1

SHOWS_CACHE_PATH = Path(__file__).resolve().parent / 'podcast_shows_cache.json'
SHOWS_CACHE_TTL_DAYS = int(os.getenv('PODCAST_SHOWS_CACHE_TTL_DAYS', '14'))
EPISODE_GUID_CACHE_PATH = Path(__file__).resolve().parent / 'podcast_episode_guid_cache.json'
EPISODE_GUID_CACHE_TTL_DAYS = int(os.getenv('PODCAST_GUID_CACHE_TTL_DAYS', '60'))

def load_shows_cache(refresh: bool = False, debug: bool = False) -> Optional[List[Dict[str, Any]]]:
    if refresh or not SHOWS_CACHE_PATH.exists():
        return None
    try:
        data = json.loads(SHOWS_CACHE_PATH.read_text(encoding='utf-8'))
        fetched_at = data.get('fetched_at')
        shows = data.get('shows')
        if not isinstance(shows, list):
            return None
        if fetched_at:
            try:
                ts = datetime.datetime.fromisoformat(fetched_at)
                if datetime.datetime.now() - ts > datetime.timedelta(days=SHOWS_CACHE_TTL_DAYS):
                    if debug:
                        print('[debug] Shows cache expired by TTL')
                    return None
            except Exception:
                return None
        if debug:
            print(f"[debug] Loaded {len(shows)} shows from cache {SHOWS_CACHE_PATH}")
        return shows
    except Exception as e:
        if debug:
            print(f"[debug] Failed loading shows cache: {e}")
        return None

def persist_shows_cache(shows: List[Dict[str, Any]], debug: bool = False) -> None:
    try:
        SHOWS_CACHE_PATH.write_text(json.dumps({
            'fetched_at': datetime.datetime.now().isoformat(),
            'shows': shows
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        if debug:
            print(f"[debug] Wrote shows cache to {SHOWS_CACHE_PATH}")
    except Exception as e:
        if debug:
            print(f"[debug] Failed writing shows cache: {e}")

def get_followed_shows(sp, debug: bool = False) -> List[Dict[str, Any]]:
    shows: List[Dict[str, Any]] = []
    limit, offset = 50, 0
    while True:
        data = sp.current_user_saved_shows(limit=limit, offset=offset)
        items = data.get('items', []) if isinstance(data, dict) else []
        if not items:
            break
        for slot in items:
            show = slot.get('show') if isinstance(slot, dict) else None
            if not show or not isinstance(show, dict):
                continue
            sid, sname = show.get('id'), show.get('name')
            if sid and sname:
                shows.append({'id': sid, 'name': sname, 'feed_url': None})
        offset += limit
        if len(items) < limit:
            break
    if debug:
        print(f"[debug] Retrieved {len(shows)} followed shows from Spotify")
    return shows

def enrich_feed_urls(shows: List[Dict[str, Any]], debug: bool = False) -> bool:
    """Attempt to attach feed_url for each show by name search (cache in-place). Returns True if any change."""
    changed = False
    for sh in shows:
        if sh.get('feed_url'):
            continue
        name = sh.get('name')
        if not name:
            continue
        feed_url = search_itunes_feed(name)
        if not feed_url:
            # secondary attempt via show id (likely not an Apple ID but keep attempt consistent with legacy logic)
            feed_url = get_feed_url(sh.get('id')) if sh.get('id') else None
        if feed_url:
            sh['feed_url'] = feed_url
            changed = True
            if debug:
                print(f"[debug] Mapped show '{name}' -> feed {feed_url}")
    return changed

def parse_entry_date(entry) -> Optional[datetime.date]:
    for attr in ('published_parsed', 'updated_parsed'):  # feedparser struct_time
        val = getattr(entry, attr, None) or entry.get(attr) if isinstance(entry, dict) else None
        if val:
            try:
                return datetime.date(val.tm_year, val.tm_mon, val.tm_mday)
            except Exception:
                continue
    # fallback attempt ISO date in 'published'/'updated'
    for key in ('published', 'updated'):
        val = getattr(entry, key, None) or (entry.get(key) if isinstance(entry, dict) else None)
        if isinstance(val, str):
            try:
                return datetime.date.fromisoformat(val[:10])
            except Exception:
                continue
    return None

def discover_recent_episodes_rss(shows: List[Dict[str, Any]], days_back: int = 1, debug: bool = False) -> List[Dict[str, Any]]:
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(days=days_back)).date()
    episodes: List[Dict[str, Any]] = []

    def _fetch_show(sh: Dict[str, Any]) -> List[Dict[str, Any]]:
        sub_eps: List[Dict[str, Any]] = []
        feed_url = sh.get('feed_url')
        if not feed_url:
            return sub_eps
        try:
            feed = feedparser.parse(feed_url)
        except Exception as e:
            if debug:
                print(f"[debug] Feed parse failed for {feed_url}: {e}")
            return sub_eps
        for entry in getattr(feed, 'entries', []):
            ep_date = parse_entry_date(entry)
            if not ep_date or ep_date < cutoff:
                continue
            title = entry.get('title') if isinstance(entry, dict) else getattr(entry, 'title', None)
            if not title:
                continue
            audio_url = None
            try:
                encs = entry.get('enclosures') if isinstance(entry, dict) else getattr(entry, 'enclosures', None)
                if encs:
                    first = encs[0]
                    audio_url = first.get('href') if isinstance(first, dict) else getattr(first, 'href', None)
                if not audio_url:
                    links = entry.get('links') if isinstance(entry, dict) else getattr(entry, 'links', None)
                    if links:
                        for l in links:
                            href = l.get('href') if isinstance(l, dict) else getattr(l, 'href', None)
                            typ = l.get('type') if isinstance(l, dict) else getattr(l, 'type', None)
                            if href and (not typ or 'audio' in typ):
                                audio_url = href
                                break
            except Exception:
                pass
            guid = None
            for gkey in ('guid', 'id'):
                if isinstance(entry, dict) and entry.get(gkey):
                    guid = str(entry.get(gkey))
                    break
                val = getattr(entry, gkey, None)
                if val:
                    guid = str(val)
                    break
            if not guid:
                # fallback synthetic
                guid = f"{sh.get('id') or sh.get('name')}::{title}::{ep_date.isoformat()}"
            sub_eps.append({
                '_show_name': sh.get('name'),
                'show': {'id': sh.get('id'), 'name': sh.get('name')},
                'name': title,
                'release_date': ep_date.isoformat(),
                'audio_preview_url': audio_url,
                '_rss': True,
                'guid': guid
            })
        return sub_eps

    # Parallel fetch
    workers = min(16, max(2, os.cpu_count() or 4))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_fetch_show, sh): sh for sh in shows}
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            episodes.extend(res)
    if debug:
        print(f"[debug] Total recent RSS episodes collected: {len(episodes)}")
    return episodes

def get_todays_followed_episodes(sp, days_back=1):
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(days=days_back)).date()
    episodes, limit, offset = [], 50, 0
    while True:
        data = sp.current_user_saved_shows(limit=limit, offset=offset)
        items = data.get('items', []) if isinstance(data, dict) else []
        if not items:
            break
        for slot in items:
            show = slot.get('show') if isinstance(slot, dict) else None
            if not show or not isinstance(show, dict):
                continue
            sid, sname = show.get('id'), show.get('name')
            if not sid:
                continue
            try:
                eps_resp = sp.show_episodes(sid, limit=limit)
            except SpotifyException:
                continue
            for ep in eps_resp.get('items', []) if isinstance(eps_resp, dict) else []:
                if not isinstance(ep, dict):
                    continue
                rd = ep.get('release_date')
                if not rd:
                    continue
                try:
                    ep_date = datetime.date.fromisoformat(rd)
                except Exception:
                    continue
                if ep_date >= cutoff:
                    ep['_show_name'] = sname
                    # Provide synthetic guid if Spotify doesn't expose one (use show id + name + date)
                    guid = ep.get('id') or f"{sid}::{ep.get('name')}::{ep_date.isoformat()}"
                    ep['guid'] = guid
                    episodes.append(ep)
        offset += limit
        if len(items) < limit:
            break
    return episodes

def download_audio(url, name):
    """Download audio (stream) safely to DOWNLOAD_DIR/<sanitized-name>.mp3"""
    safe = sanitize_filename(name)
    out_path = unique_path(DOWNLOAD_DIR / f'{safe}.mp3')
    try:
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(out_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        return str(out_path)
    except Exception as e:
        print(f'Download failed for {url}: {e}')
        return None

def _get_whisper_model():
    """Load and cache faster-whisper model on GPU only."""
    global _whisper_model
    if _whisper_model:
        return _whisper_model
    if torch is None:
        raise RuntimeError("torch not installed; transcription unavailable in this mode.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available: GPU required for transcription.")
    try:
        model = WhisperModel(FASTER_WHISPER_MODEL_NAME, device="cuda", compute_type="float16")
        _whisper_model = model
        print(f"Loaded faster_whisper '{FASTER_WHISPER_MODEL_NAME}' (float16) on cuda.")
        return _whisper_model
    except Exception as e:
        raise RuntimeError(f"Failed to load faster_whisper model: {e}")

def transcribe_with_whisper(audio_path):
    """Transcribe a file using whisper model (GPU only). Returns text or None."""
    try:
        model = _get_whisper_model()
    except Exception as e:
        print(f"Whisper model error: {e}")
        return None

    print(f"Transcribing (faster_whisper): {audio_path}")
    try:
        segments, info = model.transcribe(str(audio_path), beam_size=5)
        duration = getattr(info, 'duration', None) or 0.0
        start_time = time.time()
        collected = []
        last_print_pct = -5
        for seg in segments:
            collected.append(seg)
            if duration and getattr(seg, 'end', None):
                pct = min(100.0, (seg.end / duration) * 100.0)
                if pct - last_print_pct >= 2 or pct >= 99.5:
                    elapsed = time.time() - start_time
                    frac = max(1e-6, seg.end / duration)
                    eta = (elapsed / frac) - elapsed
                    sys.stdout.write(f"\rProgress: {pct:6.2f}% | Elapsed: {elapsed:6.1f}s | ETA: {eta:6.1f}s")
                    sys.stdout.flush()
                    last_print_pct = pct
        if collected and last_print_pct < 100:
            sys.stdout.write("\rProgress: 100.00% | Elapsed: {:6.1f}s | ETA:   0.0s\n".format(time.time() - start_time))
        else:
            print()
        text = "".join(getattr(s, 'text', '') for s in collected)
        txt_out = Path(audio_path).with_suffix('.txt')
        txt_out.write_text(text, encoding='utf-8')
        total_time = time.time() - start_time
        print(f"Completed transcription in {total_time:.1f}s ({duration:.1f}s audio, RT factor {total_time/duration if duration else 0:.2f}x)")
        return text
    except RuntimeError as e:
        print(f"Transcription runtime error (likely OOM): {e}")
        return None
    except Exception as e:
        print(f"Transcription error: {e}")
        return None

def search_itunes_feed(show_name: str) -> Optional[str]:
    query = urllib.parse.quote(show_name)
    url = f"https://itunes.apple.com/search?term={query}&entity=podcast&limit=5"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        results = r.json().get('results', [])
        for res in results:
            if res.get('collectionName','').lower() == show_name.lower():
                return res.get('feedUrl')
        if results:
            return results[0].get('feedUrl')
    except Exception:
        return None
    return None

_feed_url_cache: Dict[str, str] = {}

def get_feed_url(show_id: str) -> Optional[str]:
    if show_id in _feed_url_cache:
        return _feed_url_cache[show_id]
    try:
        r = requests.get(f"https://itunes.apple.com/lookup?id={show_id}", timeout=10)
        r.raise_for_status()
        data = r.json().get('results', [])
        feed = data[0].get('feedUrl') if data else None
    except Exception:
        feed = None
    _feed_url_cache[show_id] = feed
    return feed

def load_existing_summaries(path: Path):
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return []

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Fetch, transcribe, and summarize recent podcast episodes.')
    p.add_argument('--days-back', type=int, default=1, help='How many days back to include (default: 1).')
    p.add_argument('--rss-only', action='store_true', help='Use cached show list + RSS feeds (no per-episode Spotify calls).')
    p.add_argument('--refresh-shows', action='store_true', help='Refresh followed shows cache via Spotify API.')
    p.add_argument('--debug', action='store_true', help='Verbose debug logging.')
    p.add_argument('--rss-workers', type=int, default=None, help='Override number of parallel RSS workers (default: cpu based).')
    p.add_argument('--fill-missing-summaries', action='store_true', help='Only re-process podcast episodes with null/empty summaries in summaries.json.')
    p.add_argument('--retry-missing', action='store_true', help='Do not fetch new episodes; load existing podcast_summaries.json and fill any null summaries using existing transcript_file paths.')
    p.add_argument('--dedupe-podcast-file', action='store_true', help='When used with --retry-missing, deduplicate podcast entries (preferring longer summaries & transcripts).')
    p.add_argument('--transcribe-missing', action='store_true', help='(With --retry-missing) attempt transcription if transcript file is missing but audio exists.')
    return p.parse_args(argv)

def load_episode_guid_cache(refresh: bool = False, debug: bool = False) -> Dict[str, Any]:
    if refresh or not EPISODE_GUID_CACHE_PATH.exists():
        return {'fetched_at': datetime.datetime.now().isoformat(), 'shows': {}}
    try:
        raw = json.loads(EPISODE_GUID_CACHE_PATH.read_text(encoding='utf-8'))
        fetched_at = raw.get('fetched_at')
        if fetched_at:
            try:
                ts = datetime.datetime.fromisoformat(fetched_at)
                if datetime.datetime.now() - ts > datetime.timedelta(days=EPISODE_GUID_CACHE_TTL_DAYS):
                    if debug:
                        print('[debug] Episode GUID cache expired by TTL')
                    return {'fetched_at': datetime.datetime.now().isoformat(), 'shows': {}}
            except Exception:
                pass
        if 'shows' not in raw or not isinstance(raw['shows'], dict):
            raw['shows'] = {}
        return raw
    except Exception as e:
        if debug:
            print(f'[debug] Failed loading episode GUID cache: {e}')
        return {'fetched_at': datetime.datetime.now().isoformat(), 'shows': {}}

def persist_episode_guid_cache(cache: Dict[str, Any], debug: bool = False) -> None:
    try:
        cache['fetched_at'] = datetime.datetime.now().isoformat()
        EPISODE_GUID_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf-8')
        if debug:
            print(f"[debug] Wrote episode GUID cache to {EPISODE_GUID_CACHE_PATH}")
    except Exception as e:
        if debug:
            print(f"[debug] Failed writing episode GUID cache: {e}")

def normalize_key(show_name: str, episode_name: str, date: Optional[str]) -> str:
    base = f"{(show_name or '').strip().lower()}::{(episode_name or '').strip().lower()}"
    return base + (f"::{date}" if date else "")

def deduplicate_episodes(episodes: List[Dict[str, Any]], debug: bool = False) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for ep in episodes:
        show = ep.get('_show_name') or ep.get('show', {}).get('name')
        name = ep.get('name')
        date = ep.get('release_date')
        key = normalize_key(show or '', name or '', date)
        existing = seen.get(key)
        if existing:
            # Merge: prefer one that has audio url
            if not existing.get('audio_preview_url') and ep.get('audio_preview_url'):
                existing['audio_preview_url'] = ep.get('audio_preview_url')
            # Merge guid if missing
            if not existing.get('guid') and ep.get('guid'):
                existing['guid'] = ep.get('guid')
            # Mark combined sources
            sources = set(existing.get('_sources', [])) | set(ep.get('_sources', []))
            if existing.get('_rss'): sources.add('rss')
            if ep.get('_rss'): sources.add('rss')
            if ep.get('id'): sources.add('spotify')
            existing['_sources'] = sorted(sources)
        else:
            # Initialize sources
            srcs = []
            if ep.get('_rss'): srcs.append('rss')
            if ep.get('id'): srcs.append('spotify')
            ep['_sources'] = srcs
            seen[key] = ep
    deduped = list(seen.values())
    if debug:
        print(f"[debug] Deduplicated {len(episodes)} -> {len(deduped)} episodes")
    return deduped

def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    debug = args.debug
    print("--- STARTING EXECUTION ---")
    print_env_diagnostics()

    # Fast path: retry-missing mode (post-process existing file)
    if args.retry_missing:
        root_dir = Path(__file__).resolve().parent
        out_file = root_dir / 'podcast_summaries.json'
        legacy_file = root_dir / 'summaries.json'
        if not out_file.exists() and legacy_file.exists():
            try:
                out_file.write_text(legacy_file.read_text(encoding='utf-8'), encoding='utf-8')
                print('[retry-missing] Migrated legacy summaries.json -> podcast_summaries.json')
            except Exception as e:
                print(f'[retry-missing] Migration failed: {e}')
        data = load_existing_summaries(out_file)
        if not data:
            print('[retry-missing] No existing podcast summaries file to process.')
            return
        if not COHERE_API_KEY:
            print('[retry-missing] COHERE_API_KEY missing; cannot summarize.')
            return
        to_fill = [rec for rec in data if isinstance(rec, dict) and rec.get('type')=='podcast' and (not rec.get('summary') or not str(rec.get('summary')).strip())]
        if not to_fill:
            print('[retry-missing] No null/empty podcast summaries to fill.')
            return
        # Optional dedupe first
        def _dedupe(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            by_guid: Dict[str, Dict[str, Any]] = {}
            for r in entries:
                if not isinstance(r, dict) or r.get('type') != 'podcast':
                    continue
                guid = r.get('guid') or f"{r.get('show')}::{r.get('episode')}::{r.get('date')}"
                ex = by_guid.get(guid)
                if ex is None:
                    by_guid[guid] = r
                    continue
                # Prefer longer summary
                def s_len(val):
                    return len(val.strip()) if isinstance(val, str) else 0
                if s_len(r.get('summary')) > s_len(ex.get('summary')):
                    by_guid[guid] = r
                    ex = r
                # Prefer larger transcript
                try:
                    ex_tf = Path(ex.get('transcript_file',''))
                    r_tf = Path(r.get('transcript_file',''))
                    if r_tf.exists() and (not ex_tf.exists() or r_tf.stat().st_size > ex_tf.stat().st_size):
                        ex['transcript_file'] = str(r_tf)
                except Exception:
                    pass
            others = [r for r in entries if isinstance(r, dict) and r.get('type') != 'podcast']
            return list(by_guid.values()) + others

        if args.dedupe_podcast_file:
            before = len(data)
            data = _dedupe(data)
            if debug:
                print(f"[retry-missing] Deduped podcast entries: {before} -> {len(data)}")

        filled = 0
        MIN_CHARS = 180  # skip extremely short transcripts

        def _locate_alt_transcript(rec: Dict[str, Any]) -> Optional[Path]:
            """If the stored transcript_file path is missing, attempt heuristic search in downloads/.
            Strategy:
              1. If audio path exists, use its stem as base and glob for stem*.txt
              2. Else build a sanitized base from show+episode and glob
              3. Pick the largest candidate (> MIN_CHARS) if found.
            """
            downloads_dir = root_dir / 'downloads'
            if not downloads_dir.exists():
                return None
            audio = rec.get('audio')
            patterns: List[str] = []
            if audio and Path(audio).exists():
                stem = Path(audio).stem
                patterns.append(stem + '*.txt')
            # Fallback from show+episode
            show = rec.get('show') or ''
            episode = rec.get('episode') or ''
            if show or episode:
                base = f"{show}-{episode}".replace(':', ' ').replace('/', ' ').replace('\\', ' ')
                base = re.sub(r'\s+', ' ', base).strip()
                if base:
                    patterns.append(base[:180] + '*.txt')
            candidates: List[Path] = []
            for pat in patterns:
                for p in downloads_dir.glob(pat):
                    if p.is_file() and p.suffix.lower() == '.txt':
                        try:
                            if p.stat().st_size > 50:  # basic size gate
                                candidates.append(p)
                        except Exception:
                            continue
            if not candidates:
                return None
            # choose largest
            candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
            return candidates[0]

        processed: Set[str] = set()
        for rec in to_fill:
            if not isinstance(rec, dict):
                continue
            guid_key = rec.get('guid') or f"{rec.get('show')}::{rec.get('episode')}::{rec.get('date')}"
            if guid_key in processed:
                continue
            processed.add(guid_key)
            tf = rec.get('transcript_file')
            if not tf:
                tf_path = None
            else:
                tf_path = Path(tf)
            if not tf_path or not tf_path.exists():
                # Optional re-transcription if audio present
                if args.transcribe_missing and rec.get('audio') and Path(rec['audio']).exists() and WhisperModel is not None:
                    if debug:
                        print(f"[retry-missing] Transcribing (missing transcript) for {rec.get('episode')}")
                    try:
                        txt_gen = transcribe_with_whisper(rec['audio'])
                        if txt_gen:
                            gen_txt = Path(rec['audio']).with_suffix('.txt')
                            if gen_txt.exists():
                                rec['transcript_file'] = str(gen_txt)
                                tf_path = gen_txt
                    except Exception as e:
                        if debug:
                            print(f"[retry-missing] Transcription error: {e}")
                if not tf_path or not tf_path.exists():
                    alt = _locate_alt_transcript(rec)
                    if alt and alt.exists():
                        if debug:
                            print(f"[retry-missing] Located alternative transcript: {alt.name}")
                        rec['transcript_file'] = str(alt)
                        tf_path = alt
                    else:
                        if debug:
                            print(f"[retry-missing] Transcript file not found and no alternative: {tf_path or '(none)'}")
                        continue
            try:
                raw_tx = tf_path.read_text(encoding='utf-8', errors='ignore')
            except Exception as e:
                if debug:
                    print(f"[retry-missing] Failed reading transcript {tf_path}: {e}")
                continue
            if not raw_tx.strip() or len(raw_tx) < MIN_CHARS:
                if debug:
                    print(f"[retry-missing] Transcript too short/empty ({len(raw_tx)} chars) for {tf_path.name}")
                continue
            try:
                summary = summarize_podcast_transcript(raw_tx, target_sentences=6)
            except Exception as e:
                if debug:
                    print(f"[retry-missing] Summarization error for {rec.get('episode')}: {e}")
                continue
            if summary and summary.strip():
                rec['summary'] = summary.strip()
                filled += 1
                if debug:
                    print(f"[retry-missing] Filled summary for {rec.get('show')} – {rec.get('episode')}")
        # Add status field for each podcast entry (diagnostics)
        def _status(entry: Dict[str, Any]) -> str:
            if entry.get('type') != 'podcast':
                return 'n/a'
            if isinstance(entry.get('summary'), str) and entry['summary'].strip():
                return 'summarized'
            tfp = entry.get('transcript_file')
            if tfp:
                p = Path(tfp)
                if p.exists():
                    return 'pending-summary'
                return 'transcript-missing'
            return 'no-transcript-ref'

        for rec in data:
            if isinstance(rec, dict) and rec.get('type') == 'podcast':
                rec['summary_status'] = _status(rec)

        # Second dedupe pass after fills if requested
        if args.dedupe_podcast_file:
            before2 = len(data)
            data = _dedupe(data)
            if debug:
                print(f"[retry-missing] Post-fill dedupe: {before2} -> {len(data)}")

        try:
            out_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f"[retry-missing] Filled {filled} summaries -> {out_file.name}")
            if debug:
                from collections import Counter
                c = Counter(r.get('summary_status','') for r in data if isinstance(r, dict) and r.get('type')=='podcast')
                print(f"[retry-missing] Status counts: {dict(c)}")
        except Exception as e:
            print(f"[retry-missing] Write error: {e}")
        return

    shows = load_shows_cache(refresh=args.refresh_shows, debug=debug)
    sp = None
    if shows is None:
        # Need Spotify API at least once to build followed shows list
        if not check_credentials():
            print('Cannot build shows cache without Spotify credentials. Provide credentials or ensure cache exists.')
            sys.exit(1)
        sp = spotipy.Spotify(
            auth_manager=SpotifyOAuth(
                client_id=SPOTIPY_CLIENT_ID,
                client_secret=SPOTIPY_CLIENT_SECRET,
                redirect_uri=SPOTIPY_REDIRECT_URI,
                scope='user-library-read'
            )
        )
        shows = get_followed_shows(sp, debug=debug)
        if not shows:
            print('No followed shows found via Spotify API.')
            return
        if enrich_feed_urls(shows, debug=debug):
            persist_shows_cache(shows, debug=debug)
        else:
            persist_shows_cache(shows, debug=debug)
    else:
        # Possibly enrich missing feed URLs even when loaded from cache
        if enrich_feed_urls(shows, debug=debug):
            persist_shows_cache(shows, debug=debug)

    # Episode discovery phase
    if args.rss_only:
        episodes = discover_recent_episodes_rss(shows, days_back=args.days_back, debug=debug)
    else:
        if sp is None and check_credentials():
            sp = spotipy.Spotify(
                auth_manager=SpotifyOAuth(
                    client_id=SPOTIPY_CLIENT_ID,
                    client_secret=SPOTIPY_CLIENT_SECRET,
                    redirect_uri=SPOTIPY_REDIRECT_URI,
                    scope='user-library-read'
                )
            )
        spotify_eps: List[Dict[str, Any]] = []
        if sp is not None:
            spotify_eps = get_todays_followed_episodes(sp, days_back=args.days_back)
        rss_eps = discover_recent_episodes_rss(shows, days_back=args.days_back, debug=debug)
        episodes = deduplicate_episodes(spotify_eps + rss_eps, debug=debug)

    if not episodes:
        print('No recent episodes found.')
        return

    # Load existing summaries once for fill-missing logic
    # Legacy output was 'summaries.json'; we now standardize on 'podcast_summaries.json'
    # but still read existing to migrate forward.
    root_dir = Path(__file__).resolve().parent
    out_file = root_dir / 'podcast_summaries.json'
    legacy_file = root_dir / 'summaries.json'
    if not out_file.exists() and legacy_file.exists():
        # Seed new file with legacy contents
        try:
            out_file.write_text(legacy_file.read_text(encoding='utf-8'), encoding='utf-8')
            print(f"[debug] Migrated legacy summaries.json -> podcast_summaries.json")
        except Exception as e:
            print(f"[debug] Migration copy failed: {e}")
    summaries = load_existing_summaries(out_file)
    # Build quick index by guid for fast duplicate avoidance
    existing_index = {}
    for s in summaries:
        if isinstance(s, dict):
            g = s.get('guid')
            if g:
                existing_index[g] = s
    existing_podcast_entries = [s for s in summaries if isinstance(s, dict) and s.get('type') == 'podcast']
    existing_guid_to_summary: Dict[str, str] = {}
    missing_summary_keys: Set[str] = set()
    for e in existing_podcast_entries:
        guid = e.get('guid') or normalize_key(e.get('show',''), e.get('episode',''), e.get('date'))
        summary_val = e.get('summary')
        if guid:
            if isinstance(summary_val, str) and summary_val.strip():
                existing_guid_to_summary[guid] = summary_val
            else:
                missing_summary_keys.add(guid)

    guid_cache = load_episode_guid_cache(debug=debug)
    cache_shows: Dict[str, Any] = guid_cache.get('shows', {})

    # Filter episodes according to cache / fill-missing mode
    filtered: List[Dict[str, Any]] = []
    for ep in episodes:
        show_name = ep.get('_show_name') or ep.get('show', {}).get('name')
        show_id = ep.get('show', {}).get('id') or show_name
        guid = ep.get('guid') or normalize_key(show_name or '', ep.get('name') or '', ep.get('release_date'))
        ep['guid'] = guid
        if args.fill_missing_summaries:
            # Only keep if missing summary in existing file
            if guid in missing_summary_keys:
                filtered.append(ep)
            continue
        # Normal mode: skip if guid in existing summaries with non-empty summary OR in guid cache
        show_entry = cache_shows.get(show_id, {}) if cache_shows else {}
        cached_guids = set(show_entry.get('guids', []))
        if guid in existing_guid_to_summary or guid in cached_guids:
            if debug:
                print(f"[debug] Skipping already processed episode: {show_name} - {ep.get('name')} ({guid})")
            continue
        filtered.append(ep)

    if args.fill_missing_summaries:
        episodes = filtered
    else:
        episodes = filtered

    if not episodes:
        print('No episodes to process after filtering (all up to date).')
        return
    # Reuse loaded summaries list for append

    # Process all followed episodes found for today
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        show = ep.get('_show_name') or ep.get('show', {}).get('name')
        show_id = ep.get('show', {}).get('id')
        name = ep.get('name') or 'episode'
        date = ep.get('release_date')

        url = None
        feed_url = search_itunes_feed(show) if show else None
        if not feed_url and show_id:
            feed_url = get_feed_url(show_id)
        if feed_url:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries:
                if entry.get('title','').strip().lower() == name.strip().lower():
                    if entry.enclosures:
                        url = entry.enclosures[0].href
                        break
        if not url:
            url = ep.get('audio_preview_url')
        if not url:
            print(f"Skipping '{name}' — no audio URL available.")
            continue

        audio_path = download_audio(url, f"{show}-{name}")
        if not audio_path:
            continue
        text = transcribe_with_whisper(audio_path)
        if not text:
            print(f"Transcription failed for {name}; skipping.")
            continue

        # Summarize transcript using direct Cohere API
        # Debug: show transcript info before summarization
        try:
            print(f"[debug] Transcript file: {Path(audio_path).with_suffix('.txt')}")
            print(f"[debug] Transcript length: {len(text)} characters")
            print(f"[debug] Transcript sample: {repr(text[:400])}")
        except Exception:
            pass

        try:
            print(f"[debug] Starting summarization for '{name}' (model={COHERE_MODEL or 'command-r7b-12-2024'})")
            print(f"[debug] COHERE_API_KEY present: {bool(COHERE_API_KEY)}")
            summary = summarize_podcast_transcript(text, target_sentences=6)
            print(f"[debug] Summarization result type: {type(summary)}; length: {len(summary) if summary else 0}")
        except Exception as e:
            print(f"Summarization error for {name}: {e}")
            import traceback
            traceback.print_exc()
            summary = None

        entry_guid = ep.get('guid') or normalize_key(show, name, date)
        # If an entry with this guid already exists and has a non-empty summary, skip replacement
        existing_entry = existing_index.get(entry_guid)
        if existing_entry and isinstance(existing_entry.get('summary'), str) and existing_entry['summary'].strip():
            if debug:
                print(f"[debug] Keeping existing non-empty summary for {entry_guid}")
        else:
            record = {
                'type': 'podcast',
                'show': show,
                'episode': name,
                'date': date,
                'audio': audio_path,
                'transcript_file': str(Path(audio_path).with_suffix('.txt')),
                'summary': summary,
                'guid': entry_guid
            }
            summaries.append(record)
            existing_index[entry_guid] = record

        # Update guid cache (only mark processed if we produced a non-empty summary or transcript exists)
        if entry_guid and (summary and summary.strip()):
            show_id_key = ep.get('show', {}).get('id') or show
            if show_id_key not in cache_shows:
                cache_shows[show_id_key] = {'guids': [], 'updated': datetime.datetime.now().isoformat()}
            if entry_guid not in cache_shows[show_id_key]['guids']:
                cache_shows[show_id_key]['guids'].append(entry_guid)
                cache_shows[show_id_key]['updated'] = datetime.datetime.now().isoformat()

    # Always write file (even if only legacy duplicates). Ensure valid JSON list.
    try:
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(summaries, f, ensure_ascii=False, indent=2)
        print(f"Wrote {len(summaries)} podcast entries to {out_file.name}")
    except Exception as e:
        print(f"Error writing {out_file}: {e}")

    # Persist guid cache updates
    guid_cache['shows'] = cache_shows
    persist_episode_guid_cache(guid_cache, debug=debug)

if __name__ == '__main__':
    main(sys.argv[1:])
