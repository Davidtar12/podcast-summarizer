#!/usr/bin/env python3
"""Summarize unread Gmail messages from the last N days using Cohere.

Features:
 - OAuth device/browser flow for Gmail (token cached in gmail_token.json by default)
 - Query unread messages (supports --days and Gmail search operators via --query-extra)
 - Summarize bodies with Cohere (similar prompt style to existing summarizers)
 - Optional mark-as-read (--mark-read)
 - Export JSON list (default gmail_summaries.json) with per-email summaries
 - Skip already summarized emails when appending to existing JSON unless --resummarize-all

Environment Variables (optional):
 COHERE_API_KEY            Cohere key (required for summarization)
 COHERE_MODEL              Cohere model (default command-r7b-12-2024)
 GMAIL_CLIENT_SECRETS_FILE Path to OAuth client secrets JSON (if not gmail_client_secret.json in repo root)
 GMAIL_TOKEN_FILE          Override token file name (default gmail_token.json at repo root)

Usage Examples:
  python gmail-summarizer.py --days 2 --sentences 6 --debug
  python gmail-summarizer.py --days 1 --mark-read --json-output summaries.json
  python gmail-summarizer.py --resummarize-all
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import datetime as dt
import base64
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
import html2text
import requests

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request as GoogleRequest

# The .env, the OAuth client file and the token live next to this script
ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / '.env')

COHERE_API_KEY = os.getenv('COHERE_API_KEY')
COHERE_MODEL = os.getenv('COHERE_MODEL', 'command-r7b-12-2024')

# Dynamic scope selection happens later (read-only vs modify)
GMAIL_CLIENT_ID = os.getenv('GMAIL_CLIENT_ID')
GMAIL_CLIENT_SECRET = os.getenv('GMAIL_CLIENT_SECRET')
CLIENT_SECRETS_FILE = Path(os.getenv('GMAIL_CLIENT_SECRETS_FILE', ROOT_DIR / 'gmail_client_secret.json'))
TOKEN_FILE = Path(os.getenv('GMAIL_TOKEN_FILE', ROOT_DIR / 'gmail_token.json'))
# Auto-detect a client_secret_*.json if default not found and no env override
if not CLIENT_SECRETS_FILE.exists():
    candidates = sorted(ROOT_DIR.glob("client_secret_*.json"))
    if candidates:
        # Pick the first candidate
        detected = candidates[0]
        CLIENT_SECRETS_FILE = detected
        if os.getenv('DEBUG') == '1':
            print(f"[debug] Auto-detected Gmail client secret file: {detected}")

DEFAULT_SENTENCES = int(os.getenv('GMAIL_SUMMARY_SENTENCES', '6'))

BASE_PROMPT = (
	"You are an email summarizer. Summarize the provided email body.\n"
	"Rules:\n"
	"1. Length: TARGET_SENTENCES sentences (rich detail, no filler).\n"
	"2. Use only facts present in the text. No invented people, numbers, links, or events.\n"
	"3. If info is missing/unclear -> output exactly: The text does not contain relevant information.\n"
	"4. Neutral, professional voice.\n"
	"5. Separate by bullet points if multiple distinct topics exist.\n"
    "6. EXCLUDE unsubscribe links, privacy policies, terms & conditions, legal or confidentiality disclaimers, tracking codes, addresses, social media handles, marketing footers, navigation menus, or boilerplate.\n"
    "7. Do NOT state that disclaimers or unsubscribe options were removed—just omit them entirely.\n"
	"Output ONLY the summary text.\n"
)

# Parts of a sender's name or address. Add the shops and newsletters you never want summarized.
PROMO_SENDER_SUBSTRINGS = [
    "newsletter", "mailer", "marketing", "promo", "offers", "ofertas",
    "extracto",  # bank statements, in Spanish
]

PROMO_SUBJECT_KEYWORDS = [
    "oferta", "promo", "promoción", "promocion", "descuento", "% off",
    "flash sale", "sale", "2x1", "prime", "beneficio", "beneficios",
    "sus entradas", "hasta -", "hasta%", "aprovecha", "aprovechá",
    "cupón", "cupon", "vigente", "ahorra", "rebaja", "rebajas",
    "reserva esta fecha", "activa tu modo", "volvieron los",
]

def is_promotional_gmail(subject: str, from_header: str) -> bool:
    subj_l = (subject or "").lower()
    from_l = (from_header or "").lower()
    for frag in PROMO_SENDER_SUBSTRINGS:
        if frag in from_l:
            return True
    for kw in PROMO_SUBJECT_KEYWORDS:
        if kw in subj_l:
            return True
    if "%" in subj_l and any(tok in subj_l for tok in ("off", "descuento", "ahorra")):
        return True
    return False


def _select_scopes(mark_read: bool) -> list[str]:
	"""Return the minimal list of scopes needed based on whether we mark messages read."""
	if mark_read:
		return ['https://www.googleapis.com/auth/gmail.modify']
	return ['https://www.googleapis.com/auth/gmail.readonly']


def _is_installed_client_file(path: Path, debug: bool = False) -> bool:
	try:
		data = json.loads(path.read_text(encoding='utf-8'))
	except Exception as e:
		if debug:
			print(f"[debug] Failed reading client secret file: {e}")
		return False
	if 'installed' in data:
		return True
	if 'web' in data:
		# Explicitly warn; user created wrong type for InstalledAppFlow
		if debug:
			print("[debug] Client secret JSON uses key 'web' (Web application). Create a 'Desktop app' OAuth client instead.")
	else:
		if debug:
			print(f"[debug] Unexpected client secret JSON top-level keys: {list(data.keys())}")
	return False


def _token_scopes(token_path: Path) -> list[str]:
	try:
		data = json.loads(token_path.read_text(encoding='utf-8'))
		scopes = data.get('scopes') or data.get('_scopes') or []
		if isinstance(scopes, list):
			return scopes
	except Exception:
		pass
	return []


def _effective_client_creds(debug: bool = False):
    """Return (client_id, client_secret) or (None, None) if placeholders detected."""
    placeholder_ids = {'your_id.apps.googleusercontent.com', 'example_id.apps.googleusercontent.com'}
    placeholder_secrets = {'your_secret', 'example_secret'}
    cid = os.getenv('GMAIL_CLIENT_ID')
    csec = os.getenv('GMAIL_CLIENT_SECRET')
    if cid and cid.lower() in placeholder_ids:
        if debug:
            print("[debug] Ignoring placeholder GMAIL_CLIENT_ID; falling back to secrets file.")
        cid = None
    if csec and csec.lower() in placeholder_secrets:
        if debug:
            print("[debug] Ignoring placeholder GMAIL_CLIENT_SECRET; falling back to secrets file.")
        csec = None
    if cid and not csec:
        # Incomplete pair -> ignore
        if debug:
            print("[debug] Incomplete Gmail env credentials (missing secret); falling back to secrets file.")
        return None, None
    if csec and not cid:
        if debug:
            print("[debug] Incomplete Gmail env credentials (missing client id); falling back to secrets file.")
        return None, None
    return cid, csec


def build_service(mark_read: bool, debug: bool = False, force_reauth: bool = False):
    creds: Optional[Credentials] = None
    scopes = _select_scopes(mark_read)
    token_scopes = _token_scopes(TOKEN_FILE) if TOKEN_FILE.exists() else []
    if debug:
        print(f"[debug] Required scopes: {scopes}; token file present={TOKEN_FILE.exists()} token scopes={token_scopes}")
    if force_reauth or os.getenv('GMAIL_FORCE_REAUTH') == '1':
        if debug:
            print('[debug] Forcing re-auth (flag or env). Ignoring existing token.')
    else:
        if TOKEN_FILE.exists():
            if token_scopes and not set(scopes).issubset(set(token_scopes)):
                if debug:
                    print(f"[debug] Existing token scopes {token_scopes} do not cover required {scopes}; re-auth needed.")
            else:
                try:
                    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), scopes)
                except Exception as e:
                    if debug:
                        print(f"[debug] Failed loading existing Gmail token: {e}")
                    creds = None
    if creds and creds.expired and creds.refresh_token:
        try:
            if debug:
                print("[debug] Refreshing Gmail token...")
            creds.refresh(GoogleRequest())
        except Exception as e:
            if debug:
                print(f"[debug] Token refresh failed: {e}; re-auth flow")
            creds = None
    if not creds:
        env_client_id, env_client_secret = _effective_client_creds(debug=debug)
        if not (env_client_id and env_client_secret) and CLIENT_SECRETS_FILE.exists():
            if not _is_installed_client_file(CLIENT_SECRETS_FILE, debug=debug):
                raise RuntimeError('Provided client secret file is not a Desktop (installed) OAuth client.')
        if env_client_id and env_client_secret:
            if debug:
                print("[debug] Using client id/secret from environment variables (validated, non-placeholder).")
            client_config = {
                "installed": {
                    "client_id": env_client_id,
                    "client_secret": env_client_secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost"],
                }
            }
            flow = InstalledAppFlow.from_client_config(client_config, scopes)
        else:
            if not CLIENT_SECRETS_FILE.exists():
                raise FileNotFoundError(
                    f"Gmail client secrets not found at {CLIENT_SECRETS_FILE} and no valid env creds.")
            if 'client_secret_' in CLIENT_SECRETS_FILE.name and debug:
                print("[debug] Warning: ensure secrets file is gitignored.")
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS_FILE), scopes)
        creds = flow.run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json(), encoding='utf-8')
        if debug:
            print(f"[debug] Stored Gmail token at {TOKEN_FILE} (scopes={scopes})")
    service = build('gmail', 'v1', credentials=creds)
    if debug:
        print(f"[debug] Gmail service built with scopes={scopes}")
    return service

def gmail_query(days: int, extra: str = '') -> str:
	# Gmail supports newer_than:2d etc.
	base = f"is:unread newer_than:{days}d in:inbox"
	if extra:
		# Basic sanitation: collapse whitespace, strip smart quotes
		extra_clean = extra.replace('\u201c', '"').replace('\u201d', '"').replace('\u2018', "'").replace('\u2019', "'")
		extra_clean = ' '.join(extra_clean.split())
		base += f" {extra_clean.strip()}"
	return base.strip()


def _diagnose_http_error(prefix: str, e: HttpError, debug: bool = False):
	status = getattr(e, 'status_code', None) or getattr(getattr(e, 'resp', None), 'status', None)
	body = getattr(e, 'content', b'')
	try:
		decoded = body.decode('utf-8', errors='replace')
	except Exception:
		decoded = str(body)[:500]
	print(f"{prefix} HTTP error status={status}")
	if status == 400:
		print("Likely causes: invalid Gmail query syntax, using a Web client secret, or stale token. If recently changed --mark-read, try --force-reauth and delete token file.")
	elif status == 401:
		print("Unauthorized: token expired or revoked. Use --force-reauth.")
	elif status == 403:
		print("Forbidden: scope insufficient or API not enabled.")
	elif status == 429:
		print("Rate limit: slow down or reduce max results.")
	elif status and 500 <= status < 600:
		print("Server side issue: retry later.")
	if debug:
		print("--- begin error payload snippet ---")
		print(decoded[:800])
		print("--- end error payload snippet ---")

def _validate_query(service, q: str, debug: bool = False) -> bool:
	try:
		service.users().messages().list(userId='me', q=q, maxResults=1).execute()
		if debug:
			print(f"[debug] Query validation passed: {q}")
		return True
	except HttpError as e:
		_diagnose_http_error("Query validation failed.", e, debug=debug)
		return False

def list_unread_messages(service, days: int, max_results: int, extra_query: str, debug: bool = False) -> List[str]:
	q = gmail_query(days, extra_query)
	try:
		if debug:
			print(f"[debug] Listing messages with query: {q}")
		resp = service.users().messages().list(userId='me', q=q, maxResults=max_results).execute()
		msgs = resp.get('messages', [])
		if debug:
			print(f"[debug] Gmail list query='{q}' -> {len(msgs)} ids")
		return [m['id'] for m in msgs if 'id' in m]
	except HttpError as e:
		_diagnose_http_error("Error listing Gmail messages.", e, debug=debug)
		return []

def extract_plain_from_payload(payload: Dict[str, Any]) -> str:
	if not payload:
		return ''
	mime_type = payload.get('mimeType')
	body = payload.get('body', {})
	data = body.get('data')
	text = ''
	if mime_type == 'text/plain' and data:
		try:
			text = base64.urlsafe_b64decode(data.encode('utf-8')).decode('utf-8', errors='replace')
		except Exception:
			pass
		return text.strip()
	if mime_type == 'text/html' and data:
		try:
			html = base64.urlsafe_b64decode(data.encode('utf-8')).decode('utf-8', errors='replace')
			return html2text.html2text(html).strip()
		except Exception:
			pass
	# multipart
	parts = payload.get('parts') or []
	for p in parts:
		t = extract_plain_from_payload(p)
		if t:
			return t
	return ''

def fetch_message(service, msg_id: str, debug: bool = False) -> Optional[Dict[str, Any]]:
	try:
		full = service.users().messages().get(userId='me', id=msg_id, format='full').execute()
		return full
	except HttpError as e:
		if debug:
			_diagnose_http_error(f"[debug] Failed to fetch message {msg_id}.", e, debug=debug)
		return None

def parse_headers(payload: Dict[str, Any]) -> Dict[str, str]:
	headers = payload.get('headers', []) if payload else []
	out = {}
	for h in headers:
		name = h.get('name', '').lower()
		val = h.get('value', '')
		if name:
			out[name] = val
	return out

def build_prompt(body: str, sentences: int) -> str:
	trimmed = body if len(body) <= 20000 else body[:20000] + '\n\n[truncated]'
	return BASE_PROMPT.replace('TARGET_SENTENCES', str(sentences)) + '\nEMAIL BODY:\n' + trimmed

def cohere_chat(prompt: str, debug: bool = False) -> Optional[str]:
	if not COHERE_API_KEY:
		raise RuntimeError('COHERE_API_KEY not set')
	payload = {
		'model': COHERE_MODEL,
		'messages': [{'role': 'user', 'content': prompt}],
		'max_tokens': 512,
		'temperature': 0.2,
	}
	headers = {'Authorization': f'Bearer {COHERE_API_KEY}', 'Content-Type': 'application/json'}
	try:
		r = requests.post('https://api.cohere.com/v2/chat', json=payload, headers=headers, timeout=60)
		if debug:
			print(f"[debug] Cohere HTTP {r.status_code}")
		r.raise_for_status()
		j = r.json()
		msg = j.get('message')
		if isinstance(msg, dict):
			content = msg.get('content')
			if isinstance(content, list):
				for seg in content:
					if isinstance(seg, dict) and seg.get('type') == 'text' and seg.get('text'):
						return seg['text'].strip()
		return None
	except Exception as e:
		if debug:
			print(f"[debug] Cohere error: {e}")
		return None

def mark_read(service, msg_id: str, debug: bool = False):
	try:
		service.users().messages().modify(userId='me', id=msg_id, body={'removeLabelIds': ['UNREAD']}).execute()
	except HttpError as e:
		if debug:
			print(f"[debug] Failed to mark {msg_id} read: {e}")

def load_existing(path: Path) -> List[Dict[str, Any]]:
	if not path.exists():
		return []
	try:
		return json.loads(path.read_text(encoding='utf-8'))
	except Exception:
		return []

def dedupe_and_merge(existing: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	by_id = {}
	for e in existing:
		mid = e.get('message_id')
		if mid:
			by_id[mid] = e
	for n in new:
		mid = n.get('message_id')
		if mid:
			by_id[mid] = n
	# sort by received_date desc if present
	def sort_key(item):
		rd = item.get('received_date')
		try:
			return dt.datetime.fromisoformat(str(rd).replace('Z', '+00:00'))
		except Exception:
			return dt.datetime.min
	return sorted(by_id.values(), key=sort_key, reverse=True)

def validate_cohere_key(debug: bool = False) -> bool:
    if not COHERE_API_KEY:
        print("COHERE_API_KEY not set (empty).")
        return False
    test_payload = {
        "model": COHERE_MODEL,
        "messages": [{"role": "user", "content": "Ping"}],
        "max_tokens": 1
    }
    try:
        r = requests.post("https://api.cohere.com/v2/chat",
                          json=test_payload,
                          headers={"Authorization": f"Bearer {COHERE_API_KEY}", "Content-Type": "application/json"},
                          timeout=15)
        if r.status_code == 401:
            if debug:
                print(f"[debug] Cohere auth failure payload: {r.text[:400]}")
            print("Cohere auth failed (401). Check COHERE_API_KEY value and model name (COHERE_MODEL).")
            return False
        if r.status_code >= 400:
            if debug:
                print(f"[debug] Cohere test call status={r.status_code} body={r.text[:400]}")
            print(f"Cohere test call failed (HTTP {r.status_code}). Adjust model or retry.")
            return False
        if debug:
            print("[debug] Cohere key validated.")
        return True
    except Exception as e:
        if debug:
            print(f"[debug] Cohere validation exception: {e}")
        print("Failed to validate Cohere key (network or config issue).")
        return False

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description='Summarize unread Gmail emails.')
    p.add_argument('--days', type=int, default=2, help='Look back this many days (default 2).')
    p.add_argument('--sentences', type=int, default=DEFAULT_SENTENCES, help='Target sentences per summary.')
    p.add_argument('--max-emails', type=int, default=100, help='Max unread emails to fetch (default 100).')
    p.add_argument('--query-extra', type=str, default='', help='Extra Gmail search query terms appended (e.g. from:boss@example.com).')
    p.add_argument('--json-output', type=str, default='gmail_summaries.json', help='Output JSON file (append/merge).')
    p.add_argument('--mark-read', action='store_true', help='Mark messages as read after summarizing (requires gmail.modify scope).')
    p.add_argument('--debug', action='store_true', help='Verbose debug output.')
    p.add_argument('--resummarize-all', action='store_true', help='Ignore existing summaries and re-summarize all selected emails.')
    p.add_argument('--force-reauth', action='store_true', help='Ignore existing token and force OAuth reauthorization.')
    p.add_argument('--validate-query', action='store_true', help='Validate the constructed Gmail query before full run.')
    p.add_argument('--client-secret', type=str, help='Override path to Gmail OAuth client secret JSON (takes precedence over env).')
    p.add_argument('--promotion-report', action='store_true',
                   help='Generate promotional_senders_gmail.json with frequency & samples.')
    p.add_argument('--promotion-report-path', default='promotional_senders_gmail.json',
                   help='Path for promotional sender report JSON.')
    p.add_argument('--skip-promotions', action='store_true',
                   help='Do not summarize emails classified as promotional.')
    p.add_argument('--no-gmail-promo-category', action='store_true',
                   help='Ignore Gmail CATEGORY_PROMOTIONS label when classifying promotions.')
    args = p.parse_args(argv)

    global CLIENT_SECRETS_FILE
    if args.client_secret:
        override_path = Path(args.client_secret).expanduser()
        if not override_path.exists():
            print(f"--client-secret file not found: {override_path}")
            return 6
        CLIENT_SECRETS_FILE = override_path
        if args.debug:
            print(f"[debug] Using overridden client secret file: {CLIENT_SECRETS_FILE}")

    if not COHERE_API_KEY:
        print('Missing COHERE_API_KEY in environment/.env.')
        return 2

    if not validate_cohere_key(debug=args.debug):
        return 7

    try:
        service = build_service(mark_read=args.mark_read, debug=args.debug, force_reauth=args.force_reauth)
    except Exception as e:
        print(f'Failed to build Gmail service: {e}')
        return 3

    query_preview = gmail_query(args.days, args.query_extra)
    if args.validate_query:
        ok = _validate_query(service, query_preview, debug=args.debug)
        if not ok:
            print('Aborting due to invalid query (see diagnostics above).')
            return 5

    msg_ids = list_unread_messages(service, days=args.days, max_results=args.max_emails,
                                   extra_query=args.query_extra, debug=args.debug)
    if not msg_ids:
        print('No unread emails found for criteria.')
        return 0

    existing = load_existing(Path(args.json_output))
    existing_ids_with_summaries = {e.get('message_id') for e in existing if e.get('summary')}

    promotional_stats = {}  # sender -> dict(count, promo_hits, sample_subjects)
    def _record_promo(from_hdr: str, subject: str, is_promo: bool):
        key = (from_hdr or "").lower()
        if key not in promotional_stats:
            promotional_stats[key] = {
                "sender": key,
                "count": 0,
                "promotional_hits": 0,
                "sample_subjects": []
            }
        st = promotional_stats[key]
        st["count"] += 1
        if is_promo:
            st["promotional_hits"] += 1
        if len(st["sample_subjects"]) < 5:
            st["sample_subjects"].append(subject)

    new_entries: List[Dict[str, Any]] = []
    for mid in msg_ids:
        if (not args.resummarize_all) and mid in existing_ids_with_summaries:
            if args.debug:
                print(f"[debug] Skipping already summarized message {mid}")
            continue
        full = fetch_message(service, mid, debug=args.debug)
        if not full:
            continue
        payload = full.get('payload', {})
        headers = parse_headers(payload)
        subject = headers.get('subject', '(No subject)')
        from_hdr = headers.get('from', '')
        # Detect via heuristics/keywords
        promo_flag = is_promotional_gmail(subject, from_hdr)
        # Add Gmail native Promotions category if present (unless disabled)
        label_ids = full.get('labelIds', []) or []
        gmail_category_promo = ('CATEGORY_PROMOTIONS' in label_ids) and (not args.no_gmail_promo_category)
        if gmail_category_promo:
            promo_flag = True
        _record_promo(from_hdr, subject, promo_flag)
        if promo_flag and args.skip_promotions:
            if args.debug:
                reason = " (Gmail CATEGORY_PROMOTIONS)" if gmail_category_promo else ""
                print(f"[debug] Skipping promotional email id={mid}{reason} subject='{subject[:70]}'")
            if args.mark_read:
                pass
            continue
        date_hdr = headers.get('date')
        received_iso = None
        internal = full.get('internalDate')
        if internal:
            try:
                received_iso = dt.datetime.utcfromtimestamp(int(internal) / 1000).isoformat() + 'Z'
            except Exception:
                received_iso = None
        body_text = extract_plain_from_payload(payload)
        if not body_text:
            snippet = full.get('snippet', '') or ''
            body_text = snippet
        if args.debug:
            print(f"[debug] Summarizing id={mid} subject='{subject[:80]}' len(body)={len(body_text)} promo={promo_flag}")
        prompt = build_prompt(body_text, args.sentences)
        summary = cohere_chat(prompt, debug=args.debug)
        if not summary:
            if args.debug:
                print('[debug] Empty summary returned; skipping entry.')
            continue
        entry = {
            'type': 'gmail',
            'message_id': mid,
            'subject': subject,
            'from': from_hdr,
            'to': headers.get('to'),
            'received_date': received_iso,
            'summary': summary,
            'model': COHERE_MODEL,
            'promotional': promo_flag,
            'gmail_category_promotions': gmail_category_promo
        }
        new_entries.append(entry)
        if args.mark_read:
            mark_read(service, mid, debug=args.debug)

    # Build promotional report if requested (even if no new summaries)
    if args.promotion_report:
        report_list = []
        for sender, data in promotional_stats.items():
            if not sender:
                continue
            ratio = (data["promotional_hits"] / data["count"]) if data["count"] else 0.0
            report_list.append({
                "sender": sender,
                "count": data["count"],
                "promotional_classifications": data["promotional_hits"],
                "promo_ratio": round(ratio, 3),
                "likely_promotional": ratio >= 0.5 or any(frag in sender for frag in PROMO_SENDER_SUBSTRINGS),
                "sample_subjects": data["sample_subjects"]
            })
        report_list.sort(key=lambda x: (not x["likely_promotional"], -x["count"], x["sender"]))
        try:
            Path(args.promotion_report_path).write_text(
                json.dumps(report_list, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f"Wrote promotional sender report ({len(report_list)} senders) -> {args.promotion_report_path}")
        except Exception as e:
            print(f"Failed writing promotional report: {e}")

    if not new_entries:
        print('No new summaries created (after promotional filtering).' )
        return 0

    merged = dedupe_and_merge(existing, new_entries)
    try:
        Path(args.json_output).write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"Wrote {len(merged)} total summarized Gmail emails -> {args.json_output}")
    except Exception as e:
        print(f'Failed writing {args.json_output}: {e}')
        return 4

    return 0

if __name__ == '__main__':
    sys.exit(main())
