#!/usr/bin/env python3
"""Summarize unread Outlook/Hotmail emails from the last N days using Cohere only.

Usage:
  python summarize_outlook.py --days 2 --sentences 6 --json-output outlook_summaries.json

Requires:
  - AZURE_CLIENT_ID (or --client-id)
  - (optional) AZURE_TENANT_ID
  - COHERE_API_KEY (env or --cohere-key)
  - COHERE_MODEL (env or --cohere-model) else defaults to command-r7b-12-2024

Permissions:
  Azure app must be a public client with delegated Mail.Read (Mail.ReadWrite to use --mark-read).

Caching:
  Uses .email_cache.json (disable with --no-cache or force refresh by deleting file).
"""
from __future__ import annotations

import os
import sys
import argparse
import datetime
import json
from typing import Optional, Dict, Any, List

import requests
import msal
import html2text
from dotenv import load_dotenv

load_dotenv()

BASE_PROMPT = (
    "You are an email summarizer. Summarize the provided email body.\n"
    "Rules:\n"
    "1. Length: TARGET_SENTENCES sentences (rich detail, no filler).\n"
    "2. Use only facts present in the text. No invented people, numbers, links, or events.\n"
    "3. If info is missing/unclear -> output exactly: The text does not contain relevant information.\n"
    "4. Neutral, professional voice.\n"
    "5. Bullet points allowed if multiple distinct topics.\n"
    "6. EXCLUDE all boilerplate: unsubscribe links, privacy policies, terms & conditions, legal/confidentiality disclaimers, tracking codes, addresses, phone numbers, social media handles, mailing list footer text, marketing footers.\n"
    "7. Do NOT mention that such disclaimers or unsubscribe options exist. Focus ONLY on substantive human-authored content (intent, decisions, key facts, requests, next actions).\n"
    "Output ONLY the summary text.\n"
)

FACT_CHECK_PROMPT = (
    "You are a fact consistency checker.\n"
    "Given ORIGINAL email body and a SUMMARY, list any hallucinated or unsupported claims in SUMMARY.\n"
    "Return JSON: { \"unsupported\": [list of verbatim unsupported fragments], \"ok\": true/false }.\n"
    "If everything supported: { \"unsupported\": [], \"ok\": true }.\n"
)

# ---------------- OAuth / Graph ---------------- #

def get_msal_app(client_id: str, tenant: Optional[str] = None) -> msal.PublicClientApplication:
    tenant_part = tenant or os.environ.get("AZURE_TENANT_ID") or "common"
    authority = f"https://login.microsoftonline.com/{tenant_part}"
    return msal.PublicClientApplication(client_id, authority=authority)

def acquire_token_device_flow(app: msal.PublicClientApplication, scopes: List[str]) -> Dict[str, Any]:
    flow = app.initiate_device_flow(scopes=scopes)
    if "user_code" not in flow:
        raise RuntimeError("Failed to create device flow: %s" % flow)
    print(flow["message"])
    sys.stdout.flush()
    result = app.acquire_token_by_device_flow(flow)
    if "access_token" not in result:
        raise RuntimeError("Failed to acquire token: %s" % result)
    return result

def fetch_unread_messages(access_token: str, days: int = 7, top: int = 100) -> List[Dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    url = "https://graph.microsoft.com/v1.0/me/mailFolders/Inbox/messages"
    params = {
        "$top": str(top),
        "$orderby": "receivedDateTime desc",
        "$select": "subject,body,bodyPreview,receivedDateTime,isRead,id,from",
    }
    resp = requests.get(url, headers=headers, params=params)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("value", [])

    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    result = []
    for m in items:
        rdt = m.get("receivedDateTime")
        if not rdt:
            continue
        try:
            dt = datetime.datetime.fromisoformat(rdt.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            else:
                dt = dt.astimezone(datetime.timezone.utc)
        except Exception:
            continue
        if dt >= cutoff and not m.get("isRead", False):
            result.append(m)
    return result

# ---------------- Cache ---------------- #

def _cache_path() -> str:
    return os.path.join(os.path.dirname(__file__), ".email_cache.json")

def load_cache(ttl_seconds: int) -> Optional[List[Dict[str, Any]]]:
    path = _cache_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            j = json.load(f)
        ts = j.get("stored_at")
        if not ts:
            return None
        stored = datetime.datetime.fromisoformat(ts)
        if stored.tzinfo is None:
            stored = stored.replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        if (now - stored).total_seconds() > ttl_seconds:
            return None
        return j.get("messages")
    except Exception:
        return None

def save_cache(messages: List[Dict[str, Any]]) -> None:
    path = _cache_path()
    payload = {"stored_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "messages": messages}
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception:
        pass

# ---------------- Text helpers ---------------- #

def extract_text_from_body(body: Dict[str, Any]) -> str:
    if not body:
        return ""
    cont = body.get("content", "")
    ctype = body.get("contentType", "text")
    if ctype.lower() == "html":
        return html2text.html2text(cont).strip()
    return cont.strip()

def _build_summary_prompt(body: str, target_sentences: int) -> str:
    trimmed = body if len(body) <= 20000 else body[:20000] + "\n\n[truncated]"
    return BASE_PROMPT.replace("TARGET_SENTENCES", str(target_sentences)) + "\nEMAIL BODY:\n" + trimmed

# ---------------- Cohere only ---------------- #

def cohere_chat(api_key: str, model: str, prompt: str, max_tokens: int = 512, debug: bool = False) -> Optional[str]:
    url = "https://api.cohere.com/v2/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=90)
        if debug:
            print(f"[debug] Cohere chat status={r.status_code}")
        r.raise_for_status()
        j = r.json()
        msg = j.get("message")
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                for seg in content:
                    if isinstance(seg, dict) and seg.get("type") == "text":
                        txt = seg.get("text")
                        if txt:
                            return txt.strip()
        return None
    except Exception as e:
        if debug:
            print("[debug] Cohere exception:", repr(e))
        return None

def cohere_fact_check(api_key: str, model: str, original: str, summary: str, debug: bool = False) -> Optional[Dict[str, Any]]:
    prompt = (
        FACT_CHECK_PROMPT
        + "\nORIGINAL:\n"
        + original
        + "\nSUMMARY:\n"
        + summary
        + "\nRespond ONLY with JSON."
    )
    out = cohere_chat(api_key, model, prompt, max_tokens=400, debug=debug)
    if not out:
        return None
    import re
    try:
        # Extract first JSON object
        m = re.search(r"\{.*\}", out, re.DOTALL)
        if not m:
            return None
        return json.loads(m.group(0))
    except Exception:
        return None

# ---------------- Summarization ---------------- #

def summarize_text(text: str, api_key: str, model: str, target_sentences: int, debug: bool = False) -> str:
    if not text.strip():
        return "The text does not contain relevant information."
    prompt = _build_summary_prompt(text, target_sentences)
    out = cohere_chat(api_key, model, prompt, debug=debug)
    if not out:
        return "The text does not contain relevant information."
    return out

# ---------------- Promotional Filtering ---------------- #

# Parts of a sender's address or of a subject that mark an e-mail as promotional (case is ignored).
# Add the shops and newsletters you never want summarized.
PROMO_SENDER_SUBSTRINGS = [
    "newsletter", "mailer", "marketing", "promo", "offers", "ofertas",
    "beehiiv.com",  # many marketing newsletters
]

PROMO_SUBJECT_KEYWORDS = [
    "oferta", "ofertas", "descuento", "descuentos", "prime", "flash sale", "sale", "%", "cupón",
    "cine", "cinema", "2x1", "promoción", "promocion", "webinar", "workshop", "taller",
    "beneficios", "aprovecha", "aprovechá", "aproveche", "suscríbete", "suscribete", "subscribe",
    "¡solo por", "solo por 24", "scanner", "escáner", "rentabilidad",
    "cdt", "extracto", "estado de cuenta", "pago listo", "ya quedó tu pago", "pago pse", "pagaste",
]

def is_promotional(subject: str, sender: Optional[str]) -> bool:
    subj_l = (subject or "").lower()
    sender_l = (sender or "").lower()
    for dom in PROMO_SENDER_SUBSTRINGS:
        if dom in sender_l:
            return True
    for kw in PROMO_SUBJECT_KEYWORDS:
        if kw in subj_l:
            return True
    # Heuristic: very high percent of uppercase & contains discount symbol
    if "%" in subj_l and sum(c.isupper() for c in subject) >= max(4, int(0.5 * len(subject) )):
        return True
    return False

def build_promotional_report(messages: List[Dict[str, Any]], report_path: str) -> None:
    """
    Build a frequency report of promotional senders (and candidates) from the fetched messages.
    Only considers the current message batch (within --days and unread filter).
    """
    from collections import defaultdict

    sender_stats = defaultdict(lambda: {
        "count": 0,
        "subjects": [],
        "promotional_hits": 0
    })

    for m in messages:
        subject = m.get("subject") or "(No subject)"
        frm = m.get("from") or {}
        sender_addr = ""
        if isinstance(frm, dict):
            ea = frm.get("emailAddress") or {}
            if isinstance(ea, dict):
                sender_addr = (ea.get("address") or ea.get("name") or "").lower()
        promo_flag = is_promotional(subject, sender_addr)
        st = sender_stats[sender_addr]
        st["count"] += 1
        if len(st["subjects"]) < 5:
            st["subjects"].append(subject)
        if promo_flag:
            st["promotional_hits"] += 1

    report = []
    for sender, data in sender_stats.items():
        if not sender:
            continue
        promo_ratio = (data["promotional_hits"] / data["count"]) if data["count"] else 0.0
        report.append({
            "sender": sender,
            "count": data["count"],
            "sample_subjects": data["subjects"],
            "promotional_classifications": data["promotional_hits"],
            "promo_ratio": round(promo_ratio, 3),
            "likely_promotional": promo_ratio >= 0.5 or any(
                d in sender for d in PROMO_SENDER_SUBSTRINGS
            )
        })

    # Sort: likely promotional first, then count desc
    report.sort(key=lambda x: (not x["likely_promotional"], -x["count"], x["sender"]))

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Wrote promotional sender report to {report_path} ({len(report)} senders).")
    except Exception as e:
        print(f"Failed writing promotional report {report_path}: {e}")

# ---------------- Main ---------------- #

def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize unread Outlook/Hotmail emails using Cohere only.")
    parser.add_argument("--days", type=int, default=7, help="Look back this many days (default: 7)")
    parser.add_argument("--mark-read", action="store_true", help="Mark messages as read after summarizing")
    parser.add_argument("--cache-ttl", type=int, default=86400, help="Cache TTL seconds (default 86400)")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache usage")
    parser.add_argument("--sentences", type=int, default=8, help="Target number of sentences")
    parser.add_argument("--fact-check", action="store_true", help="Run fact consistency check (uses Cohere again)")
    parser.add_argument("--json-output", default="outlook_summaries.json",
                        help="Write summaries to JSON (default: outlook_summaries.json). A bare filename is written next to this script.")
    parser.add_argument("--no-json", action="store_true",
                        help="Do not write any JSON output file (overrides --json-output).")
    parser.add_argument("--client-id", default=os.environ.get("AZURE_CLIENT_ID"), help="Azure app client id")
    parser.add_argument("--tenant", default=os.environ.get("AZURE_TENANT_ID"), help="Azure tenant id (e.g. common, consumers)")
    parser.add_argument("--cohere-key", default=os.environ.get("COHERE_API_KEY"), help="Cohere API key")
    parser.add_argument("--cohere-model", default=os.environ.get("COHERE_MODEL", "command-r7b-12-2024"), help="Cohere model id")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    # NEW refresh flags
    parser.add_argument("--refresh-today", action="store_true",
                        help="Ignore cache and only summarize messages received today (UTC).")
    parser.add_argument("--refresh-channels", type=str,
                        help="Comma-separated substrings of sender (email/name) to refresh (ignores cache).")
    promo_group = parser.add_mutually_exclusive_group()
    promo_group.add_argument("--skip-promotions", action="store_true",
                             help="Skip summarizing promotional / commercial offer emails (pattern-based).")
    promo_group.add_argument("--include-promotions", action="store_true",
                             help="Force include promotions even if default filtering enabled.")
    parser.add_argument("--default-skip-promotions", action="store_true",
                        help="Enable promotional skipping by default (allows caller to opt-in globally without passing --skip-promotions each run).")
    parser.add_argument("--promotion-report", action="store_true",
                        help="Generate a promotional sender frequency report (promotional_senders.json).")
    parser.add_argument("--promotion-report-path", default="promotional_senders.json",
                        help="Path for the promotional sender report JSON.")
    args = parser.parse_args()

    # A bare filename is written next to this script
    if args.json_output and os.path.dirname(args.json_output) == "":
        args.json_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.json_output)
    if not args.cohere_key:
        print("COHERE_API_KEY missing (set env or pass --cohere-key).")
        return 1

    client_id = args.client_id
    if not client_id:
        client_id = input("Enter Azure AD app client id (or set AZURE_CLIENT_ID): ").strip()
    if not client_id:
        print("Client id required.")
        return 2

    # Console encoding safety
    try:
        if sys.stdout and getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
        if sys.stderr and getattr(sys.stderr, "encoding", "").lower() not in ("utf-8", "utf8"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
    except Exception:
        pass

    print(f"Using Cohere model: {args.cohere_model}")

    app = get_msal_app(client_id, tenant=args.tenant)
    scopes = ["Mail.ReadWrite"] if args.mark_read else ["Mail.Read"]
    try:
        token = acquire_token_device_flow(app, scopes)
    except RuntimeError as e:
        em = str(e)
        if "9002346" in em and (not args.tenant or args.tenant.lower() != "consumers"):
            print("AADSTS9002346 -> retrying with tenant 'consumers'")
            app = get_msal_app(client_id, tenant="consumers")
            token = acquire_token_device_flow(app, scopes)
        else:
            raise
    access_token = token.get("access_token")
    if not access_token:
        print("Failed to obtain access token.")
        return 3

    messages = None
    # Decide cache usage
    bypass_cache = args.no_cache or args.refresh_today or bool(args.refresh_channels)
    if not bypass_cache:
        messages = load_cache(args.cache_ttl)
        if messages is not None:
            print(f"Loaded {len(messages)} messages from cache.")
    else:
        if args.debug:
            print("[debug] Bypassing cache due to refresh flags/no-cache.")
    if messages is None:
        try:
            messages = fetch_unread_messages(access_token, days=args.days)
            if not bypass_cache:
                save_cache(messages)
            else:
                if args.debug:
                    print("[debug] Not saving fetched messages to cache (refresh mode).")
        except Exception as e:
            print("Failed to fetch messages:", e)
            return 4

    if not messages:
        print(f"No unread messages in last {args.days} days.")
        if args.promotion_report:
            # still write an empty report for downstream tooling
            try:
                with open(args.promotion_report_path, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
                print(f"Wrote promotional sender report to {args.promotion_report_path} (empty).")
            except Exception as e:
                print(f"Failed writing empty promotional report: {e}")
        if not args.no_json:
            out_path = args.json_output
            try:
                with open(out_path, "w", encoding="utf-8") as jf:
                    json.dump([], jf, ensure_ascii=False, indent=2)
                print(f"Wrote JSON output to {out_path} (empty list)")
            except Exception as e:
                print(f"Failed writing empty JSON file {out_path}: {e}")
        return 0

    # Apply refresh filters
    if args.refresh_today:
        today = datetime.datetime.utcnow().date()
        before_count = len(messages)
        filtered = []
        for m in messages:
            rdt = m.get("receivedDateTime")
            if not rdt:
                continue
            try:
                dt_obj = datetime.datetime.fromisoformat(rdt.replace("Z", "+00:00"))
                dt_utc = dt_obj.astimezone(datetime.timezone.utc)
                if dt_utc.date() == today:
                    filtered.append(m)
            except Exception:
                continue
        messages = filtered
        if args.debug:
            print(f"[debug] --refresh-today kept {len(messages)}/{before_count} messages (UTC date match).")
    if args.refresh_channels:
        patterns = [p.strip().lower() for p in args.refresh_channels.split(",") if p.strip()]
        before_count = len(messages)
        filtered = []
        for m in messages:
            sender = None
            frm = m.get("from") or {}
            if isinstance(frm, dict):
                ea = frm.get("emailAddress") or {}
                if isinstance(ea, dict):
                    sender = (ea.get("address") or ea.get("name") or "").lower()
            if sender and any(p in sender for p in patterns):
                filtered.append(m)
        messages = filtered
        if args.debug:
            print(f"[debug] --refresh-channels patterns={patterns} kept {len(messages)}/{before_count} messages.")

    # Optional promotional sender report BEFORE skipping (so we analyze original set)
    if args.promotion_report:
        build_promotional_report(messages, args.promotion_report_path)

    exported: List[Dict[str, Any]] = []
    for m in messages:
        subject = m.get("subject") or "(No subject)"
        body = m.get("body") or {}
        text = extract_text_from_body(body) or m.get("bodyPreview", "")
        sender = None
        frm = m.get("from") or {}
        if isinstance(frm, dict):
            ea = frm.get("emailAddress") or {}
            if isinstance(ea, dict):
                sender = ea.get("address") or ea.get("name")

        # Determine if promotional and should be skipped
        promotional = False
        if not args.include_promotions and (args.skip_promotions or args.default_skip_promotions):
            if is_promotional(subject, sender):
                promotional = True
        if promotional:
            if args.debug:
                print(f"[debug] Skipping promotional email subject='{subject[:70]}' sender='{sender}'")
            continue
        if args.debug:
            print(f"[debug] Summarizing subject='{subject[:70]}' sender='{sender}' len(body)={len(text)}")

        summary = summarize_text(text, args.cohere_key, args.cohere_model, args.sentences, debug=args.debug)

        fact_result = None
        if args.fact_check and summary:
            fact_result = cohere_fact_check(args.cohere_key, args.cohere_model, text, summary, debug=args.debug)
            if args.debug and fact_result:
                print(f"[debug] Fact check: {fact_result}")

        if args.mark_read:
            try:
                # Mark read
                url = f"https://graph.microsoft.com/v1.0/me/messages/{m.get('id')}"
                patch = {"isRead": True}
                r = requests.patch(url, headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}, json=patch)
                r.raise_for_status()
            except Exception as e:
                if args.debug:
                    print("[debug] Failed to mark read:", e)

        exported.append({
            "type": "outlook",
            "message_id": m.get("id"),
            "subject": subject,
            "from": sender,
            "sender": sender,
            "received_date": m.get("receivedDateTime"),
            "summary": summary,
            "model": args.cohere_model,
            "fact_check": fact_result,
        })

    # Merge with existing JSON (if any) using message_id (preferred) or (subject, received_date)
    out_path = args.json_output
    if args.no_json:
        print(f"Processed {len(exported)} messages (new). JSON output suppressed (--no-json). Total new only: {len(exported)}")
        return 0
    existing: List[Dict[str, Any]] = []
    if out_path and os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as jf:
                data = json.load(jf)
                if isinstance(data, list):
                    existing = data
        except Exception as e:
            if args.debug:
                print(f"[debug] Failed reading existing {out_path}: {e}")
    index = {}
    # Seed with existing
    for item in existing:
        key = item.get("message_id") or (item.get("subject"), item.get("received_date"))
        index[key] = item
    # Add / replace with new
    for item in exported:
        key = item.get("message_id") or (item.get("subject"), item.get("received_date"))
        index[key] = item
    # Sort newest first
    def _sort_key(it):
        rd = it.get("received_date")
        try:
            return datetime.datetime.fromisoformat(str(rd).replace("Z", "+00:00"))
        except Exception:
            return datetime.datetime.min
    merged = sorted(index.values(), key=_sort_key, reverse=True)
    try:
        with open(out_path, "w", encoding="utf-8") as jf:
            json.dump(merged, jf, ensure_ascii=False, indent=2)
        print(f"Wrote JSON output to {out_path} (merged {len(merged)} entries; {len(exported)} new)")
    except Exception as e:
        print("Failed writing JSON:", e)

    print(f"Processed {len(exported)} messages (new). Total stored: {len(merged)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
