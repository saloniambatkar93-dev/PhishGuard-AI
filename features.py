"""Lexical feature extraction for URL phishing detection.

Everything here works purely on the URL string. No network request is ever
made, so scanning a malicious link is safe and fast.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, List, Tuple
from urllib.parse import unquote, urlparse

# --------------------------------------------------------------------------
# Static knowledge used by the extractor
# --------------------------------------------------------------------------
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "verify", "verification", "account",
    "update", "secure", "security", "banking", "confirm", "password",
    "passwd", "wallet", "billing", "invoice", "payment", "suspend",
    "unlock", "recover", "validate", "authenticate", "credential", "webscr",
    "alert", "limited", "support", "helpdesk",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy", "s.id",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "gq", "tk", "ml", "ga", "cf", "work", "support",
    "loan", "zip", "mov", "icu", "rest", "country", "kim", "men", "party",
    "review", "stream", "download", "racing", "win", "bid", "buzz", "cyou",
}

BRANDS = [
    "paypal", "apple", "google", "microsoft", "amazon", "netflix", "facebook",
    "instagram", "whatsapp", "linkedin", "dropbox", "adobe", "chase",
    "wellsfargo", "bankofamerica", "citibank", "hsbc", "sbi", "hdfc", "icici",
    "paytm", "coinbase", "binance", "metamask", "dhl", "fedex", "usps",
    "steam", "spotify", "ebay", "office365", "outlook",
]

# Registered domains of the brands above (used to tell a genuine brand domain
# from a look-alike). Only the second-level label is compared.
_MULTI_PART_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.in", "net.in", "org.in",
    "gov.in", "ac.in", "co.jp", "com.au", "net.au", "org.au", "co.nz",
    "com.br", "com.cn", "com.mx", "co.za", "com.sg", "com.tr", "co.lk",
}

_IP_V4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_HEX_ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")

FEATURE_NAMES: List[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_digits",
    "digit_ratio",
    "num_subdomains",
    "path_depth",
    "num_query_params",
    "num_special_chars",
    "has_ip_address",
    "has_at_symbol",
    "uses_https",
    "has_port",
    "double_slash_in_path",
    "num_hex_escapes",
    "is_shortener",
    "has_punycode",
    "suspicious_tld",
    "suspicious_keyword_count",
    "brand_in_subdomain_or_path",
    "hostname_entropy",
    "longest_token_length",
    "hyphens_in_domain",
    "digits_in_domain",
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def normalize_url(url: str) -> str:
    """Strip whitespace and make sure the URL has a scheme."""
    url = (url or "").strip()
    if not url:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", url):
        url = "http://" + url
    return url


def _split_host(host: str) -> Tuple[str, str, List[str]]:
    """Return (registered_domain, tld, subdomain_labels) for a hostname."""
    host = host.lower().strip(".")
    if not host:
        return "", "", []
    if _IP_V4.match(host):
        return host, "", []
    labels = host.split(".")
    if len(labels) == 1:
        return host, "", []
    last_two = ".".join(labels[-2:])
    if last_two in _MULTI_PART_SUFFIXES and len(labels) >= 3:
        registered = ".".join(labels[-3:])
        tld = last_two
        subs = labels[:-3]
    else:
        registered = ".".join(labels[-2:])
        tld = labels[-1]
        subs = labels[:-2]
    return registered, tld, subs


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _is_ip(host: str) -> bool:
    host = host.strip("[]")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    # Decimal / hex encoded IPs such as http://3232235777 or http://0xC0A80001
    return bool(re.fullmatch(r"\d{8,10}", host) or re.fullmatch(r"0x[0-9a-fA-F]{6,8}", host))


def parse_url(url: str):
    """Parse a URL into a small dict of reusable parts."""
    clean = normalize_url(url)
    try:
        p = urlparse(clean)
        host = (p.hostname or "").lower()
        port = p.port
        userinfo = (p.username or "").lower()
    except ValueError:
        p = urlparse("http://invalid.invalid")
        host, port, userinfo = "", None, ""
    registered, tld, subs = _split_host(host)
    return {
        "url": clean,
        "scheme": p.scheme.lower(),
        "host": host,
        "port": port,
        "path": p.path or "",
        "query": p.query or "",
        "registered": registered,
        "tld": tld,
        "subdomains": subs,
        "userinfo": userinfo,
    }


def _brand_misuse(parts: dict) -> str:
    """Return the brand name if it is used deceptively, else ''.

    A brand is "misused" when it appears in the sub-domains, in the path, or
    inside a longer/hyphenated registered-domain label, but the registered
    domain itself is not exactly that brand.
    """
    reg_label = parts["registered"].split(".")[0] if parts["registered"] else ""
    sub_text = ".".join(parts["subdomains"])
    path_text = unquote(parts["path"]).lower()
    user_text = parts.get("userinfo", "")
    for brand in BRANDS:
        if reg_label == brand:
            continue  # genuine brand label (e.g. paypal.com)
        if brand in reg_label:
            return brand  # e.g. paypal-secure, secure-paypal123
        if brand in sub_text or brand in path_text or brand in user_text:
            return brand
    return ""


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def extract_features(url: str) -> Dict[str, float]:
    """Convert a URL string into a dict of numeric features."""
    parts = parse_url(url)
    full = parts["url"]
    host = parts["host"]
    path = parts["path"]
    query = parts["query"]
    registered = parts["registered"]
    reg_label = registered.split(".")[0] if registered else ""
    full_lower = unquote(full).lower()

    digits = sum(ch.isdigit() for ch in full)
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", full_lower) if t]
    special = sum(full.count(c) for c in "@?&=%$#!~*")

    feats = {
        "url_length": len(full),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": host.count("."),
        "num_hyphens": full.count("-"),
        "num_underscores": full.count("_"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(full), 1),
        "num_subdomains": len(parts["subdomains"]),
        "path_depth": len([s for s in path.split("/") if s]),
        "num_query_params": len([q for q in query.split("&") if q]),
        "num_special_chars": special,
        "has_ip_address": int(_is_ip(host)),
        "has_at_symbol": int("@" in full.split("?")[0]),
        "uses_https": int(parts["scheme"] == "https"),
        "has_port": int(parts["port"] not in (None, 80, 443)),
        "double_slash_in_path": int("//" in path),
        "num_hex_escapes": len(_HEX_ESCAPE.findall(full)),
        "is_shortener": int(registered in SHORTENERS),
        "has_punycode": int("xn--" in host),
        "suspicious_tld": int(parts["tld"] in SUSPICIOUS_TLDS),
        "suspicious_keyword_count": sum(full_lower.count(k) for k in SUSPICIOUS_KEYWORDS),
        "brand_in_subdomain_or_path": int(bool(_brand_misuse(parts))),
        "hostname_entropy": _entropy(host),
        "longest_token_length": max((len(t) for t in tokens), default=0),
        "hyphens_in_domain": reg_label.count("-"),
        "digits_in_domain": sum(ch.isdigit() for ch in reg_label),
    }
    return {name: float(feats[name]) for name in FEATURE_NAMES}


def features_to_vector(url: str) -> List[float]:
    feats = extract_features(url)
    return [feats[name] for name in FEATURE_NAMES]


def explain(url: str) -> List[Tuple[str, str]]:
    """Return human-readable (severity, message) findings for a URL.

    severity is one of: "high", "medium", "low", "good".
    """
    parts = parse_url(url)
    f = extract_features(url)
    out: List[Tuple[str, str]] = []

    if f["has_ip_address"]:
        out.append(("high", "Uses a raw IP address instead of a domain name."))
    if f["has_at_symbol"]:
        out.append(("high", "Contains an '@' symbol, which can hide the real destination."))
    if f["has_punycode"]:
        out.append(("high", "Uses punycode (xn--), often seen in look-alike (homograph) domains."))
    brand = _brand_misuse(parts)
    if brand:
        out.append(("high", f"Mentions the brand '{brand}' but the real domain is "
                            f"'{parts['registered']}'."))
    if f["is_shortener"]:
        out.append(("medium", "Link shortener hides the final destination."))
    if f["suspicious_tld"]:
        out.append(("medium", f"Top-level domain '.{parts['tld']}' is frequently abused."))
    if f["suspicious_keyword_count"] >= 2:
        out.append(("medium", f"Contains {int(f['suspicious_keyword_count'])} sensitive keywords "
                              "(login, verify, secure, ...)."))
    elif f["suspicious_keyword_count"] == 1:
        out.append(("low", "Contains a sensitive keyword (login, verify, secure, ...)."))
    if f["num_subdomains"] >= 3:
        out.append(("medium", f"Has {int(f['num_subdomains'])} sub-domain levels."))
    if f["hyphens_in_domain"] >= 2:
        out.append(("medium", "Domain name contains multiple hyphens."))
    if f["url_length"] > 90:
        out.append(("low", f"URL is very long ({int(f['url_length'])} characters)."))
    if f["has_port"]:
        out.append(("medium", f"Uses a non-standard port ({parts['port']})."))
    if f["num_hex_escapes"] >= 3:
        out.append(("low", "Heavy percent-encoding may be hiding the real content."))
    if f["double_slash_in_path"]:
        out.append(("low", "Contains '//' inside the path (possible redirect trick)."))
    if f["digits_in_domain"] >= 3:
        out.append(("low", "Domain name contains many digits."))
    if not f["uses_https"]:
        out.append(("low", "Does not use HTTPS."))
    else:
        out.append(("good", "Uses HTTPS (note: phishing sites can use HTTPS too)."))
    if not any(sev in ("high", "medium") for sev, _ in out):
        out.append(("good", "No strong structural red flags found in the URL."))
    return out
