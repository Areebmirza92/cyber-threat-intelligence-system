"""Domain-aware CTI NLP extractor, IOC parser, spaCy EntityRuler NER, and STIX 2.1 bundle generator."""

from __future__ import annotations

import html
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

try:
    import spacy
    from spacy.language import Language
    from spacy.pipeline import EntityRuler

    SPACY_AVAILABLE = True
except (ImportError, OSError):
    spacy = None  # type: ignore[assignment]
    Language = Any  # type: ignore[misc,assignment]
    EntityRuler = Any  # type: ignore[misc,assignment]
    SPACY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Custom Cybersecurity Regex Patterns (preserve '.', ':', '/', '-')
# ---------------------------------------------------------------------------
# Matches standard IPv4 addresses AND dotted-quad IPv4-shaped synthetic IOCs (e.g. 123.456.78.9)
# while categorizing strict RFC-valid IPv4 separately if needed.
IPV4_STRICT_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
IPV4_CANDIDATE_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# URLs preserving protocol, domain, port (:), path (/), query, and hyphens (-)
URL_RE = re.compile(
    r"\bhttps?://[A-Za-z0-9.\-]+(?::\d{1,5})?(?:/[^\s<>\"'\]\)]*)?",
    re.IGNORECASE,
)

# Executable / script / payload filenames (e.g., infected.exe, spam.exe, payload-v2.ps1)
EXECUTABLE_RE = re.compile(
    r"\b[A-Za-z0-9_.\-]+\.(?:exe|dll|bat|cmd|ps1|vbs|vbe|js|jse|scr|msi|apk|elf|sh|bin|hta|jar)\b",
    re.IGNORECASE,
)

# File hashes: SHA-256 (64 hex), SHA-1 (40 hex), MD5 (32 hex)
SHA256_RE = re.compile(r"\b[a-fA-F0-9]{64}\b")
SHA1_RE = re.compile(r"\b[a-fA-F0-9]{40}\b")
MD5_RE = re.compile(r"\b[a-fA-F0-9]{32}\b")

# CVE identifiers (e.g., CVE-2024-3094, CVE-2021-44228)
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)

# Domains (excluding executable extensions and pure numeric quads)
EXECUTABLE_EXTS = {
    "exe",
    "dll",
    "bat",
    "cmd",
    "ps1",
    "vbs",
    "vbe",
    "js",
    "jse",
    "scr",
    "msi",
    "apk",
    "elf",
    "sh",
    "bin",
    "hta",
    "jar",
}

DOMAIN_RE = re.compile(
    r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+(?:[a-zA-Z]{2,15})\b"
)

# ---------------------------------------------------------------------------
# Custom spaCy EntityRuler Patterns
# ---------------------------------------------------------------------------
ENTITY_PATTERNS: list[dict[str, Any]] = [
    # Threat Actors
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "apt-28"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "apt28"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "fancy"}, {"LOWER": "bear"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "lazarus"}, {"LOWER": "group"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "lazarus"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "anonymous"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "apt-29"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "cozy"}, {"LOWER": "bear"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "sandworm"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "fin7"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "lockbit"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "conti"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "revil"}]},
    {"label": "THREAT_ACTOR", "pattern": [{"LOWER": "darkside"}]},
    # Malware Types / Families
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "ransomware"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "malware"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "trojan"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "worm"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "spyware"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "keylogger"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "rootkit"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "botnet"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "backdoor"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "dropper"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "wiper"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "infostealer"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "cobalt"}, {"LOWER": "strike"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "emotet"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "wannacry"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "mimikatz"}]},
    {"label": "MALWARE_TYPE", "pattern": [{"LOWER": "mirai"}]},
    # Target Assets
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "corporate"}, {"LOWER": "accounts"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "public"}, {"LOWER": "website"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "network"}, {"LOWER": "device"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "phishing"}, {"LOWER": "service"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "email"}, {"LOWER": "attachment"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "email"}, {"LOWER": "server"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "active"}, {"LOWER": "directory"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "domain"}, {"LOWER": "controller"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "database"}, {"LOWER": "server"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "web"}, {"LOWER": "application"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "vpn"}, {"LOWER": "gateway"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "workstation"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "endpoint"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "firewall"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "companyx"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "companyy"}]},
    {"label": "TARGET_ASSET", "pattern": [{"LOWER": "website"}]},
    # Attack Techniques
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "phishing"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "spear-phishing"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "ddos"}]},
    {
        "label": "ATTACK_TECHNIQUE",
        "pattern": [
            {"LOWER": "distributed"},
            {"LOWER": "denial"},
            {"LOWER": "of"},
            {"LOWER": "service"},
        ],
    },
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "credential"}, {"LOWER": "harvesting"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "brute"}, {"LOWER": "force"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "sql"}, {"LOWER": "injection"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "lateral"}, {"LOWER": "movement"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "zero-day"}]},
    {"label": "ATTACK_TECHNIQUE", "pattern": [{"LOWER": "network"}, {"LOWER": "vulnerability"}]},
]

CYBER_ENTITY_LABELS = {
    "THREAT_ACTOR",
    "MALWARE_TYPE",
    "TARGET_ASSET",
    "ATTACK_TECHNIQUE",
    "ORG",
    "GPE",
    "LOC",
}

TAG_COLORS: dict[str, tuple[str, str]] = {
    "IPV4": ("#1d4ed8", "#dbeafe"),
    "URL": ("#7c3aed", "#ede9fe"),
    "DOMAIN": ("#0369a1", "#e0f2fe"),
    "HASH": ("#b45309", "#fef3c7"),
    "EXECUTABLE": ("#be123c", "#ffe4e6"),
    "CVE": ("#b91c1c", "#fee2e2"),
    "THREAT_ACTOR": ("#991b1b", "#fecaca"),
    "MALWARE_TYPE": ("#9d174d", "#fce7f3"),
    "TARGET_ASSET": ("#047857", "#d1fae5"),
    "ATTACK_TECHNIQUE": ("#4338ca", "#e0e7ff"),
    "ORG": ("#0f766e", "#ccfbf1"),
    "GPE": ("#4d7c0f", "#ecfccb"),
    "LOC": ("#4d7c0f", "#ecfccb"),
}

# Domain-aware keyword scoring for hybrid tactical CTI assessment
CATEGORY_SIGNALS: dict[str, list[str]] = {
    "Phishing": [
        "phishing",
        "spear-phishing",
        "credential",
        "login",
        "email",
        "malicious link",
        "corporate accounts",
        "scam",
        "spoof",
        "invoice",
        "office365",
    ],
    "Malware": [
        "malware",
        "trojan",
        "attachment",
        "dropper",
        "backdoor",
        "keylogger",
        "spyware",
        "botnet",
        ".exe",
        ".dll",
        ".ps1",
        "payload",
    ],
    "Ransomware": [
        "ransomware",
        "encrypt",
        "ransom",
        "lockbit",
        "conti",
        "wannacry",
        "shadow copy",
        "lateral movement",
        "vulnerability",
        "cve-",
        "smb",
    ],
    "DDoS": [
        "ddos",
        "denial of service",
        "distributed denial",
        "flood",
        "syn flood",
        "udp flood",
        "amplification",
        "botnet",
        "public website",
        "traffic spike",
        "bandwidth",
    ],
}

RECOMMENDED_DEFENSE_MAP: dict[str, str] = {
    "Phishing": "Monitor for Phishing",
    "Malware": "Quarantine",
    "Ransomware": "Patch Vulnerability",
    "DDoS": "Increase Web Security",
}


@dataclass
class ExtractedIOCs:
    """Structured container for regex-extracted cybersecurity IOCs."""

    ipv4: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    hashes: list[dict[str, str]] = field(default_factory=list)
    executables: list[str] = field(default_factory=list)
    cves: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipv4": self.ipv4,
            "urls": self.urls,
            "domains": self.domains,
            "hashes": self.hashes,
            "executables": self.executables,
            "cves": self.cves,
        }

    def total_count(self) -> int:
        return (
            len(self.ipv4)
            + len(self.urls)
            + len(self.domains)
            + len(self.hashes)
            + len(self.executables)
            + len(self.cves)
        )


def build_cti_nlp_pipeline() -> Any:
    """Load spaCy English model (or blank fallback) and attach custom CTI EntityRuler."""
    if not SPACY_AVAILABLE or spacy is None:
        return None

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")

    if "entity_ruler" in nlp.pipe_names:
        ruler = nlp.get_pipe("entity_ruler")
    elif "ner" in nlp.pipe_names:
        ruler = nlp.add_pipe("entity_ruler", before="ner")
    else:
        ruler = nlp.add_pipe("entity_ruler")

    ruler.add_patterns(ENTITY_PATTERNS)
    return nlp


_NLP_PIPELINE: Any = None
_NLP_INITIALIZED = False


def get_nlp_pipeline() -> Any:
    """Return singleton spaCy CTI pipeline, or None if spaCy runtime DLLs are unavailable."""
    global _NLP_PIPELINE, _NLP_INITIALIZED
    if not _NLP_INITIALIZED:
        _NLP_INITIALIZED = True
        try:
            _NLP_PIPELINE = build_cti_nlp_pipeline()
        except (ImportError, OSError):
            _NLP_PIPELINE = None
    return _NLP_PIPELINE


def _compile_fallback_entity_rules() -> list[tuple[str, re.Pattern[str]]]:
    """Derive case-insensitive regex matchers directly from ENTITY_PATTERNS."""
    rules: list[tuple[str, re.Pattern[str]]] = []
    # Match longer multi-token phrases before single-token patterns
    sorted_patterns = sorted(ENTITY_PATTERNS, key=lambda p: -len(p["pattern"]))
    for entry in sorted_patterns:
        tokens = [re.escape(tok["LOWER"]) for tok in entry["pattern"] if "LOWER" in tok]
        if not tokens:
            continue
        phrase_re = re.compile(r"\b" + r"\s+".join(tokens) + r"\b", re.IGNORECASE)
        rules.append((entry["label"], phrase_re))
    return rules


_FALLBACK_ENTITY_RULES = _compile_fallback_entity_rules()


def _fallback_extract_entities(text: str) -> list[dict[str, Any]]:
    """Pure-Python EntityRuler fallback when spaCy binary extensions cannot load."""
    raw_matches: list[tuple[int, int, str, str]] = []
    for label, pattern in _FALLBACK_ENTITY_RULES:
        for m in pattern.finditer(text):
            raw_matches.append((m.start(), m.end(), label, m.group(0)))

    raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    entities: list[dict[str, Any]] = []
    last_end = 0
    for start, end, label, matched_text in raw_matches:
        if start >= last_end:
            entities.append(
                {
                    "text": matched_text,
                    "label": label,
                    "start": start,
                    "end": end,
                }
            )
            last_end = end
    return entities


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.strip()
        if key and key not in seen:
            seen.add(key)
            result.append(key)
    return result


def extract_iocs(text: str) -> ExtractedIOCs:
    """Extract cybersecurity IOCs while preserving special characters (., :, /, -)."""
    if not text:
        return ExtractedIOCs()

    # 1. URLs first (so embedded domains can still be deduplicated cleanly)
    urls = _dedupe_preserve_order([m.group(0).rstrip(".,;)") for m in URL_RE.finditer(text)])

    # 2. IPv4 (strict valid IPv4 first; also capture dotted-quad synthetic dataset IPs if present)
    strict_ips = [m.group(0) for m in IPV4_STRICT_RE.finditer(text)]
    candidate_ips = [m.group(0) for m in IPV4_CANDIDATE_RE.finditer(text)]
    ipv4 = _dedupe_preserve_order(strict_ips + candidate_ips)

    # 3. Executables / payload files
    executables = _dedupe_preserve_order([m.group(0) for m in EXECUTABLE_RE.finditer(text)])

    # 4. Hashes (check SHA-256 -> SHA-1 -> MD5 to avoid substring overlaps)
    hashes: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    for algo, pattern in (("SHA-256", SHA256_RE), ("SHA-1", SHA1_RE), ("MD5", MD5_RE)):
        for m in pattern.finditer(text):
            val = m.group(0).lower()
            if val not in seen_hashes and not any(val in existing for existing in seen_hashes):
                seen_hashes.add(val)
                hashes.append({"algorithm": algo, "value": val})

    # 5. CVEs
    cves = _dedupe_preserve_order([m.group(0).upper() for m in CVE_RE.finditer(text)])

    # 6. Domains (exclude executables and exact URL host duplicates only if already covered, or keep domain)
    exec_lower = {e.lower() for e in executables}
    domains_raw: list[str] = []
    for m in DOMAIN_RE.finditer(text):
        dom = m.group(0).rstrip(".")
        ext = dom.rsplit(".", 1)[-1].lower()
        if dom.lower() in exec_lower or ext in EXECUTABLE_EXTS:
            continue
        domains_raw.append(dom)
    domains = _dedupe_preserve_order(domains_raw)

    return ExtractedIOCs(
        ipv4=ipv4,
        urls=urls,
        domains=domains,
        hashes=hashes,
        executables=executables,
        cves=cves,
    )


def extract_entities(text: str) -> list[dict[str, Any]]:
    """Run spaCy + custom cybersecurity EntityRuler (or pure-Python fallback) on raw CTI text."""
    if not text or not text.strip():
        return []

    nlp = get_nlp_pipeline()
    if nlp is None:
        return _fallback_extract_entities(text)

    doc = nlp(text)
    entities: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for ent in doc.ents:
        if ent.label_ in CYBER_ENTITY_LABELS:
            key = (ent.start_char, ent.end_char, ent.label_)
            if key not in seen:
                seen.add(key)
                entities.append(
                    {
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                    }
                )
    return entities


def _collect_highlight_spans(
    text: str,
    entities: list[dict[str, Any]],
) -> list[tuple[int, int, str]]:
    """Collect non-overlapping character spans for IOCs and NER entities."""
    raw_spans: list[tuple[int, int, str, int]] = []

    regex_specs = [
        (URL_RE, "URL", 10),
        (CVE_RE, "CVE", 9),
        (SHA256_RE, "HASH", 8),
        (SHA1_RE, "HASH", 8),
        (MD5_RE, "HASH", 8),
        (EXECUTABLE_RE, "EXECUTABLE", 7),
        (IPV4_CANDIDATE_RE, "IPV4", 6),
        (DOMAIN_RE, "DOMAIN", 5),
    ]
    for pattern, label, priority in regex_specs:
        for m in pattern.finditer(text):
            val = m.group(0)
            if label == "DOMAIN" and val.rsplit(".", 1)[-1].lower() in EXECUTABLE_EXTS:
                continue
            raw_spans.append((m.start(), m.end(), label, priority))

    for ent in entities:
        raw_spans.append((ent["start"], ent["end"], ent["label"], 4))

    # Sort by start offset, then higher priority, then longer span
    raw_spans.sort(key=lambda s: (s[0], -s[3], -(s[1] - s[0])))

    chosen: list[tuple[int, int, str]] = []
    last_end = 0
    for start, end, label, _ in raw_spans:
        if start >= last_end and end > start:
            chosen.append((start, end, label))
            last_end = end
    return chosen


def render_highlighted_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render XSS-safe HTML with inline color-coded IOC and NER badges."""
    if not text:
        return ""
    spans = _collect_highlight_spans(text, entities)
    parts: list[str] = []
    cursor = 0
    for start, end, label in spans:
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        fg, bg = TAG_COLORS.get(label, ("#1f2937", "#e5e7eb"))
        token_html = html.escape(text[start:end])
        label_html = html.escape(label)
        parts.append(
            f'<span style="background-color:{bg};color:{fg};padding:2px 6px;'
            f'border-radius:4px;font-weight:600;border:1px solid {fg}33;'
            f'margin:0 1px;display:inline-block;">{token_html} '
            f'<sup style="font-size:0.65em;opacity:0.85;">{label_html}</sup></span>'
        )
        cursor = end
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return (
        '<div style="line-height:1.85;font-size:0.98rem;padding:12px 14px;'
        'border-radius:8px;border:1px solid #33415533;background:#0f172a0d;">'
        + "".join(parts)
        + "</div>"
    )


def compute_domain_cti_signal(
    text: str,
    iocs: ExtractedIOCs,
    entities: list[dict[str, Any]],
    attack_vector: str,
) -> dict[str, Any]:
    """Compute domain-aware heuristic CTI category scores from IOCs, NER, and keywords."""
    lower = text.lower()
    scores: dict[str, float] = {cat: 0.0 for cat in CATEGORY_SIGNALS}

    for cat, cues in CATEGORY_SIGNALS.items():
        for cue in cues:
            if cue in lower:
                scores[cat] += 1.5

    # Vector & IOC structural cues
    if attack_vector == "Email":
        scores["Phishing"] += 1.0
        scores["Malware"] += 0.6
    elif attack_vector == "Web":
        scores["DDoS"] += 0.8
        scores["Phishing"] += 0.6
    elif attack_vector == "Network":
        scores["Ransomware"] += 0.8
        scores["DDoS"] += 0.7

    if iocs.executables or iocs.hashes:
        scores["Malware"] += 1.8
        scores["Ransomware"] += 1.0
    if iocs.cves:
        scores["Ransomware"] += 1.5
        scores["Malware"] += 0.8
    if iocs.urls:
        scores["Phishing"] += 1.2
    if iocs.ipv4 and ("flood" in lower or "ddos" in lower or "denial" in lower):
        scores["DDoS"] += 1.5

    for ent in entities:
        if ent["label"] == "MALWARE_TYPE":
            if ent["text"].lower() == "ransomware":
                scores["Ransomware"] += 2.0
            else:
                scores["Malware"] += 1.5
        elif ent["label"] == "ATTACK_TECHNIQUE":
            txt = ent["text"].lower()
            if "phish" in txt:
                scores["Phishing"] += 2.0
            elif "ddos" in txt or "denial" in txt:
                scores["DDoS"] += 2.0

    total = sum(scores.values())
    if total <= 0:
        probs = {cat: 0.25 for cat in CATEGORY_SIGNALS}
    else:
        probs = {cat: round(val / total, 4) for cat, val in scores.items()}

    top_category = max(probs, key=lambda k: probs[k])
    return {
        "top_category": top_category,
        "recommended_defense": RECOMMENDED_DEFENSE_MAP[top_category],
        "signal_probabilities": probs,
        "confidence": probs[top_category],
    }


def analyze_cti_text(text: str, attack_vector: str = "Email") -> dict[str, Any]:
    """Run full regex IOC extraction, spaCy NER, HTML highlighting, and domain signal analysis."""
    iocs = extract_iocs(text)
    entities = extract_entities(text)
    highlighted_html = render_highlighted_html(text, entities)
    domain_signal = compute_domain_cti_signal(text, iocs, entities, attack_vector)
    keywords_found = sorted(
        {
            cue
            for cues in CATEGORY_SIGNALS.values()
            for cue in cues
            if cue in (text or "").lower()
        }
    )
    return {
        "iocs": iocs,
        "entities": entities,
        "highlighted_html": highlighted_html,
        "domain_signal": domain_signal,
        "keywords_found": keywords_found,
        "word_count": len((text or "").split()),
    }


def _stix_id(stix_type: str) -> str:
    return f"{stix_type}--{uuid.uuid4()}"


def generate_stix_bundle(
    raw_text: str,
    predicted_category: str,
    confidence: float,
    defense_mechanism: str,
    attack_vector: str,
    threat_actor: str,
    geo_location: str,
    severity_score: int,
    iocs: ExtractedIOCs,
    entities: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a standardized STIX 2.1 JSON threat intelligence bundle."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    objects: list[dict[str, Any]] = []

    identity_id = _stix_id("identity")
    objects.append(
        {
            "type": "identity",
            "spec_version": "2.1",
            "id": identity_id,
            "created": now,
            "modified": now,
            "name": "SOC NLP-CTI Extraction & Prediction Engine",
            "identity_class": "system",
        }
    )

    attack_pattern_id = _stix_id("attack-pattern")
    objects.append(
        {
            "type": "attack-pattern",
            "spec_version": "2.1",
            "id": attack_pattern_id,
            "created": now,
            "modified": now,
            "created_by_ref": identity_id,
            "name": f"{predicted_category} via {attack_vector}",
            "description": raw_text.strip(),
            "labels": [predicted_category.lower(), attack_vector.lower(), geo_location.lower()],
            "x_severity_score": int(severity_score),
            "x_model_confidence": round(float(confidence), 4),
        }
    )

    # Threat Actor SDO (prefer explicit selection or detected THREAT_ACTOR entity)
    detected_actors = [e["text"] for e in entities if e["label"] == "THREAT_ACTOR"]
    actor_name = threat_actor if threat_actor and threat_actor != "Unknown" else (
        detected_actors[0] if detected_actors else "Unknown Threat Actor"
    )
    actor_id = _stix_id("threat-actor")
    objects.append(
        {
            "type": "threat-actor",
            "spec_version": "2.1",
            "id": actor_id,
            "created": now,
            "modified": now,
            "created_by_ref": identity_id,
            "name": actor_name,
            "threat_actor_types": ["nation-state" if "APT" in actor_name or "Lazarus" in actor_name else "unknown"],
            "description": f"Attributed or suspected threat actor targeting {geo_location}.",
        }
    )
    objects.append(
        {
            "type": "relationship",
            "spec_version": "2.1",
            "id": _stix_id("relationship"),
            "created": now,
            "modified": now,
            "relationship_type": "uses",
            "source_ref": actor_id,
            "target_ref": attack_pattern_id,
        }
    )

    # Malware SDO if Malware/Ransomware or executable/malware entity present
    malware_entities = [e["text"] for e in entities if e["label"] == "MALWARE_TYPE"]
    if predicted_category in {"Malware", "Ransomware"} or iocs.executables or malware_entities:
        malware_id = _stix_id("malware")
        malware_label = (
            malware_entities[0]
            if malware_entities
            else ("ransomware" if predicted_category == "Ransomware" else "trojan")
        )
        objects.append(
            {
                "type": "malware",
                "spec_version": "2.1",
                "id": malware_id,
                "created": now,
                "modified": now,
                "created_by_ref": identity_id,
                "name": f"{predicted_category} Payload ({malware_label})",
                "malware_types": [malware_label.lower()],
                "is_family": True,
            }
        )
        objects.append(
            {
                "type": "relationship",
                "spec_version": "2.1",
                "id": _stix_id("relationship"),
                "created": now,
                "modified": now,
                "relationship_type": "uses",
                "source_ref": actor_id,
                "target_ref": malware_id,
            }
        )

    # Indicator SDOs for extracted IOCs
    indicator_specs: list[tuple[str, str, str]] = []
    for ip in iocs.ipv4:
        indicator_specs.append((f"Malicious IPv4: {ip}", f"[ipv4-addr:value = '{ip}']", "malicious-activity"))
    for url in iocs.urls:
        indicator_specs.append((f"Malicious URL: {url}", f"[url:value = '{url}']", "malicious-activity"))
    for dom in iocs.domains:
        indicator_specs.append((f"Malicious Domain: {dom}", f"[domain-name:value = '{dom}']", "malicious-activity"))
    for exe in iocs.executables:
        indicator_specs.append((f"Malicious File: {exe}", f"[file:name = '{exe}']", "malicious-activity"))
    for h in iocs.hashes:
        algo = h["algorithm"]
        val = h["value"]
        stix_algo = "'SHA-256'" if algo == "SHA-256" else ("'SHA-1'" if algo == "SHA-1" else "MD5")
        indicator_specs.append(
            (f"Malicious {algo} Hash: {val}", f"[file:hashes.{stix_algo} = '{val}']", "malicious-activity")
        )

    for name, pattern, ind_type in indicator_specs:
        ind_id = _stix_id("indicator")
        objects.append(
            {
                "type": "indicator",
                "spec_version": "2.1",
                "id": ind_id,
                "created": now,
                "modified": now,
                "created_by_ref": identity_id,
                "name": name,
                "pattern": pattern,
                "pattern_type": "stix",
                "pattern_version": "2.1",
                "valid_from": now,
                "indicator_types": [ind_type],
            }
        )
        objects.append(
            {
                "type": "relationship",
                "spec_version": "2.1",
                "id": _stix_id("relationship"),
                "created": now,
                "modified": now,
                "relationship_type": "indicates",
                "source_ref": ind_id,
                "target_ref": attack_pattern_id,
            }
        )

    # Vulnerability SDOs for CVEs
    for cve in iocs.cves:
        vuln_id = _stix_id("vulnerability")
        objects.append(
            {
                "type": "vulnerability",
                "spec_version": "2.1",
                "id": vuln_id,
                "created": now,
                "modified": now,
                "created_by_ref": identity_id,
                "name": cve,
                "external_references": [{"source_name": "cve", "external_id": cve}],
            }
        )
        objects.append(
            {
                "type": "relationship",
                "spec_version": "2.1",
                "id": _stix_id("relationship"),
                "created": now,
                "modified": now,
                "relationship_type": "targets",
                "source_ref": attack_pattern_id,
                "target_ref": vuln_id,
            }
        )

    # Course of Action SDO for Suggested Defense Mechanism
    coa_id = _stix_id("course-of-action")
    objects.append(
        {
            "type": "course-of-action",
            "spec_version": "2.1",
            "id": coa_id,
            "created": now,
            "modified": now,
            "created_by_ref": identity_id,
            "name": defense_mechanism,
            "description": f"Recommended SOC mitigation for {predicted_category} ({attack_vector}): {defense_mechanism}.",
        }
    )
    objects.append(
        {
            "type": "relationship",
            "spec_version": "2.1",
            "id": _stix_id("relationship"),
            "created": now,
            "modified": now,
            "relationship_type": "mitigates",
            "source_ref": coa_id,
            "target_ref": attack_pattern_id,
        }
    )

    return {
        "type": "bundle",
        "id": _stix_id("bundle"),
        "objects": objects,
    }


def stix_bundle_to_json(bundle: dict[str, Any]) -> str:
    """Serialize STIX 2.1 bundle to pretty-printed JSON."""
    return json.dumps(bundle, indent=2)
