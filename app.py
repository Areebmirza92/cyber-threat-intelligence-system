"""Streamlit Interactive Dashboard for NLP-Driven Cyber Threat Intelligence (CTI)."""

from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import ast

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nlp_extractor import TAG_COLORS, analyze_cti_text, generate_stix_bundle, stix_bundle_to_json

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Cybersecurity_Dataset (1).csv"
MODEL_PATH = BASE_DIR / "cti_model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

SAMPLE_THREATS: dict[str, dict[str, Any]] = {
    "Custom Input": {
        "text": "",
        "vector": "Email",
        "actor": "Unknown",
        "geo": "USA",
        "severity": 4,
        "sentiment": 0.85,
    },
    "APT-28 Spear-Phishing Credential Harvest": {
        "text": (
            "APT-28 launched a spear-phishing email with malicious link "
            "https://login-corp-verify.malicious.com:8443/auth/reset targeting corporate accounts "
            "at CompanyX from C2 server 192.168.1.1 with dropper invoice_update.exe."
        ),
        "vector": "Email",
        "actor": "APT-28",
        "geo": "USA",
        "severity": 4,
        "sentiment": 0.88,
    },
    "Lazarus Ransomware Lateral Movement + CVE": {
        "text": (
            "Lazarus Group deployed ransomware through network vulnerability CVE-2024-3094 "
            "on an internal network device at 10.0.0.2 dropping payload infected.exe "
            "(SHA-256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855)."
        ),
        "vector": "Network",
        "actor": "Lazarus Group",
        "geo": "Germany",
        "severity": 5,
        "sentiment": 0.94,
    },
    "Anonymous Volumetric DDoS on Public Website": {
        "text": (
            "Anonymous coordinated a distributed denial of service (DDoS) botnet flood "
            "against public website portal.company-target.org from edge nodes 198.51.100.42 "
            "and 203.0.113.17 causing severe HTTP traffic saturation."
        ),
        "vector": "Web",
        "actor": "Anonymous",
        "geo": "Global",
        "severity": 5,
        "sentiment": 0.91,
    },
    "Trojan Malware Email Attachment Drop": {
        "text": (
            "Malware detected in email attachment spam.exe communicating with trojan.com "
            "and C2 172.16.254.3 (MD5: 44d88612fea8a8f36de82e1278abb02f) attempting "
            "backdoor persistence on corporate workstation."
        ),
        "vector": "Email",
        "actor": "Unknown",
        "geo": "Russia",
        "severity": 3,
        "sentiment": 0.79,
    },
}

DEFENSE_PLAYBOOK: dict[str, list[str]] = {
    "Monitor for Phishing": [
        "Block sender domain/URLs at Secure Email Gateway (SEG) and web proxy.",
        "Revoke active session tokens and enforce MFA reset for targeted corporate accounts.",
        "Hunt mailbox logs for similar subject lines, reply-to headers, and link clicks.",
    ],
    "Quarantine": [
        "Isolate affected endpoints in EDR/XDR immediately to halt lateral spread.",
        "Quarantine malicious binaries/hashes across endpoint protection and mail relays.",
        "Acquire volatile memory and forensic triage artifacts before remediation.",
    ],
    "Patch Vulnerability": [
        "Apply vendor security patches or emergency mitigations for exploited CVEs.",
        "Restrict exposed administrative ports (SMB/RDP/SSH) via network segmentation.",
        "Audit privileged service accounts and verify immutable offline backups.",
    ],
    "Increase Web Security": [
        "Enable WAF rate-limiting, geo/ASN throttling, and DDoS scrubbing rules.",
        "Validate upstream CDN caching and block abusive source IP prefixes at perimeter.",
        "Monitor origin server CPU, connection pools, and synthetic availability probes.",
    ],
}

st.set_page_config(
    page_title="NLP-CTI Threat Intelligence & Prediction System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .cti-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.14), rgba(15, 118, 110, 0.12));
        border: 1px solid rgba(59, 130, 246, 0.28);
        margin-bottom: 1.1rem;
    }
    .cti-hero-title {
        font-size: clamp(1.35rem, 2.2vw, 1.85rem);
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }
    .cti-hero-sub {
        font-size: 0.95rem;
        opacity: 0.86;
        margin: 0 0 0.7rem 0;
    }
    .cti-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .cti-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.12);
        border: 1px solid rgba(37, 99, 235, 0.28);
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 0.85rem;
        margin: 0.75rem 0 1.1rem 0;
    }
    .kpi-card {
        padding: 0.95rem 1.05rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid var(--accent, #2563eb);
        background: rgba(148, 163, 184, 0.06);
        min-width: 0;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        opacity: 0.78;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: clamp(1.08rem, 1.45vw, 1.4rem);
        font-weight: 700;
        line-height: 1.25;
        overflow-wrap: break-word;
        word-break: break-word;
        margin-bottom: 0.45rem;
    }
    .kpi-delta {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
        color: #059669;
    }
    .kpi-delta-neutral {
        background: rgba(59, 130, 246, 0.13);
        color: #2563eb;
    }
    .kpi-delta-warn {
        background: rgba(245, 158, 11, 0.15);
        color: #b45309;
    }
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.65rem;
    }
    .legend-chip {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _safe_parse_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if pd.isna(val):
        return []
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
        return [str(parsed).strip()]
    except (ValueError, SyntaxError):
        return [s.strip(" []'\"") for s in str(val).split(",") if s.strip(" []'\"")]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df["parsed_iocs"] = df["IOCs (Indicators of Compromise)"].apply(_safe_parse_list)
    df["parsed_keywords"] = df["Keyword Extraction"].apply(_safe_parse_list)
    df["parsed_ner"] = df["Named Entities (NER)"].apply(_safe_parse_list)
    return df


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def render_kpi_grid(cards: list[dict[str, str]]) -> None:
    """Render responsive, non-truncating KPI cards using CSS Grid."""
    items_html: list[str] = []
    for card in cards:
        accent = html.escape(card.get("accent", "#2563eb"))
        label = html.escape(card["label"])
        value = html.escape(card["value"])
        delta = html.escape(card.get("delta", ""))
        tone = card.get("tone", "green")
        delta_cls = "kpi-delta"
        if tone == "neutral":
            delta_cls = "kpi-delta kpi-delta-neutral"
        elif tone == "warn":
            delta_cls = "kpi-delta kpi-delta-warn"
        delta_html = f'<span class="{delta_cls}">{delta}</span>' if delta else ""
        items_html.append(
            f'<div class="kpi-card" style="--accent:{accent};">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'{delta_html}'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 360, legend_bottom: bool = False) -> go.Figure:
    """Apply consistent transparent theme, automargins, and non-overlapping legend placement."""
    layout_kwargs: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": dict(t=28, b=88 if legend_bottom else 40, l=16, r=20),
        "font": dict(size=12),
    }
    if legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.26,
            xanchor="center",
            x=0.5,
            title_text="",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def render_sidebar(df: pd.DataFrame, metrics: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.title("🛡️ CTI SOC Console")
        st.caption("NLP-Driven Threat Extraction, Classification & STIX 2.1 Reporting")
        st.divider()

        st.subheader("System Status")
        st.markdown(f"- **Dataset:** `{DATASET_PATH.name}` ({len(df):,} rows)")
        if MODEL_PATH.exists() and metrics:
            st.markdown(f"- **Threat Model:** `{metrics.get('best_threat_model', 'N/A')}`")
            st.markdown(f"- **Defense Model:** `{metrics.get('best_defense_model', 'N/A')}`")
            st.markdown(f"- **Trained:** `{metrics.get('trained_at', 'N/A')}`")
        else:
            st.warning("Model artifacts not found. Run `python train_model.py` first.")

        st.divider()
        st.subheader("CTI Pipeline Stack")
        st.markdown(
            "1. **Hybrid NLP + Metadata:** IOC-preserving `TfidfVectorizer` + `OneHotEncoder` + `StandardScaler`\n"
            "2. **Regex IOC Engine:** IPv4, URLs, Domains, MD5/SHA-1/SHA-256, Executables, CVEs\n"
            "3. **spaCy EntityRuler:** Threat Actors, Malware Types, Target Assets, Attack Techniques\n"
            "4. **STIX 2.1 Bundle:** Standardized SDO/SRO JSON Export"
        )


def render_tab_live_analyzer(bundle: dict[str, Any] | None) -> None:
    st.subheader("Live Threat Analyzer & IOC Extractor")
    st.caption(
        "Paste raw SOC alerts, threat advisories, or incident logs to extract preserved IOCs, "
        "tag cybersecurity entities, predict Threat Category & Defense Mechanism, and export STIX 2.1 JSON."
    )

    if bundle is None:
        st.error(
            "Trained model file `cti_model.joblib` was not found. "
            "Please run `python train_model.py` in the project directory and refresh."
        )
        return

    with st.container(border=True):
        preset_name = st.selectbox(
            "Load Sample Threat Scenario (or choose Custom Input):",
            list(SAMPLE_THREATS.keys()),
        )
        preset = SAMPLE_THREATS[preset_name]

        col_left, col_right = st.columns([2.1, 1.1], gap="large")
        with col_left:
            raw_text = st.text_area(
                "Raw Threat Description / SOC Log",
                value=preset["text"],
                height=210,
                placeholder=(
                    "Example: APT-28 phishing email with malicious link https://evil.com/login "
                    "from 192.168.1.10 delivering payload.exe exploiting CVE-2024-3094..."
                ),
            )
        with col_right:
            meta_cats = bundle.get("metadata_categories", {})
            vector_opts = meta_cats.get("Attack Vector", ["Email", "Web", "Network"])
            actor_opts = meta_cats.get("Threat Actor", ["APT-28", "Lazarus Group", "Anonymous", "Unknown"])
            geo_opts = meta_cats.get("Geographical Location", ["Global", "Germany", "USA", "Russia", "North Korea"])

            attack_vector = st.selectbox(
                "Attack Vector",
                vector_opts,
                index=vector_opts.index(preset["vector"]) if preset["vector"] in vector_opts else 0,
            )
            threat_actor = st.selectbox(
                "Suspected Threat Actor",
                actor_opts,
                index=actor_opts.index(preset["actor"]) if preset["actor"] in actor_opts else 0,
            )
            geo_location = st.selectbox(
                "Geographical Location",
                geo_opts,
                index=geo_opts.index(preset["geo"]) if preset["geo"] in geo_opts else 0,
            )
            sev_col, sent_col = st.columns(2)
            with sev_col:
                severity_score = st.slider(
                    "Severity (1–5)", min_value=1, max_value=5, value=int(preset["severity"])
                )
            with sent_col:
                sentiment_score = st.slider(
                    "Sentiment",
                    min_value=0.50,
                    max_value=1.00,
                    value=float(preset["sentiment"]),
                    step=0.01,
                )

        analyze_clicked = st.button("Analyze Threat Intelligence", type="primary", use_container_width=True)

    if not raw_text.strip():
        st.info("Select a sample threat scenario above or paste a threat log to run live NLP extraction & prediction.")
        return

    if analyze_clicked or raw_text.strip():
        nlp_result = analyze_cti_text(raw_text, attack_vector=attack_vector)
        iocs = nlp_result["iocs"]
        entities = nlp_result["entities"]
        domain_signal = nlp_result["domain_signal"]

        combined_text = f"{raw_text.strip()} {' '.join(nlp_result['keywords_found'])}".strip()
        input_df = pd.DataFrame(
            [
                {
                    "combined_text": combined_text,
                    "Attack Vector": attack_vector,
                    "Threat Actor": threat_actor,
                    "Geographical Location": geo_location,
                    "Severity Score": severity_score,
                    "Sentiment in Forums": sentiment_score,
                    "Word Count": max(1, nlp_result["word_count"]),
                }
            ]
        )

        threat_model = bundle["threat_model"]
        threat_le = bundle["threat_label_encoder"]
        threat_probs = threat_model.predict_proba(input_df)[0]
        threat_classes = [str(c) for c in threat_le.classes_]
        threat_prob_map = {cls: float(p) for cls, p in zip(threat_classes, threat_probs)}
        ml_threat_pred = max(threat_prob_map, key=lambda k: threat_prob_map[k])
        ml_threat_conf = threat_prob_map[ml_threat_pred]

        defense_model = bundle["defense_model"]
        defense_le = bundle["defense_label_encoder"]
        defense_probs = defense_model.predict_proba(input_df)[0]
        defense_classes = [str(c) for c in defense_le.classes_]
        defense_prob_map = {cls: float(p) for cls, p in zip(defense_classes, defense_probs)}
        ml_defense_pred = max(defense_prob_map, key=lambda k: defense_prob_map[k])
        ml_defense_conf = defense_prob_map[ml_defense_pred]

        # Responsive non-truncating KPI grid
        render_kpi_grid(
            [
                {
                    "label": "ML Threat Category",
                    "value": ml_threat_pred,
                    "delta": f"{ml_threat_conf:.1%} ML confidence",
                    "accent": "#2563eb",
                    "tone": "neutral",
                },
                {
                    "label": "ML Suggested Defense",
                    "value": ml_defense_pred,
                    "delta": f"{ml_defense_conf:.1%} ML confidence",
                    "accent": "#0284c7",
                    "tone": "neutral",
                },
                {
                    "label": "Hybrid CTI Domain Signal",
                    "value": domain_signal["top_category"],
                    "delta": f"{domain_signal['confidence']:.1%} IOC/NLP cue",
                    "accent": "#059669",
                    "tone": "green",
                },
                {
                    "label": "Extracted Artifacts",
                    "value": f"{iocs.total_count()} IOCs · {len(entities)} NER",
                    "delta": f"Severity {severity_score}/5 · {attack_vector}",
                    "accent": "#d97706",
                    "tone": "warn",
                },
            ]
        )

        # Charts side-by-side with explicit Streamlit headings (zero title/legend overlap)
        prob_col1, prob_col2 = st.columns(2, gap="medium")
        with prob_col1:
            with st.container(border=True):
                st.markdown("**Threat Category Probability vs. Domain Signal**")
                prob_df = pd.DataFrame(
                    {
                        "Threat Category": list(threat_prob_map.keys()),
                        "ML Pipeline Probability": list(threat_prob_map.values()),
                        "Domain IOC/NLP Signal": [
                            domain_signal["signal_probabilities"].get(c, 0.0)
                            for c in threat_prob_map.keys()
                        ],
                    }
                )
                fig_probs = go.Figure(
                    data=[
                        go.Bar(
                            name="Trained ML Pipeline",
                            x=prob_df["Threat Category"],
                            y=prob_df["ML Pipeline Probability"],
                            text=[f"{v:.0%}" for v in prob_df["ML Pipeline Probability"]],
                            textposition="outside",
                            marker_color="#2563eb",
                        ),
                        go.Bar(
                            name="Domain-Aware IOC/NLP Signal",
                            x=prob_df["Threat Category"],
                            y=prob_df["Domain IOC/NLP Signal"],
                            text=[f"{v:.0%}" for v in prob_df["Domain IOC/NLP Signal"]],
                            textposition="outside",
                            marker_color="#059669",
                        ),
                    ]
                )
                fig_probs.update_layout(barmode="group", yaxis_tickformat=".0%", yaxis_range=[0, 1.12])
                style_plotly(fig_probs, height=350, legend_bottom=True)
                st.plotly_chart(fig_probs, use_container_width=True)

        with prob_col2:
            with st.container(border=True):
                st.markdown("**Recommended Defense Mechanism Scores**")
                def_df = pd.DataFrame(
                    {
                        "Defense Mechanism": list(defense_prob_map.keys()),
                        "Probability": list(defense_prob_map.values()),
                    }
                ).sort_values("Probability", ascending=True)
                fig_def = px.bar(
                    def_df,
                    x="Probability",
                    y="Defense Mechanism",
                    orientation="h",
                    text=[f"{v:.1%}" for v in def_df["Probability"]],
                    color="Probability",
                    color_continuous_scale="Teal",
                )
                fig_def.update_traces(textposition="outside", cliponaxis=False)
                fig_def.update_layout(
                    xaxis_tickformat=".0%",
                    xaxis_range=[0, max(0.55, def_df["Probability"].max() + 0.16)],
                    coloraxis_showscale=False,
                    yaxis_title="",
                )
                style_plotly(fig_def, height=350, legend_bottom=False)
                st.plotly_chart(fig_def, use_container_width=True)

        # Highlighted IOC & NER text with inline badge legend
        with st.container(border=True):
            st.markdown("**Annotated Threat Text (Preserved IOCs & spaCy EntityRuler NER)**")
            badge_legend_keys = [
                "IPV4",
                "URL",
                "DOMAIN",
                "EXECUTABLE",
                "HASH",
                "CVE",
                "THREAT_ACTOR",
                "MALWARE_TYPE",
                "TARGET_ASSET",
                "ATTACK_TECHNIQUE",
            ]
            chips = [
                f'<span class="legend-chip" style="color:{TAG_COLORS[k][0]};'
                f'background:{TAG_COLORS[k][1]};border:1px solid {TAG_COLORS[k][0]}33;">{k}</span>'
                for k in badge_legend_keys
            ]
            st.markdown(f'<div class="legend-bar">{"".join(chips)}</div>', unsafe_allow_html=True)
            st.markdown(nlp_result["highlighted_html"], unsafe_allow_html=True)

        # Structured IOC, NER, and SOC Playbook columns
        ioc_col, ner_col, play_col = st.columns([1.25, 1.0, 1.15], gap="medium")
        with ioc_col:
            with st.container(border=True):
                st.markdown("**Extracted IOCs (Regex Preserved)**")
                ioc_rows: list[dict[str, str]] = []
                for ip in iocs.ipv4:
                    ioc_rows.append({"Type": "IPv4", "Value": ip})
                for url in iocs.urls:
                    ioc_rows.append({"Type": "URL", "Value": url})
                for dom in iocs.domains:
                    ioc_rows.append({"Type": "Domain", "Value": dom})
                for exe in iocs.executables:
                    ioc_rows.append({"Type": "Executable", "Value": exe})
                for h in iocs.hashes:
                    ioc_rows.append({"Type": h["algorithm"], "Value": h["value"]})
                for cve in iocs.cves:
                    ioc_rows.append({"Type": "CVE", "Value": cve})

                if ioc_rows:
                    st.dataframe(pd.DataFrame(ioc_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("No IOCs detected in the provided text.")

        with ner_col:
            with st.container(border=True):
                st.markdown("**Cybersecurity Named Entities**")
                if entities:
                    ent_df = pd.DataFrame([{"Entity": e["text"], "Label": e["label"]} for e in entities])
                    st.dataframe(ent_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("No cybersecurity NER entities matched.")

        with play_col:
            with st.container(border=True):
                active_defense = domain_signal["recommended_defense"]
                st.markdown(f"**SOC Remediation Playbook**")
                st.caption(f"Action: `{active_defense}`")
                for step in DEFENSE_PLAYBOOK.get(active_defense, []):
                    st.markdown(f"- {step}")

        # STIX 2.1 JSON Bundle Generation & Download
        with st.container(border=True):
            st.markdown("**STIX 2.1 Threat Intelligence Bundle**")
            export_source = st.radio(
                "Classification Source for STIX 2.1 Export:",
                ["Domain-Aware CTI Signal (IOC + NER + ML)", "Trained ML Pipeline Only"],
                horizontal=True,
            )
            if export_source.startswith("Domain-Aware"):
                stix_cat = domain_signal["top_category"]
                stix_conf = domain_signal["confidence"]
                stix_def = domain_signal["recommended_defense"]
            else:
                stix_cat = ml_threat_pred
                stix_conf = ml_threat_conf
                stix_def = ml_defense_pred

            stix_bundle = generate_stix_bundle(
                raw_text=raw_text,
                predicted_category=stix_cat,
                confidence=stix_conf,
                defense_mechanism=stix_def,
                attack_vector=attack_vector,
                threat_actor=threat_actor,
                geo_location=geo_location,
                severity_score=severity_score,
                iocs=iocs,
                entities=entities,
            )
            stix_json_str = stix_bundle_to_json(stix_bundle)

            dl_col, info_col = st.columns([1.1, 2.2])
            with dl_col:
                timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    label="Download STIX 2.1 JSON Bundle",
                    data=stix_json_str,
                    file_name=f"stix21_cti_report_{timestamp_tag}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with info_col:
                st.caption(
                    f"Bundle ID: `{stix_bundle['id']}` | Objects generated: **{len(stix_bundle['objects'])}** "
                    "(Identity, Attack-Pattern, Threat-Actor, Indicators, Course-of-Action, Relationships)"
                )

            with st.expander("Inspect STIX 2.1 JSON Payload", expanded=False):
                st.code(stix_json_str, language="json")


def render_tab_analytics(df: pd.DataFrame) -> None:
    st.subheader("Dataset & Threat Intelligence Analytics")
    st.caption("Interactive exploration of all 1,100 threat intelligence records in `Cybersecurity_Dataset (1).csv`.")

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_cats = st.multiselect(
                "Threat Category",
                sorted(df["Threat Category"].unique()),
                default=sorted(df["Threat Category"].unique()),
            )
        with f2:
            sel_vecs = st.multiselect(
                "Attack Vector",
                sorted(df["Attack Vector"].unique()),
                default=sorted(df["Attack Vector"].unique()),
            )
        with f3:
            sel_actors = st.multiselect(
                "Threat Actor",
                sorted(df["Threat Actor"].unique()),
                default=sorted(df["Threat Actor"].unique()),
            )
        with f4:
            sel_geos = st.multiselect(
                "Geographical Location",
                sorted(df["Geographical Location"].unique()),
                default=sorted(df["Geographical Location"].unique()),
            )

    filtered = df[
        df["Threat Category"].isin(sel_cats)
        & df["Attack Vector"].isin(sel_vecs)
        & df["Threat Actor"].isin(sel_actors)
        & df["Geographical Location"].isin(sel_geos)
    ]

    if filtered.empty:
        st.warning("No records match the current filter selection.")
        return

    render_kpi_grid(
        [
            {
                "label": "Filtered Incidents",
                "value": f"{len(filtered):,}",
                "delta": f"{len(filtered) / len(df):.1%} of dataset",
                "accent": "#2563eb",
                "tone": "neutral",
            },
            {
                "label": "Avg Severity Score",
                "value": f"{filtered['Severity Score'].mean():.2f} / 5.0",
                "delta": "Scale 1 (Low) – 5 (Critical)",
                "accent": "#dc2626",
                "tone": "warn",
            },
            {
                "label": "Avg Risk Level",
                "value": f"{filtered['Risk Level Prediction'].mean():.2f} / 5.0",
                "delta": "Predicted impact tier",
                "accent": "#d97706",
                "tone": "warn",
            },
            {
                "label": "Avg Forum Sentiment",
                "value": f"{filtered['Sentiment in Forums'].mean():.3f}",
                "delta": "Range 0.50 – 1.00",
                "accent": "#059669",
                "tone": "green",
            },
        ]
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Threat Category Distribution**")
            cat_counts = filtered["Threat Category"].value_counts().reset_index()
            cat_counts.columns = ["Threat Category", "Count"]
            fig_cat = px.pie(
                cat_counts,
                names="Threat Category",
                values="Count",
                hole=0.46,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_cat.update_traces(textposition="inside", textinfo="percent+label")
            style_plotly(fig_cat, height=360, legend_bottom=True)
            st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Attack Vector vs. Severity Score Heatmap**")
            heat_pivot = (
                filtered.pivot_table(
                    index="Attack Vector",
                    columns="Severity Score",
                    values="Risk Level Prediction",
                    aggfunc="count",
                    fill_value=0,
                )
                .reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
            )
            fig_heat = px.imshow(
                heat_pivot,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="YlOrRd",
                labels=dict(x="Severity Score (1–5)", y="Attack Vector", color="Incidents"),
            )
            style_plotly(fig_heat, height=360, legend_bottom=False)
            st.plotly_chart(fig_heat, use_container_width=True)

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown("**Threat Actor Breakdown by Threat Category**")
            actor_group = (
                filtered.groupby(["Threat Actor", "Threat Category"]).size().reset_index(name="Count")
            )
            fig_actor = px.bar(
                actor_group,
                x="Threat Actor",
                y="Count",
                color="Threat Category",
                barmode="group",
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_actor.update_layout(xaxis_title="")
            style_plotly(fig_actor, height=380, legend_bottom=True)
            st.plotly_chart(fig_actor, use_container_width=True)

    with c4:
        with st.container(border=True):
            st.markdown("**Geographical Distribution & Average Severity**")
            geo_group = (
                filtered.groupby("Geographical Location")
                .agg(Incidents=("Threat Category", "count"), Avg_Severity=("Severity Score", "mean"))
                .reset_index()
                .sort_values("Incidents", ascending=False)
            )
            fig_geo = px.bar(
                geo_group,
                x="Geographical Location",
                y="Incidents",
                color="Avg_Severity",
                color_continuous_scale="Blues",
                text="Incidents",
                labels={"Avg_Severity": "Avg Severity"},
            )
            fig_geo.update_traces(textposition="outside", cliponaxis=False)
            fig_geo.update_layout(yaxis_range=[0, geo_group["Incidents"].max() * 1.18])
            style_plotly(fig_geo, height=370, legend_bottom=False)
            st.plotly_chart(fig_geo, use_container_width=True)

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        with st.container(border=True):
            st.markdown("**Top Parsed IOCs (`ast.literal_eval`)**")
            ioc_counts = Counter(ioc for row in filtered["parsed_iocs"] for ioc in row).most_common(10)
            ioc_df = pd.DataFrame(ioc_counts, columns=["IOC", "Occurrences"])
            fig_ioc = px.bar(
                ioc_df.sort_values("Occurrences"),
                x="Occurrences",
                y="IOC",
                orientation="h",
                text="Occurrences",
                color="Occurrences",
                color_continuous_scale="Viridis",
            )
            fig_ioc.update_traces(textposition="outside", cliponaxis=False)
            fig_ioc.update_layout(
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_range=[0, max(10, ioc_df["Occurrences"].max() * 1.18)],
            )
            style_plotly(fig_ioc, height=340, legend_bottom=False)
            st.plotly_chart(fig_ioc, use_container_width=True)

    with c6:
        with st.container(border=True):
            st.markdown("**Top Parsed NER Entities**")
            ner_counts = Counter(ent for row in filtered["parsed_ner"] for ent in row).most_common(10)
            ner_df = pd.DataFrame(ner_counts, columns=["Named Entity", "Occurrences"])
            fig_ner = px.bar(
                ner_df.sort_values("Occurrences"),
                x="Occurrences",
                y="Named Entity",
                orientation="h",
                text="Occurrences",
                color="Occurrences",
                color_continuous_scale="Plasma",
            )
            fig_ner.update_traces(textposition="outside", cliponaxis=False)
            fig_ner.update_layout(
                coloraxis_showscale=False,
                yaxis_title="",
                xaxis_range=[0, max(10, ner_df["Occurrences"].max() * 1.18)],
            )
            style_plotly(fig_ner, height=340, legend_bottom=False)
            st.plotly_chart(fig_ner, use_container_width=True)


def render_tab_benchmark(metrics: dict[str, Any] | None) -> None:
    st.subheader("Model Performance & Literature Benchmark")
    st.caption(
        "Empirical evaluation against the dataset's baseline `Predicted Threat Category` column "
        "and diagnostic analysis aligned with CTI NLP research."
    )

    if metrics is None:
        st.error("`metrics.json` not found. Run `python train_model.py` to generate evaluation metrics.")
        return

    baseline = metrics["baseline_metrics"]
    threat_models = metrics["threat_category_models"]
    defense_models = metrics["defense_mechanism_models"]
    best_threat = metrics["best_threat_model"]
    best_defense = metrics["best_defense_model"]

    best_threat_res = threat_models[best_threat]
    delta_acc = best_threat_res["accuracy"] - baseline["accuracy"]

    render_kpi_grid(
        [
            {
                "label": "Dataset Baseline Accuracy",
                "value": f"{baseline['accuracy']:.2%}",
                "delta": "Predicted Threat Category",
                "accent": "#64748b",
                "tone": "neutral",
            },
            {
                "label": f"Best Threat Model",
                "value": f"{best_threat} ({best_threat_res['accuracy']:.2%})",
                "delta": f"{delta_acc:+.2%} vs baseline",
                "accent": "#2563eb",
                "tone": "green",
            },
            {
                "label": "Best Threat F1 (Weighted)",
                "value": f"{best_threat_res['f1_weighted']:.4f}",
                "delta": f"5-Fold CV: {best_threat_res['cv_accuracy_mean']:.2%}",
                "accent": "#059669",
                "tone": "green",
            },
            {
                "label": "Best Defense Model",
                "value": f"{best_defense} ({defense_models[best_defense]['accuracy']:.2%})",
                "delta": f"F1 (W): {defense_models[best_defense]['f1_weighted']:.4f}",
                "accent": "#d97706",
                "tone": "warn",
            },
        ]
    )

    target_choice = st.radio(
        "Select Prediction Target to Inspect:",
        ["Threat Category", "Suggested Defense Mechanism"],
        horizontal=True,
    )

    if target_choice == "Threat Category":
        models_dict = threat_models
        rows = [
            {
                "Model": "Dataset Baseline",
                "Test Accuracy": baseline["accuracy"],
                "Precision (W)": baseline["precision_weighted"],
                "Recall (W)": baseline["recall_weighted"],
                "F1-Score (W)": baseline["f1_weighted"],
                "5-Fold CV Accuracy": baseline["accuracy"],
            }
        ]
    else:
        models_dict = defense_models
        rows = []

    for model_name, res in models_dict.items():
        rows.append(
            {
                "Model": model_name,
                "Test Accuracy": res["accuracy"],
                "Precision (W)": res["precision_weighted"],
                "Recall (W)": res["recall_weighted"],
                "F1-Score (W)": res["f1_weighted"],
                "5-Fold CV Accuracy": res["cv_accuracy_mean"],
            }
        )

    bench_df = pd.DataFrame(rows)
    with st.container(border=True):
        st.markdown(f"**{target_choice} — Model Comparison vs. Baseline**")
        melted = bench_df.melt(
            id_vars="Model",
            value_vars=["Test Accuracy", "F1-Score (W)", "5-Fold CV Accuracy"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bench = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".2%",
            color_discrete_sequence=["#2563eb", "#059669", "#d97706"],
        )
        fig_bench.update_traces(textposition="outside", cliponaxis=False)
        fig_bench.update_layout(
            yaxis_tickformat=".0%",
            yaxis_range=[0, max(0.5, melted["Score"].max() + 0.14)],
            xaxis_title="",
        )
        style_plotly(fig_bench, height=380, legend_bottom=True)
        st.plotly_chart(fig_bench, use_container_width=True)

        st.dataframe(
            bench_df.style.format(
                {
                    "Test Accuracy": "{:.2%}",
                    "Precision (W)": "{:.4f}",
                    "Recall (W)": "{:.4f}",
                    "F1-Score (W)": "{:.4f}",
                    "5-Fold CV Accuracy": "{:.2%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    inspect_options = list(models_dict.keys())
    if target_choice == "Threat Category":
        inspect_options.append("Dataset Baseline (Predicted Threat Category)")
    selected_model = st.selectbox("Inspect Classification Report & Confusion Matrix:", inspect_options)

    if selected_model == "Dataset Baseline (Predicted Threat Category)":
        selected_res = baseline
    else:
        selected_res = models_dict[selected_model]

    rep_col, cm_col = st.columns([1.2, 1.0], gap="medium")
    with rep_col:
        with st.container(border=True):
            st.markdown(f"**Classification Report — `{selected_model}`**")
            rep_df = pd.DataFrame(selected_res["classification_report"]).transpose().reset_index()
            rep_df.rename(columns={"index": "Class / Avg"}, inplace=True)
            for col in ["precision", "recall", "f1-score"]:
                if col in rep_df.columns:
                    rep_df[col] = rep_df[col].astype(float).round(4)
            st.dataframe(rep_df, use_container_width=True, hide_index=True)

    with cm_col:
        with st.container(border=True):
            st.markdown(f"**Confusion Matrix — `{selected_model}`**")
            labels = selected_res["labels"]
            cm = selected_res["confusion_matrix"]
            fig_cm = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Label", y="True Label", color="Count"),
            )
            style_plotly(fig_cm, height=360, legend_bottom=False)
            st.plotly_chart(fig_cm, use_container_width=True)

    with st.container(border=True):
        st.markdown("**CTI Literature Alignment & Dataset Signal Diagnostics**")
        st.markdown(
            """
            **Why Hybrid TF-IDF / Transformer + Regex IOC Preservation Matters:**
            - Standard NLP tokenizers strip punctuation (`.`, `:`, `/`, `-`), destroying IPv4s (`10.0.0.2`),
              URLs (`https://evil.com:8443/login`), executable names (`infected.exe`), and CVE IDs (`CVE-2024-3094`).
            - Aligning with recent CTI NLP literature (*AttacKG*, *CTI-BERT*, and hybrid TF-IDF + EntityRuler pipelines),
              this system preserves raw cybersecurity tokens inside `TfidfVectorizer` via `token_pattern=r"(?u)\\b[A-Za-z0-9_.\\-/:]+\\b"`
              and pairs statistical classifiers with deterministic Regex + spaCy `EntityRuler` extraction and **STIX 2.1** serialization.
            - **Empirical Dataset Note:** As shown in the Cramér's V table below, `Cybersecurity_Dataset (1).csv`
              exhibits near-uniform statistical independence between input columns and `Threat Category` ($V \\approx 0.03\\text{--}0.07$, $p > 0.05$),
              which explains why the existing `Predicted Threat Category` column achieves **24.73%** accuracy (~1/4 random ceiling)
              and why pure dataset-fit models remain near that ceiling without label memorization.
            """
        )
        diag_rows = [
            {
                "Feature Column": col,
                "Chi²": vals["chi2"],
                "p-value": vals["p_value"],
                "Cramér's V": vals["cramers_v"],
            }
            for col, vals in metrics.get("feature_diagnostics", {}).items()
        ]
        if diag_rows:
            st.markdown("**Chi-Square & Cramér's V Association vs. `Threat Category`**")
            st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)


def main() -> None:
    df = load_dataset()
    bundle = load_model_bundle()
    metrics = load_metrics()

    render_sidebar(df, metrics)

    st.markdown(
        """
        <div class="cti-hero">
            <div class="cti-hero-title">🛡️ NLP-Driven Cyber Threat Intelligence (CTI) Extraction &amp; Prediction System</div>
            <div class="cti-hero-sub">
                Hybrid TF-IDF + Metadata Classification · Domain Regex IOC Preservation · spaCy EntityRuler NER · STIX 2.1 Bundle Export
            </div>
            <div class="cti-pill-row">
                <span class="cti-pill">1,100 CTI Records</span>
                <span class="cti-pill">4 Threat Classes</span>
                <span class="cti-pill">STIX 2.1 Compliant</span>
                <span class="cti-pill">Baseline Benchmarked (24.73%)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Live Threat Analyzer & IOC Extractor",
            "📊 Dataset & Threat Intelligence Analytics",
            "📈 Model Performance & Literature Benchmark",
        ]
    )

    with tab1:
        render_tab_live_analyzer(bundle)
    with tab2:
        render_tab_analytics(df)
    with tab3:
        render_tab_benchmark(metrics)


if __name__ == "__main__":
    main()
