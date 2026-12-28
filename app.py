import os
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.pipeline import process_video

RED, BLUE = "#ff6b73", "#6ea3ff"

st.set_page_config(page_title="MMA Vision", page_icon="🥊", layout="wide")

st.markdown("""
<style>
    .block-container { max-width: 1100px; padding-top: 3rem; }
    [data-testid="stDecoration"], [data-testid="stAppDeployButton"],
    #MainMenu, footer { display: none; }
    .panel { background: #171c26; border-radius: 10px;
             padding: 20px 24px; margin-bottom: 1rem; }
    .cards { display: flex; flex-wrap: wrap; gap: 20px; }
    .cards .panel { flex: 1 1 260px; border-top: 4px solid; }
    .total { font-size: 56px; font-weight: 800; line-height: 1.2; }
    .split { display: flex; gap: 32px; font-size: 22px; font-weight: 700; }
    .split span, .muted { display: block; color: #9aa4b5;
                          font-size: 13px; font-weight: 400; }
    .lane { display: flex; align-items: center; gap: 12px; margin-top: 12px; }
    .lane .muted { width: 72px; }
    .track { position: relative; flex: 1; height: 22px;
             background: #0f131a; border-radius: 4px; overflow: hidden; }
    .mark { position: absolute; width: 4px; height: 22px; }
    .axis { display: flex; justify-content: space-between; margin-left: 84px; }
</style>
""", unsafe_allow_html=True)


def clock(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def video_duration(path):
    """Length of the video in seconds, or 0 if OpenCV cannot tell."""
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return frames / fps if fps > 0 and frames > 0 else 0


def clear_results():
    for key in ["events", "summary", "duration"]:
        st.session_state.pop(key, None)


def analyse(uploaded):
    """Run the pipeline, showing live frames while it works."""
    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(uploaded.getvalue())
        path = temp.name

    status = st.empty()
    frame_slot = st.empty()

    def show_frame(frame, timestamp):
        frame_slot.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )
        status.caption(f"Analysing at {clock(timestamp)}")

    try:
        duration = video_duration(path)
        with st.spinner("Processing footage"):
            events, summary = process_video(path, preview_callback=show_frame)
        st.session_state.events = events
        st.session_state.summary = summary
        st.session_state.duration = duration
        status.empty()
    except Exception as error:
        status.error(f"Analysis failed: {error}")
    finally:
        frame_slot.empty()
        try:
            os.unlink(path)
        except PermissionError:
            pass


def fighter_cards(summary):
    cards = ""
    for key, colour in [("A", RED), ("B", BLUE)]:
        data = summary[key]
        parts = "".join(
            f"<div>{data[k]}<span>{k.capitalize()}</span></div>"
            for k in ["punches", "kicks", "grappling"]
        )
        cards += (
            f'<div class="panel" style="border-color:{colour}">'
            f"<b>Fighter {key}</b>"
            f'<div class="total" style="color:{colour}">{data["total"]}</div>'
            f'<div class="split">{parts}</div></div>'
        )
    st.markdown(f'<div class="cards">{cards}</div>', unsafe_allow_html=True)
    st.caption(
        f"{summary['Unknown']['total']} events could not be attributed to a fighter."
    )


def timeline(events, duration):
    """One lane per fighter, with a mark where each event starts."""
    length = duration or max((e.end_time for e in events), default=0) or 1
    lanes = ""
    for key, colour in [("A", RED), ("B", BLUE)]:
        marks = "".join(
            f'<div class="mark" title="{e.action.capitalize()} at {clock(e.start_time)}" '
            f'style="left:{min(e.start_time / length * 100, 99.5):.2f}%;'
            f'background:{colour}"></div>'
            for e in events
            if e.fighter_id == key
        )
        lanes += (
            f'<div class="lane"><span class="muted">Fighter {key}</span>'
            f'<div class="track">{marks}</div></div>'
        )
    st.markdown(
        f'<div class="panel"><b>Fight timeline</b>{lanes}'
        f'<div class="axis muted"><span>0:00</span>'
        f"<span>{clock(length / 2)}</span><span>{clock(length)}</span></div></div>",
        unsafe_allow_html=True,
    )


def event_log(events):
    st.subheader("Event log")
    if not events:
        st.info("No actions were detected. Try footage with both fighters in clear view.")
        return

    df = pd.DataFrame(
        [
            {
                "Time": clock(e.start_time),
                "Fighter": e.fighter_id or "Unknown",
                "Action": e.action.capitalize(),
                "Confidence": round(e.max_confidence, 3),
                "Start (s)": round(e.start_time, 2),
                "End (s)": round(e.end_time, 2),
                "Duration (s)": round(e.end_time - e.start_time, 2),
                "Detections": e.detection_count,
            }
            for e in events
        ]
    )
    st.dataframe(
        df[["Time", "Fighter", "Action", "Confidence"]],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download CSV",
        data=df.drop(columns="Time").to_csv(index=False).encode("utf-8"),
        file_name="mma_vision_analysis.csv",
        mime="text/csv",
    )


with st.sidebar:
    st.title("MMA Vision")
    uploaded = st.file_uploader("Sparring video", type=["mp4", "mov", "avi"])
    start = st.button(
        "Analyse video",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    )

# Drop old results when the video is changed or removed.
source = (uploaded.name, uploaded.size) if uploaded else None
if st.session_state.get("source") != source:
    st.session_state.source = source
    clear_results()

st.header("Round analysis")

if uploaded is None:
    st.info("Add a sparring video in the sidebar to get started.")
else:
    preview = st.empty()
    if start:
        clear_results()
        with preview.container():
            analyse(uploaded)
    elif "summary" not in st.session_state:
        preview.video(uploaded)

if "summary" in st.session_state:
    events = st.session_state.events
    fighter_cards(st.session_state.summary)
    timeline(events, st.session_state.duration)
    event_log(events)

st.divider()
