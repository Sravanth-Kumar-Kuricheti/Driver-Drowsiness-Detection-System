"""
Streamlit + WebRTC Web App for Driver Drowsiness Detection System
Ready for Streamlit Community Cloud deployment.
"""

import json
import os
import tempfile
import time

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from detector import (
    DEFAULT_ONNX_MODEL_PATH,
    DEFAULT_TASK_MODEL_PATH,
    HeadlessDrowsinessDetector,
    ensure_face_landmarker_model,
    load_onnx_predictor,
)

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_rtc_configuration():
    """
    Build WebRTC ICE server config using public Google STUN servers.
    Optionally reads ICE_SERVERS JSON from Streamlit secrets or environment
    if a custom TURN server is configured.
    """
    custom_ice = None
    try:
        if "ICE_SERVERS" in st.secrets:
            raw = st.secrets["ICE_SERVERS"]
            custom_ice = json.loads(raw) if isinstance(raw, str) else list(raw)
    except Exception:
        custom_ice = None

    if custom_ice is None:
        env_ice = os.environ.get("ICE_SERVERS")
        if env_ice:
            try:
                custom_ice = json.loads(env_ice)
            except Exception:
                custom_ice = None

    ice_servers = custom_ice or [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
    return {"iceServers": ice_servers}


def has_turn_server(rtc_config):
    """Return True if the ICE server config includes at least one TURN/TURNS URL."""
    for server in rtc_config.get("iceServers", []):
        urls = server.get("urls", [])
        if isinstance(urls, str):
            urls = [urls]
        if any(str(u).lower().startswith(("turn:", "turns:")) for u in urls):
            return True
    return False


@st.cache_resource(show_spinner="Preparing MediaPipe FaceLandmarker model...")
def cached_task_model_path():
    return ensure_face_landmarker_model(DEFAULT_TASK_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def detect_inference_mode():
    predictor, label = load_onnx_predictor(DEFAULT_ONNX_MODEL_PATH)
    has_onnx = predictor is not None
    return has_onnx, label


def play_browser_alert(severity="warning"):
    """Play an alert beep directly in the user's browser via Web Audio API."""
    if severity == "drowsy":
        freq, duration, pulses = 1150, 0.25, 2
    else:
        freq, duration, pulses = 800, 0.2, 1

    # Unique comment ensures Streamlit re-executes the HTML component on each trigger
    nonce = int(time.time() * 1000)
    components.html(
        f"""
        <!-- alert-{nonce} -->
        <script>
        (function() {{
            try {{
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                const ctx = new AudioCtx();
                if (ctx.state === "suspended") {{
                    ctx.resume();
                }}
                for (let i = 0; i < {pulses}; i++) {{
                    const start = ctx.currentTime + i * ({duration} + 0.12);
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sine";
                    osc.frequency.setValueAtTime({freq}, start);
                    gain.gain.setValueAtTime(0.25, start);
                    gain.gain.exponentialRampToValueAtTime(0.001, start + {duration});
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(start);
                    osc.stop(start + {duration});
                }}
            }} catch (e) {{
                // Browser may block autoplay before user interaction
            }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


class DrowsinessVideoProcessor(VideoProcessorBase):
    """WebRTC video processor bridging browser frames to HeadlessDrowsinessDetector."""

    def __init__(self):
        self.detector = HeadlessDrowsinessDetector(
            onnx_model_path=DEFAULT_ONNX_MODEL_PATH,
            task_model_path=DEFAULT_TASK_MODEL_PATH,
            enable_calibration=True,
            enable_low_light=True,
            show_landmarks=False,
            mirror=True,
        )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        annotated, _ = self.detector.process_frame(img, timestamp_s=time.monotonic())
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def on_ended(self):
        self.detector.close()

    def __del__(self):
        try:
            self.detector.close()
        except Exception:
            pass


def state_badge_html(state_name):
    colors = {
        "ALERT": ("#065f46", "#34d399"),
        "WARNING": ("#78350f", "#fbbf24"),
        "DROWSY": ("#7f1d1d", "#f87171"),
        "NO FACE": ("#374151", "#d1d5db"),
        "WAITING": ("#1e293b", "#94a3b8"),
    }
    bg, fg = colors.get(state_name, ("#1e293b", "#e2e8f0"))
    return (
        f'<div style="background:{bg};color:{fg};padding:10px 14px;'
        f'border-radius:10px;font-weight:700;font-size:1.2rem;text-align:center;'
        f'border:1px solid {fg};margin-bottom:10px;">STATE: {state_name}</div>'
    )


def main():
    # Ensure MediaPipe task model is ready before WebRTC starts
    try:
        task_model_path = cached_task_model_path()
    except Exception as exc:
        st.error(
            f"Could not load or download MediaPipe FaceLandmarker model (`models/face_landmarker.task`): {exc}"
        )
        st.stop()

    _, mode_label = detect_inference_mode()
    rtc_config = get_rtc_configuration()
    turn_enabled = has_turn_server(rtc_config)

    # Header
    st.title("Driver Drowsiness Detection System")
    st.caption(
        "Real-time EAR, MAR, head pose, and PERCLOS monitoring powered by MediaPipe FaceLandmarker."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        st.info(f"**Inference Mode**\n\n{mode_label}")
        if turn_enabled:
            st.success("WebRTC ICE: STUN + TURN configured")
        else:
            st.warning("WebRTC ICE: STUN only (may hang on strict NATs)")

        enable_audio = st.toggle("Browser Audio Alerts", value=True)
        enable_low_light = st.toggle("Low-Light Enhancement (CLAHE)", value=True)
        show_landmarks = st.toggle("Show 468 Face Landmarks", value=False)
        mirror_camera = st.toggle("Mirror Webcam Feed", value=True)
        recalibrate_clicked = st.button("Recalibrate Baseline (5s)", use_container_width=True)

        st.divider()
        st.subheader("Detection Guide")
        st.markdown(
            """
            - **ALERT**: Eyes open, normal posture
            - **WARNING**: Elevated blink/yawn/PERCLOS
            - **DROWSY**: Prolonged eye closure, yawning, or head nod

            > **Tip:** If WebRTC hangs on your network, use **Camera Snapshot** or **Upload Video** (both work without TURN).
            """
        )

    tab_snapshot, tab_live, tab_upload = st.tabs(
        ["Camera Snapshot (Instant)", "Live Webcam (WebRTC)", "Upload Video"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Native Camera Snapshot (works on 100% of networks, no TURN)
    # ------------------------------------------------------------------
    with tab_snapshot:
        st.subheader("Instant Camera Check (No WebRTC / TURN Needed)")
        st.caption(
            "Uses Streamlit's built-in camera widget—works reliably on all networks and mobile devices."
        )
        snap_col, res_col = st.columns([3, 2], gap="large")
        with snap_col:
            photo = st.camera_input("Capture a face photo to analyze drowsiness")

        with res_col:
            if photo is None:
                st.markdown(state_badge_html("WAITING"), unsafe_allow_html=True)
                st.write("Click **Take Photo** to run MediaPipe FaceLandmarker detection.")
            else:
                file_bytes = np.frombuffer(photo.getvalue(), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    st.error("Could not decode the captured image.")
                else:
                    snap_detector = HeadlessDrowsinessDetector(
                        onnx_model_path=DEFAULT_ONNX_MODEL_PATH,
                        task_model_path=task_model_path,
                        enable_calibration=False,
                        enable_low_light=enable_low_light,
                        show_landmarks=show_landmarks,
                        mirror=False,
                    )
                    try:
                        annotated, data = snap_detector.process_frame(img_bgr, timestamp_s=0.0)
                    finally:
                        snap_detector.close()

                    st.markdown(state_badge_html(data["state_name"]), unsafe_allow_html=True)
                    if not data["face_detected"]:
                        st.warning("No face detected. Ensure good lighting and face the camera.")
                    else:
                        c1, c2, c3 = st.columns(3)
                        c1.metric("EAR (Eyes)", f"{data['ear']:.3f}")
                        c2.metric("MAR (Mouth)", f"{data['mar']:.3f}")
                        c3.metric("Drowsy Score", f"{data['drowsiness_score']:.2f}")
                        st.caption(
                            f"Head Pose — Yaw: **{data['yaw']:.1f}°** | "
                            f"Pitch: **{data['pitch']:.1f}°** | "
                            f"Roll: **{data['roll']:.1f}°**"
                        )
                        if enable_audio and data["state_name"] in ("WARNING", "DROWSY"):
                            play_browser_alert(
                                severity="drowsy" if data["state_name"] == "DROWSY" else "warning"
                            )

                    st.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                        caption="Analyzed Frame",
                    )

    # ------------------------------------------------------------------
    # TAB 2: Live Webcam via WebRTC
    # ------------------------------------------------------------------
    with tab_live:
        col_video, col_metrics = st.columns([3, 2], gap="large")

        with col_video:
            webrtc_ctx = webrtc_streamer(
                key="drowsiness-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_config,
                video_processor_factory=DrowsinessVideoProcessor,
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                    "audio": False,
                },
                async_processing=True,
            )

        # Push sidebar settings to running processor
        if webrtc_ctx.video_processor is not None:
            webrtc_ctx.video_processor.detector.set_options(
                enable_low_light=enable_low_light,
                show_landmarks=show_landmarks,
                mirror=mirror_camera,
            )
            if recalibrate_clicked:
                webrtc_ctx.video_processor.detector.start_calibration(duration=5.0)
                st.toast("5-second personal baseline calibration started.", icon="🎯")

        with col_metrics:
            st.subheader("Live Telemetry")

            @st.fragment(run_every=1.0)
            def render_live_telemetry():
                proc = webrtc_ctx.video_processor
                if proc is None or not webrtc_ctx.state.playing:
                    st.markdown(state_badge_html("WAITING"), unsafe_allow_html=True)
                    st.write("Press **START** on the webcam player to begin real-time monitoring.")
                    return

                data = proc.detector.get_latest_telemetry()
                state_name = data["state_name"]
                st.markdown(state_badge_html(state_name), unsafe_allow_html=True)

                if data["is_calibrating"]:
                    st.warning("Calibrating personal baseline (5s)... look straight at the camera.")
                elif data["is_calibrated"] and data["baseline_ear"] is not None:
                    st.success(
                        f"Calibrated | Baseline EAR: `{data['baseline_ear']:.3f}` "
                        f"→ Threshold: `{data['ear_threshold']:.3f}`"
                    )

                r1c1, r1c2, r1c3 = st.columns(3)
                r1c1.metric("EAR (Eyes)", f"{data['ear']:.3f}")
                r1c2.metric("MAR (Mouth)", f"{data['mar']:.3f}")
                r1c3.metric("PERCLOS", f"{data['perclos']:.1f}%")

                r2c1, r2c2, r2c3 = st.columns(3)
                r2c1.metric("Drowsy Score", f"{data['drowsiness_score']:.2f}")
                r2c2.metric("Eye Closed", f"{data['eye_closure_duration']:.2f}s")
                r2c3.metric("FPS", f"{data['fps']:.1f}")

                st.caption(
                    f"Head Pose — Yaw: **{data['yaw']:.1f}°** | "
                    f"Pitch: **{data['pitch']:.1f}°** | "
                    f"Roll: **{data['roll']:.1f}°**"
                )

                counts = data["counts"]
                c1, c2, c3 = st.columns(3)
                c1.metric("Alert Transitions", counts.get("ALERT", 0))
                c2.metric("Warning Events", counts.get("WARNING", 0))
                c3.metric("Drowsy Events", counts.get("DROWSY", 0))

                # Throttled browser-side audio alert
                if enable_audio and state_name in ("WARNING", "DROWSY"):
                    now = time.time()
                    last_beep = st.session_state.get("last_beep_time", 0.0)
                    interval = 3.0 if state_name == "DROWSY" else 5.0
                    if now - last_beep >= interval:
                        st.session_state["last_beep_time"] = now
                        play_browser_alert(severity="drowsy" if state_name == "DROWSY" else "warning")

                events = proc.detector.get_event_log()
                if events:
                    with st.expander(f"Recent Events ({len(events)})", expanded=False):
                        df_events = pd.DataFrame(events)
                        st.dataframe(df_events.tail(15), use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download Event Log (CSV)",
                            data=df_events.to_csv(index=False).encode("utf-8"),
                            file_name="drowsiness_events.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

            render_live_telemetry()

    # ------------------------------------------------------------------
    # TAB 2: Upload Video Fallback
    # ------------------------------------------------------------------
    with tab_upload:
        st.subheader("Analyze an Uploaded Video")
        st.write("No webcam available? Upload a short driving video (`.mp4`, `.avi`, `.mov`, `.mkv`) to analyze.")

        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv"],
        )
        sample_every = st.slider(
            "Process every Nth frame (higher = faster)",
            min_value=1,
            max_value=5,
            value=2,
        )

        if uploaded_file is not None and st.button("Analyze Video", type="primary"):
            suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            tmp_path = None
            detector = None
            cap = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                cap = cv2.VideoCapture(tmp_path)
                if not cap.isOpened():
                    st.error("Unable to open the uploaded video file.")
                    return

                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

                detector = HeadlessDrowsinessDetector(
                    onnx_model_path=DEFAULT_ONNX_MODEL_PATH,
                    task_model_path=task_model_path,
                    enable_calibration=False,
                    enable_low_light=enable_low_light,
                    show_landmarks=show_landmarks,
                    mirror=False,
                )
                detector.feature_extractor.set_fps(fps)

                progress = st.progress(0, text="Processing video...")
                preview = st.empty()

                timeline = []
                frame_idx = 0
                processed = 0

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % sample_every == 0:
                        ts = frame_idx / fps
                        annotated, data = detector.process_frame(frame, timestamp_s=ts)
                        processed += 1

                        if data["face_detected"]:
                            timeline.append(
                                {
                                    "time_s": round(ts, 2),
                                    "EAR": data["ear"],
                                    "MAR": data["mar"],
                                    "PERCLOS (%)": data["perclos"],
                                    "Drowsy Score": data["drowsiness_score"],
                                    "State": data["state_name"],
                                }
                            )

                        if processed % 5 == 0:
                            preview.image(
                                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                channels="RGB",
                                use_container_width=True,
                            )

                    frame_idx += 1
                    if total_frames > 0 and frame_idx % 10 == 0:
                        progress.progress(
                            min(1.0, frame_idx / total_frames),
                            text=f"Processed {processed} frames ({frame_idx}/{total_frames})",
                        )

                progress.progress(1.0, text=f"Analysis complete! ({processed} frames analyzed)")

                if timeline:
                    df_tl = pd.DataFrame(timeline)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Frames Analyzed", processed)
                    m2.metric("Min EAR", f"{df_tl['EAR'].min():.3f}")
                    m3.metric("Max PERCLOS", f"{df_tl['PERCLOS (%)'].max():.1f}%")
                    m4.metric("Drowsy Frames", int((df_tl["State"] == "DROWSY").sum()))

                    st.line_chart(df_tl.set_index("time_s")[["EAR", "MAR", "Drowsy Score"]])

                    st.download_button(
                        "Download Timeline (CSV)",
                        data=df_tl.to_csv(index=False).encode("utf-8"),
                        file_name="video_drowsiness_analysis.csv",
                        mime="text/csv",
                    )
                else:
                    st.warning("No face was detected in the uploaded video.")
            finally:
                if cap is not None:
                    cap.release()
                if detector is not None:
                    detector.close()
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass


if __name__ == "__main__":
    main()
