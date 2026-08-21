import streamlit as st
import cv2
import tempfile
import time
from datetime import datetime
from notifier import Notifier
from video_processor import VideoProcessor

# Page config
st.set_page_config(page_title="Security Dashboard", layout="wide")

# Initialize session state
if 'monitoring' not in st.session_state:
    st.session_state.monitoring = False
if 'security_logs' not in st.session_state:
    st.session_state.security_logs = []

# --- Sidebar Configuration ---
st.sidebar.title("Configuration")

st.sidebar.subheader("Twilio Credentials")
twilio_sid = st.sidebar.text_input("Account SID", type="password")
twilio_auth = st.sidebar.text_input("Auth Token", type="password")
twilio_from = st.sidebar.text_input("From Number")
twilio_to = st.sidebar.text_input("To Number")

st.sidebar.subheader("Video Source")
video_source_type = st.sidebar.radio("Select Source", ["Upload MP4", "RTSP/IP Camera"])

video_path = None
if video_source_type == "Upload MP4":
    uploaded_file = st.sidebar.file_uploader("Upload Video", type=['mp4', 'avi', 'mov'])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        video_path = tfile.name
else:
    rtsp_url = st.sidebar.text_input("RTSP URL")
    if rtsp_url:
        video_path = rtsp_url

col1, col2 = st.sidebar.columns(2)
start_btn = col1.button("Start Monitoring", use_container_width=True)
stop_btn = col2.button("Stop Monitoring", use_container_width=True)

if start_btn:
    if video_path is None:
        st.sidebar.error("Please provide a video source.")
    else:
        st.session_state.monitoring = True
if stop_btn:
    st.session_state.monitoring = False

# --- Main Dashboard ---
st.title("Crowd Management & Security Dashboard")

tab1, tab2, tab3 = st.tabs(["Live Feed & Analytics", "Security Logs", "Missing Person Search"])

with tab3:
    st.subheader("Missing Person Search")
    target_color_input = st.text_input("Enter clothing color to search for (e.g., 'red', 'blue', 'black'):", "")
    target_color = target_color_input.strip().capitalize()
    if not target_color:
        target_color = None

with tab2:
    st.subheader("Security Logs")
    logs_placeholder = st.empty()
    
    def render_logs():
        if not st.session_state.security_logs:
            logs_placeholder.info("No security events logged yet.")
        else:
            # Display logs in reverse chronological order
            markdown_logs = "| Timestamp | Event |\n| --- | --- |\n"
            for log in reversed(st.session_state.security_logs):
                markdown_logs += f"| {log['timestamp']} | {log['event']} |\n"
            logs_placeholder.markdown(markdown_logs)
            
    render_logs()

with tab1:
    col1_live, col2_metrics = st.columns([3, 1])
    
    with col1_live:
        stframe = st.empty()
    
    with col2_metrics:
        crowd_metric = st.empty()
        status_text = st.empty()

# --- Main Loop ---
if st.session_state.monitoring and video_path:
    # We initialize these components here but to avoid reloading models every frame,
    # we should store processor in session_state.
    if 'processor' not in st.session_state:
        st.session_state.processor = VideoProcessor()
        
    notifier = Notifier(twilio_sid, twilio_auth, twilio_from, twilio_to)
    
    cap = cv2.VideoCapture(video_path)
    
    # Store the length of logs to avoid redundant renders
    last_logs_length = len(st.session_state.security_logs)
    
    while cap.isOpened() and st.session_state.monitoring:
        ret, frame = cap.read()
        if not ret:
            st.session_state.monitoring = False
            st.sidebar.warning("Video stream ended.")
            break
            
        # Process frame
        display_frame, crowd_count, weapon_detected = st.session_state.processor.process_frame(frame, target_color)
        
        # Twilio SMS Updates
        # 1. Scheduled Crowd Update
        crowd_msg = notifier.check_and_send_crowd_update(crowd_count)
        if crowd_msg:
            st.session_state.security_logs.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "event": crowd_msg
            })
            
        # 2. Immediate Weapon Alert
        if weapon_detected:
            # Only add the weapon detected log once per second to avoid spamming the UI log list, 
            # or rely on the cooldown message
            weapon_msg = notifier.check_and_send_weapon_alert()
            if weapon_msg:
                st.session_state.security_logs.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "event": weapon_msg
                })
            else:
                # To prevent logging hundreds of times per second while weapon is visible,
                # we only log "Weapon detected (cooldown)" if we haven't logged it recently.
                # Since we have the cooldown, we can just skip logging every frame. 
                # Let's log it only if the last log wasn't a cooldown log within the last 5 seconds.
                pass 
                
        # Update UI
        display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        stframe.image(display_frame_rgb, channels="RGB", use_container_width=True)
        
        crowd_metric.metric("Current Crowd Count", crowd_count)
        
        if weapon_detected:
            status_text.error("⚠️ WEAPON DETECTED ⚠️")
        else:
            status_text.success("Status Normal")
            
        # Re-render logs if a new one was added
        if len(st.session_state.security_logs) > last_logs_length:
            render_logs()
            last_logs_length = len(st.session_state.security_logs)
            
    cap.release()
