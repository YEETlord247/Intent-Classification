import folium
from folium.plugins import Fullscreen
import branca
from flask import Flask, render_template, jsonify, request
import webbrowser
from pathlib import Path
import json
import logging
from datetime import datetime
import os
from threading import Thread, Event
import time
import pyaudio
import numpy as np
import traceback
import sys

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
# Disable Flask logging
app.logger.disabled = True
logging.getLogger('werkzeug').disabled = True
os.environ['WERKZEUG_RUN_MAIN'] = 'true'

# Set logging level to ERROR to minimize output
logging.basicConfig(level=logging.ERROR)

# Ensure templates directory exists
TEMPLATES_DIR = Path("templates")
TEMPLATES_DIR.mkdir(exist_ok=True)

# Store the latest alert message and transcript entries
latest_alert = {"message": None}
transcript_entries = []

# Add these global variables after the imports
recording_event = Event()
recording_thread = None

class MapInterface:
    def __init__(self, center_lat=33.4255, center_lon=-111.9400):
        """Initialize map centered on Mesa, AZ (or custom coordinates)"""
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.map = None
        self.create_map()
        
    def create_map(self):
        """Create the map with dark theme"""
        # Create base map
        self.map = folium.Map(
            location=[self.center_lat, self.center_lon],
            zoom_start=14,
            tiles="cartodbdark_matter",
            prefer_canvas=True
        )
        
        # Add fullscreen button
        Fullscreen().add_to(self.map)
        
        # Add custom CSS for dark theme and alerts
        custom_css = """
        <style>
            html, body {
                margin: 0;
                padding: 0;
                height: 100%;
                background-color: #1a1a1a;  /* Dark black */
            }
            
            #topbar {
                position: fixed;
                top: 0;
                left: 0;
                right: 0;
                height: 60px;
                background-color: rgba(0, 0, 0, 0.95);
                color: white;
                z-index: 1000;
                display: flex;
                align-items: center;
                justify-content: flex-end;  /* Align to right */
                padding: 0 20px;
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.5);
                font-family: 'Segoe UI', Arial, sans-serif;
            }

            #topbar h1 {
                margin: 0;
                font-size: 24px;
                font-weight: 500;
                margin-right: 100px;  /* Space from right edge */
            }

            #topbar span {
                color: #FFD700;  /* Golden yellow */
                font-weight: 600;
            }
            
            #map {
                width: 100%;
                height: calc(100% - 60px);
                margin-top: 60px;
                background-color: #1a1a1a;
            }
            
            .alert {
                position: fixed;
                top: 80px;
                left: 50%;
                transform: translateX(-50%);
                padding: 20px 40px 20px 20px;
                background: linear-gradient(135deg, #FFD700, #FFA500);
                color: black;
                border-radius: 8px;
                z-index: 9999;
                display: none;
                animation: slideIn 0.5s;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 16px;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
                min-width: 300px;
                max-width: calc(100% - 700px);
                margin: 0 auto;
                border: 2px solid rgba(255, 255, 255, 0.2);
            }
            
            .alert strong {
                font-size: 20px;
                margin-right: 10px;
            }
            
            .close-btn {
                position: absolute;
                right: 10px;
                top: 50%;
                transform: translateY(-50%);
                cursor: pointer;
                font-size: 20px;
                font-weight: bold;
                color: white;
                opacity: 0.8;
                transition: opacity 0.2s;
            }
            
            .close-btn:hover {
                opacity: 1;
            }
            
            #debug-info {
                position: fixed;
                bottom: 10px;
                right: 10px;
                background: rgba(50, 64, 82, 0.9);  /* #324052 with opacity */
                color: #ffffff;
                padding: 10px;
                border-radius: 5px;
                font-family: monospace;
                z-index: 9999;
                display: none;
                font-size: 12px;
                max-width: 400px;
                word-wrap: break-word;
                border: 1px solid rgba(255, 255, 255, 0.1);
            }
            
            @keyframes slideIn {
                from { 
                    opacity: 0; 
                    transform: translate(-50%, -20px);
                }
                to { 
                    opacity: 1;
                    transform: translate(-50%, 0);
                }
            }

            /* Override Folium controls styling */
            .leaflet-control-zoom {
                border: none !important;
                background-color: rgba(50, 64, 82, 0.9) !important;
            }
            
            .leaflet-control-zoom a {
                background-color: rgba(50, 64, 82, 0.9) !important;
                color: white !important;
                border: 1px solid rgba(255, 255, 255, 0.2) !important;
            }
            
            .leaflet-control-zoom a:hover {
                background-color: rgba(50, 64, 82, 1) !important;
            }
            
            .leaflet-control-attribution {
                background-color: rgba(50, 64, 82, 0.9) !important;
                color: rgba(255, 255, 255, 0.7) !important;
            }
            
            .leaflet-control-attribution a {
                color: rgba(255, 255, 255, 0.9) !important;
            }

            /* Fullscreen control styling */
            .leaflet-control-fullscreen {
                background-color: rgba(50, 64, 82, 0.9) !important;
            }

            .leaflet-control-fullscreen a {
                background-color: rgba(50, 64, 82, 0.9) !important;
                color: white !important;
                border: 1px solid rgba(255, 255, 255, 0.2) !important;
            }

            .leaflet-control-fullscreen a:hover {
                background-color: rgba(50, 64, 82, 1) !important;
            }

            #left-panel {
                position: fixed;
                left: 20px;
                top: 80px;
                bottom: 20px;
                width: 300px;
                background: rgba(0, 0, 0, 0.9);
                backdrop-filter: blur(10px);
                border-radius: 8px;
                color: white;
                font-family: 'Segoe UI', Arial, sans-serif;
                display: flex;
                flex-direction: column;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
                border: 1px solid rgba(255, 255, 255, 0.1);
                z-index: 998;
            }

            #right-panel {
                position: fixed;
                right: 20px;
                top: 80px;
                bottom: 20px;
                width: 300px;
                background: rgba(0, 0, 0, 0.9);
                backdrop-filter: blur(10px);
                border-radius: 8px;
                color: white;
                font-family: 'Segoe UI', Arial, sans-serif;
                display: flex;
                flex-direction: column;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
                border: 1px solid rgba(255, 255, 255, 0.1);
                z-index: 998;
            }

            /* Adjust map margins for panels */
            #map {
                margin-left: 320px;
                margin-right: 320px;
                width: calc(100% - 640px);
            }

            /* Adjust alert positioning for right panel */
            .alert {
                right: 340px;
            }

            /* Rest of existing panel styles with updated names */
            #transcript-header, #timeline-header {
                padding: 15px;
                border-bottom: 1px solid rgba(255, 255, 255, 0.1);
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            #transcript-header h2, #timeline-header h2 {
                margin: 0;
                font-size: 18px;
                font-weight: 500;
                color: #FFD700;
            }

            #transcript-content, #timeline-content {
                flex: 1;
                overflow-y: auto;
                padding: 15px;
            }

            /* Add animation for transcript entries */
            @keyframes fadeSlideIn {
                from {
                    opacity: 0;
                    transform: translateY(-10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }

            .transcript-entry {
                margin-bottom: 15px;
                padding: 10px;
                background: rgba(255, 215, 0, 0.1);
                border-radius: 6px;
                animation: fadeSlideIn 0.3s ease-out;
                opacity: 1;
                transition: all 0.3s ease;
                border: 1px solid rgba(255, 215, 0, 0.1);
            }

            .transcript-entry:hover {
                background: rgba(255, 215, 0, 0.15);
                transform: translateX(5px);
            }

            .transcript-entry-header {
                display: flex;
                justify-content: space-between;
                margin-bottom: 5px;
                font-size: 12px;
                color: rgba(255, 255, 255, 0.6);
            }

            .force-level {
                display: inline-flex;
                align-items: center;
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 12px;
                font-weight: 500;
                margin-left: 8px;
            }

            .force-level.level-1 {
                background-color: rgba(40, 167, 69, 0.2);
                color: #28a745;
                border: 1px solid rgba(40, 167, 69, 0.3);
            }

            .force-level.level-2 {
                background-color: rgba(255, 193, 7, 0.2);
                color: #ffc107;
                border: 1px solid rgba(255, 193, 7, 0.3);
            }

            .force-level.level-3 {
                background-color: rgba(255, 152, 0, 0.2);
                color: #ff9800;
                border: 1px solid rgba(255, 152, 0, 0.3);
            }

            .force-level.level-4 {
                background-color: rgba(244, 67, 54, 0.2);
                color: #f44336;
                border: 1px solid rgba(244, 67, 54, 0.3);
            }

            .force-level.level-5 {
                background-color: rgba(156, 39, 176, 0.2);
                color: #9c27b0;
                border: 1px solid rgba(156, 39, 176, 0.3);
            }

            /* Add a subtle animation for new force level indicators */
            @keyframes highlight {
                0% { transform: scale(1); }
                50% { transform: scale(1.1); }
                100% { transform: scale(1); }
            }

            .force-level.new {
                animation: highlight 0.5s ease-out;
            }

            .transcript-text {
                color: white;
                font-size: 14px;
                line-height: 1.4;
            }

            .timeline-item {
                position: relative;
                padding-left: 24px;
                padding-bottom: 20px;
                border-left: 2px solid rgba(255, 215, 0, 0.3);
                margin-left: 10px;
            }

            .timeline-item:last-child {
                border-left: none;
            }

            .timeline-item::before {
                content: '';
                position: absolute;
                left: -6px;
                top: 0;
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: #FFD700;
                box-shadow: 0 0 8px rgba(255, 215, 0, 0.5);
            }

            .timeline-item-content {
                background: rgba(255, 215, 0, 0.1);
                padding: 12px;
                border-radius: 6px;
                margin-bottom: 5px;
                transition: all 0.3s ease;
            }

            .timeline-item-content:hover {
                background: rgba(255, 215, 0, 0.2);
                transform: translateX(5px);
            }

            .timeline-time {
                font-size: 12px;
                color: rgba(255, 255, 255, 0.6);
                margin-bottom: 5px;
            }

            .timeline-message {
                color: white;
                font-size: 14px;
            }

            /* Scrollbar styling for transcript */
            #transcript-content::-webkit-scrollbar {
                width: 8px;
            }

            #transcript-content::-webkit-scrollbar-track {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 4px;
            }

            #transcript-content::-webkit-scrollbar-thumb {
                background: rgba(255, 215, 0, 0.3);
                border-radius: 4px;
            }

            #transcript-content::-webkit-scrollbar-thumb:hover {
                background: rgba(255, 215, 0, 0.5);
            }

            /* Add custom marker styles */
            .audio-marker {
                background-color: #00FF00;
                border-radius: 50%;
                border: 2px solid #ffffff;
                box-shadow: 0 0 15px rgba(0, 255, 0, 0.6);
                display: flex;
                align-items: center;
                justify-content: center;
                width: 30px;
                height: 30px;
                font-size: 18px;
                color: #000000;
                animation: glow 2s infinite alternate;
            }

            .audio-marker i {
                margin-top: 2px;
            }

            @keyframes glow {
                from { box-shadow: 0 0 10px rgba(0, 255, 0, 0.6); }
                to { box-shadow: 0 0 20px rgba(0, 255, 0, 0.8); }
            }

            /* Add loading animation styles */
            @keyframes pulse {
                0% { transform: scale(1); }
                50% { transform: scale(1.05); }
                100% { transform: scale(1); }
            }

            .recording-status {
                position: fixed;
                bottom: 20px;
                left: 50%;
                transform: translateX(-50%);
                background-color: rgba(0, 0, 0, 0.85);
                color: white;
                padding: 12px 24px;
                border-radius: 8px;
                font-family: 'Segoe UI', Arial, sans-serif;
                display: flex;
                align-items: center;
                gap: 10px;
                box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
                border: 1px solid rgba(255, 255, 255, 0.1);
                transition: all 0.3s ease;
            }

            .recording-status.recording {
                background-color: rgba(220, 53, 69, 0.9);
                animation: pulse 1.5s infinite;
            }

            .recording-status i {
                font-size: 18px;
            }

            /* Audio marker alert animation */
            @keyframes alertPulse {
                0% { transform: scale(1); box-shadow: 0 0 15px rgba(0, 255, 0, 0.6); }
                50% { transform: scale(1.2); box-shadow: 0 0 30px rgba(255, 0, 0, 0.8); }
                100% { transform: scale(1); box-shadow: 0 0 15px rgba(0, 255, 0, 0.6); }
            }

            .audio-marker.alert-active {
                animation: alertPulse 1s infinite;
            }

            /* Add a tooltip for the audio marker */
            .audio-marker::after {
                content: 'Audio Alert Location';
                position: absolute;
                bottom: 100%;
                left: 50%;
                transform: translateX(-50%);
                background: rgba(0, 0, 0, 0.8);
                color: white;
                padding: 5px 10px;
                border-radius: 4px;
                font-size: 12px;
                white-space: nowrap;
                opacity: 0;
                visibility: hidden;
                transition: all 0.3s ease;
            }

            .audio-marker:hover::after {
                opacity: 1;
                visibility: visible;
                transform: translateX(-50%) translateY(-5px);
            }
        </style>
        """
        self.map.get_root().html.add_child(branca.element.Element(custom_css))
        
        # Add HTML template with dark theme
        html_template = """
        <!DOCTYPE html>
        <html>
            <head>
                <meta charset="utf-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Axon Fusus - Real Time Audio Alerts</title>
                <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.4/css/all.min.css">
                {{ css }}
            </head>
            <body>
                <div id="topbar">
                    <h1><span>Axon Fusus:</span> Real Time Audio Alerts</h1>
                </div>
                <div id="left-panel">
                    <div id="transcript-header">
                        <h2>Live Transcript</h2>
                    </div>
                    <div id="transcript-content">
                        <!-- Transcript entries will be added here -->
                    </div>
                </div>
                <div id="right-panel">
                    <div id="timeline-header">
                        <h2>Recent Alerts</h2>
                    </div>
                    <div id="timeline-content">
                        <!-- Timeline items will be added here -->
                    </div>
                </div>
                <div id="map">
                    {{ map }}
                </div>
                <div id="alert" class="alert">
                    <strong>⚠️</strong> <span id="alert-message"></span>
                    <span class="close-btn" onclick="dismissAlert()">×</span>
                </div>
                <div id="debug-info"></div>
                {{ script }}
                <div id="recording-status" class="recording-status">
                    <i class="fas fa-microphone"></i>
                    <span>Press space to start recording</span>
                </div>
            </body>
        </html>
        """
        self.map.get_root().header.add_child(branca.element.Element(html_template))
        
        # Add JavaScript for alert functionality
        alert_js = """
        <script>
        const MAX_TIMELINE_ITEMS = 50;
        const timelineItems = [];

        function formatTime(date) {
            return date.toLocaleTimeString('en-US', { 
                hour: '2-digit', 
                minute: '2-digit', 
                second: '2-digit' 
            });
        }

        function addTimelineItem(message) {
            const timelineContent = document.getElementById('timeline-content');
            const now = new Date();
            
            // Create new timeline item
            const item = document.createElement('div');
            item.className = 'timeline-item';
            item.innerHTML = `
                <div class="timeline-item-content">
                    <div class="timeline-time">${formatTime(now)}</div>
                    <div class="timeline-message">${message}</div>
                </div>
            `;
            
            // Add to array and DOM
            timelineItems.push(item);
            timelineContent.insertBefore(item, timelineContent.firstChild);
            
            // Remove old items if exceeding max
            if (timelineItems.length > MAX_TIMELINE_ITEMS) {
                const removedItem = timelineItems.shift();
                timelineContent.removeChild(removedItem);
            }
        }

        function updateTranscript() {
            fetch('/get_transcript')
                .then(response => response.json())
                .then(entries => {
                    console.log('Received transcript entries:', entries);
                    const transcriptContent = document.getElementById('transcript-content');
                    if (!transcriptContent) {
                        console.error('Transcript content element not found');
                        return;
                    }
                    
                    const currentEntries = new Set(Array.from(transcriptContent.children).map(el => el.dataset.timestamp));
                    
                    // Reverse entries to show newest first
                    entries.slice().reverse().forEach(entry => {
                        // Only add new entries that don't exist
                        if (!currentEntries.has(entry.timestamp)) {
                            const div = document.createElement('div');
                            div.className = 'transcript-entry';
                            div.dataset.timestamp = entry.timestamp;
                            div.innerHTML = `
                                <div class="transcript-entry-header">
                                    <span>${entry.timestamp}</span>
                                    ${entry.force_level !== null ? 
                                        `<span class="force-level level-${entry.force_level} new">Level ${entry.force_level}</span>` : 
                                        ''}
                                </div>
                                <div class="transcript-text">${entry.text}</div>
                            `;
                            transcriptContent.insertBefore(div, transcriptContent.firstChild);
                            console.log('Added new transcript entry:', entry);
                        }
                    });
                    
                    // Remove old entries that are no longer in the data
                    const validTimestamps = new Set(entries.map(e => e.timestamp));
                    Array.from(transcriptContent.children).forEach(el => {
                        if (!validTimestamps.has(el.dataset.timestamp)) {
                            el.remove();
                        }
                    });
                    
                    // Keep scroll at top for newest entries
                    transcriptContent.scrollTop = 0;
                })
                .catch(error => console.error('Error updating transcript:', error));
        }

        function showAlert(message) {
            const alert = document.getElementById('alert');
            const alertMessage = document.getElementById('alert-message');
            alertMessage.textContent = message;
            alert.style.display = 'block';
            
            // Add to timeline
            addTimelineItem(message);
            
            // Trigger audio marker animation
            const audioMarker = document.querySelector('.audio-marker');
            if (audioMarker) {
                audioMarker.classList.add('alert-active');
                setTimeout(() => {
                    audioMarker.classList.remove('alert-active');
                }, 3000); // Stop animation after 3 seconds
            }
        }

        function dismissAlert() {
            const alert = document.getElementById('alert');
            alert.style.display = 'none';
        }

        // Check for new alerts and update transcript every second
        setInterval(function() {
            fetch('/check_alerts')
                .then(response => response.json())
                .then(data => {
                    if (data.message) {
                        showAlert(data.message);
                    }
                })
                .catch(error => console.error('Error checking alerts:', error));
            
            updateTranscript();
        }, 1000);
        </script>
        """
        self.map.get_root().html.add_child(branca.element.Element(alert_js))
    
    def add_marker(self, lat, lon, popup="", color="red", marker_type=None):
        """Add a marker to the map"""
        if marker_type == "audio":
            # Create custom audio icon HTML
            icon_html = """
            <div class="audio-marker">
                <i class="fas fa-volume-up"></i>
            </div>
            """
            
            # Create custom icon
            icon = folium.DivIcon(
                html=icon_html,
                icon_size=(30, 30),
                icon_anchor=(15, 15)
            )
            
            # Add marker with custom icon
            folium.Marker(
                location=[lat, lon],
                popup=popup,
                icon=icon
            ).add_to(self.map)
        else:
            # Default circle marker
            folium.CircleMarker(
                location=[lat, lon],
                radius=8,
                popup=popup,
                color=color,
                fill=True,
                fill_color=color
            ).add_to(self.map)
    
    def save_map(self):
        """Save the map to HTML file"""
        self.map.save(TEMPLATES_DIR / "map.html")

# Flask routes
@app.route('/')
def show_map():
    return render_template('map.html')

@app.route('/alert/<message>')
def trigger_alert(message):
    latest_alert["message"] = message
    return jsonify({"status": "success", "message": message})

@app.route('/check_alerts')
def check_alerts():
    message = latest_alert["message"]
    latest_alert["message"] = None  # Clear the message after sending
    return jsonify({"message": message})

@app.route('/add_transcript', methods=['POST'])
def add_transcript():
    data = request.get_json()
    if data and 'text' in data and 'force_level' in data:
        entry = {
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'text': data['text'],
            'force_level': data['force_level']
        }
        transcript_entries.append(entry)
        return jsonify({"status": "success"})
    return jsonify({"status": "error", "message": "Invalid data"}), 400

@app.route('/get_transcript')
def get_transcript():
    return jsonify(transcript_entries)

@app.route('/toggle_recording', methods=['POST'])
def toggle_recording():
    global recording_event, recording_thread
    
    if not recording_event.is_set():
        # Start recording
        recording_event.set()
        recording_thread = Thread(target=record_audio)
        recording_thread.start()
        return jsonify({"status": "recording_started"})
    else:
        # Stop recording
        recording_event.clear()
        if recording_thread:
            recording_thread.join()
        return jsonify({"status": "recording_stopped"})

def record_audio():
    """Record audio until space is released"""
    try:
        # Initialize PyAudio
        p = pyaudio.PyAudio()
        
        # Open stream
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        print("\nRecording... Press space again to stop.")
        logger.info("Starting audio recording")
        
        frames = []
        while recording_event.is_set():
            try:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.float32)
                frames.append(audio_data)
            except IOError as e:
                if e.errno == pyaudio.paInputOverflowed:
                    logger.warning("Input buffer overflow, skipping chunk")
                    continue
                else:
                    raise
        
        # Stop and close the stream
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        if frames:
            # Combine all audio chunks
            audio_data = np.concatenate(frames)
            logger.info(f"Recording complete. Total samples: {len(audio_data)}")
            
            # Process the complete recording
            process_recording(audio_data)
        else:
            logger.warning("No audio data recorded")
            
    except Exception as e:
        logger.error(f"Error during recording: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        if 'stream' in locals():
            stream.stop_stream()
            stream.close()
        if 'p' in locals():
            p.terminate()

def start_map_interface(port=5000):
    """Start the Flask web interface."""
    try:
        # Initialize the map
        map_interface = MapInterface()
        # Add the audio marker at the specified coordinates
        map_interface.add_marker(33.64827130544467, -111.89852461418944, 
                              popup="Audio Alert Location",
                              marker_type="audio")
        map_interface.save_map()
        
        # Open the browser in a separate thread
        def open_browser():
            time.sleep(1.5)
            webbrowser.open(f'http://127.0.0.1:{port}')
        
        browser_thread = Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Start server using waitress
        from waitress import serve
        print(f"Starting map interface on port {port}")
        serve(app, host='127.0.0.1', port=port, threads=4)
        
    except Exception as e:
        print(f"Error starting map interface: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        # Initialize the map
        map_interface = MapInterface()
        # Add the audio marker at the specified coordinates
        map_interface.add_marker(33.64827130544467, -111.89852461418944, 
                              popup="Audio Alert Location",
                              marker_type="audio")
        map_interface.save_map()
        
        # Open the browser in a separate thread
        def open_browser():
            time.sleep(1.5)
            webbrowser.open('http://127.0.0.1:5000')
        
        browser_thread = Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        print("Map interface started. Press space in the web interface to start/stop recording.")
        print("Press Ctrl+C to exit.")
        
        # Start server using waitress
        from waitress import serve
        serve(app, host='127.0.0.1', port=5000, threads=4)
            
    except KeyboardInterrupt:
        print("\nShutting down...")
        if recording_event.is_set():
            recording_event.clear()
        if recording_thread:
            recording_thread.join()
        sys.exit(0) 