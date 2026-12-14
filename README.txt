AUDIO DATA RECEIVER - CLEAN LIGHT UI

Files:
- receiver_app.py : redesigned PyQt6 receiver interface and application logic
- fsk_core.py     : original BFSK packet generation/decoding core (unchanged)

Requirements:
    pip install numpy scipy sounddevice PyQt6

Run:
    python receiver_app.py

Usage:
1. Select the microphone input.
2. Optionally click Learn room noise and wait for calibration to finish.
3. Click Start listening.
4. Send the message from the phone transmitter.
5. Click Stop & decode after the phone finishes.
6. Read the received message and CRC/decoder diagnostics.

You can also use Open WAV file to decode a saved WAV recording.

Note: The receiver records audio and decodes it after Stop & decode; it is not a live streaming decoder. The signal-processing and packet-decoding core has not been changed.
