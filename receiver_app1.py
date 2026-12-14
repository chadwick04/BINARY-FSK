import sys
import time
import queue
import threading
from collections import deque

import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QPlainTextEdit, QProgressBar, QMessageBox,
    QGroupBox, QGridLayout, QFileDialog, QScrollArea
)

from fsk_core import decode_audio, estimate_noise_profile, FREQ_0, FREQ_1, SYMBOL_DURATION

DEFAULT_FS = 48000
MAX_RECORD_SECONDS = 210


class DecodeWorker(QThread):
    finished_result = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, audio, fs, noise_profile=None, parent=None):
        super().__init__(parent)
        self.audio = np.asarray(audio, dtype=np.float32).copy()
        self.fs = int(fs)
        self.noise_profile = noise_profile

    def run(self):
        try:
            result = decode_audio(self.audio, self.fs, self.noise_profile)
            self.finished_result.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class NoiseWorker(QThread):
    finished_profile = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, device_index, fs, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self.fs = int(fs)

    def run(self):
        try:
            seconds = 2.0
            rec = sd.rec(
                int(self.fs * seconds), samplerate=self.fs, channels=1,
                dtype='float32', device=self.device_index
            )
            sd.wait()
            x = np.ravel(rec)
            profile = estimate_noise_profile(x, self.fs)
            # Include a simple RMS value for display only.
            profile['rms'] = float(np.sqrt(np.mean(x * x) + 1e-15))
            self.finished_profile.emit(profile)
        except Exception as exc:
            self.failed.emit(str(exc))


class ReceiverWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Noise-Resistant FSK Data Receiver')
        self.resize(1080, 820)
        self.setMinimumSize(900, 680)

        self.stream = None
        self.recording = False
        self.audio_queue = queue.Queue()
        self.audio_chunks = deque()
        self.total_samples = 0
        self.last_level = 0.0
        self.lock = threading.Lock()
        self.noise_profile = None
        self.sample_rate = DEFAULT_FS
        self.decode_worker = None
        self.noise_worker = None

        self._build_ui()
        self._refresh_microphones()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._ui_tick)
        self.timer.start(100)

    def _build_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        root = QWidget()
        root.setObjectName("appRoot")
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        main = QVBoxLayout(root)
        main.setContentsMargins(28, 24, 28, 24)
        main.setSpacing(16)

        header = QHBoxLayout()
        heading = QVBoxLayout()
        title = QLabel("Audio Data Receiver")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Receive and decode messages transmitted through audio tones.")
        subtitle.setObjectName("mutedText")
        heading.addWidget(title)
        heading.addWidget(subtitle)
        header.addLayout(heading)
        header.addStretch(1)
        self.status_label = QLabel("●  READY")
        self.status_label.setObjectName("statusPill")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignVCenter)
        main.addLayout(header)

        info = QLabel(
            f"TRANSMISSION SETTINGS     {int(FREQ_0)} Hz = bit 0     ·     "
            f"{int(FREQ_1)} Hz = bit 1     ·     {int(SYMBOL_DURATION * 1000)} ms per bit"
        )
        info.setObjectName("infoBanner")
        main.addWidget(info)

        top = QHBoxLayout()
        top.setSpacing(14)
        setup = QGroupBox("Microphone setup")
        setup.setObjectName("panel")
        grid = QGridLayout(setup)
        grid.setContentsMargins(18, 22, 18, 18)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(12)
        grid.addWidget(QLabel("Input device"), 0, 0)
        self.mic_combo = QComboBox()
        self.mic_combo.setMinimumHeight(38)
        grid.addWidget(self.mic_combo, 0, 1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("secondaryButton")
        grid.addWidget(self.refresh_btn, 0, 2)
        self.refresh_btn.clicked.connect(self._refresh_microphones)
        self.calibrate_btn = QPushButton("Learn room noise · 2 sec")
        self.calibrate_btn.setObjectName("secondaryButton")
        self.calibrate_btn.clicked.connect(self._calibrate_noise)
        grid.addWidget(self.calibrate_btn, 1, 0, 1, 2)
        self.noise_label = QLabel("Noise profile not learned · optional")
        self.noise_label.setObjectName("mutedText")
        grid.addWidget(self.noise_label, 1, 2)
        top.addWidget(setup, 3)

        stats = QGroupBox("Recording monitor")
        stats.setObjectName("panel")
        sg = QGridLayout(stats)
        sg.setContentsMargins(18, 22, 18, 18)
        sg.setVerticalSpacing(10)
        sg.addWidget(QLabel("Recording time"), 0, 0)
        self.time_label = QLabel("0.0 s")
        self.time_label.setObjectName("metricValue")
        sg.addWidget(self.time_label, 0, 1)
        sg.addWidget(QLabel("Microphone level"), 1, 0)
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        sg.addWidget(self.level_bar, 1, 1)
        sg.addWidget(QLabel("Packet quality"), 2, 0)
        self.quality_bar = QProgressBar()
        self.quality_bar.setRange(0, 100)
        self.quality_bar.setValue(0)
        sg.addWidget(self.quality_bar, 2, 1)
        top.addWidget(stats, 2)
        main.addLayout(top)

        controls = QGroupBox("Receive message")
        controls.setObjectName("panel")
        ch = QHBoxLayout(controls)
        ch.setContentsMargins(16, 20, 16, 16)
        ch.setSpacing(10)
        self.start_btn = QPushButton("Start listening")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setMinimumHeight(46)
        self.start_btn.clicked.connect(self._start_recording)
        self.stop_btn = QPushButton("Stop & decode")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setMinimumHeight(46)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_and_decode)
        self.wav_btn = QPushButton("Open WAV file")
        self.wav_btn.setObjectName("secondaryButton")
        self.wav_btn.setMinimumHeight(46)
        self.wav_btn.clicked.connect(self._open_wav)
        self.clear_btn = QPushButton("Clear results")
        self.clear_btn.setObjectName("secondaryButton")
        self.clear_btn.setMinimumHeight(46)
        self.clear_btn.clicked.connect(self._clear)
        ch.addWidget(self.start_btn, 2)
        ch.addWidget(self.stop_btn, 2)
        ch.addWidget(self.wav_btn, 1)
        ch.addWidget(self.clear_btn, 1)
        main.addWidget(controls)

        result_box = QGroupBox("Decoded output")
        result_box.setObjectName("panel")
        rv = QGridLayout(result_box)
        rv.setContentsMargins(18, 22, 18, 18)
        rv.setHorizontalSpacing(14)
        rv.setVerticalSpacing(8)
        rv.addWidget(QLabel("Received message"), 0, 0, 1, 2)
        self.message_output = QPlainTextEdit()
        self.message_output.setReadOnly(True)
        self.message_output.setPlaceholderText("Your decoded message will appear here after a valid packet passes CRC.")
        self.message_output.setMinimumHeight(135)
        rv.addWidget(self.message_output, 1, 0, 1, 2)
        rv.addWidget(QLabel("Detected bits"), 2, 0)
        rv.addWidget(QLabel("Decoder diagnostics"), 2, 1)
        self.bits_output = QPlainTextEdit()
        self.bits_output.setReadOnly(True)
        self.bits_output.setPlaceholderText("Detected bit sequence")
        self.bits_output.setMaximumHeight(110)
        self.detail_output = QPlainTextEdit()
        self.detail_output.setReadOnly(True)
        self.detail_output.setPlaceholderText("Packet synchronization, quality and CRC information")
        self.detail_output.setMaximumHeight(110)
        rv.addWidget(self.bits_output, 3, 0)
        rv.addWidget(self.detail_output, 3, 1)
        main.addWidget(result_box)

        note = QLabel("TIP  Keep the phone speaker approximately 20–80 cm from the microphone. Use a strong volume without distortion. Learn room noise before transmission when steady background noise is present.")
        note.setObjectName("mutedText")
        note.setWordWrap(True)
        main.addWidget(note)
        main.addStretch(1)

        self.setStyleSheet("""
            QWidget#appRoot { background: #f4f7fb; color: #243247; font-family: 'Segoe UI', Arial; font-size: 10pt; }
            QLabel { color: #344256; }
            QLabel#pageTitle { color: #172b4d; font-size: 25pt; font-weight: 700; }
            QLabel#mutedText { color: #718096; font-size: 9pt; }
            QLabel#infoBanner { background: #eaf2ff; color: #315b96; border: 1px solid #d8e6fb; border-radius: 8px; padding: 12px 15px; font-weight: 600; }
            QLabel#statusPill { background: #e7f6ed; color: #247348; border: 1px solid #ccebd8; border-radius: 15px; padding: 8px 15px; font-weight: 700; min-width: 110px; }
            QLabel#metricValue { color: #1d4ed8; font-size: 14pt; font-weight: 700; }
            QGroupBox#panel { background: #ffffff; border: 1px solid #e1e8f0; border-radius: 12px; margin-top: 10px; padding-top: 8px; font-weight: 700; color: #263b59; }
            QGroupBox#panel::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }
            QPushButton { border: 1px solid #d6deea; border-radius: 8px; padding: 10px 14px; font-weight: 600; }
            QPushButton#primaryButton { background: #2563eb; color: white; border: 1px solid #2563eb; }
            QPushButton#primaryButton:hover { background: #1d4ed8; }
            QPushButton#stopButton { background: #fff1f0; color: #b42318; border: 1px solid #f3c5c1; }
            QPushButton#stopButton:disabled { background: #f4f5f7; color: #a0a8b4; }
            QPushButton#secondaryButton { background: #ffffff; color: #344256; }
            QPushButton#secondaryButton:hover { background: #f0f5fc; }
            QPushButton:disabled { color: #a0a8b4; background: #f3f5f8; }
            QComboBox, QPlainTextEdit { background: #ffffff; color: #243247; border: 1px solid #dbe3ed; border-radius: 7px; padding: 8px; selection-background-color: #bfdbfe; }
            QPlainTextEdit { font-size: 10pt; }
            QComboBox QAbstractItemView { background: #ffffff; color: #243247; selection-background-color: #dbeafe; }
            QComboBox:focus, QPlainTextEdit:focus { border: 1px solid #7aa7f7; }
            QProgressBar { background: #edf1f6; border: none; border-radius: 5px; min-height: 12px; text-align: center; color: #344256; }
            QProgressBar::chunk { background: #4f8df7; border-radius: 5px; }
        """)

    def _refresh_microphones(self):
        self.mic_combo.clear()
        try:
            devices = sd.query_devices()
            default_in = sd.default.device[0] if sd.default.device else -1
            selected = 0
            count = 0
            for i, dev in enumerate(devices):
                if int(dev.get('max_input_channels', 0)) > 0:
                    self.mic_combo.addItem(f'{i}: {dev["name"]}', i)
                    if i == default_in:
                        selected = count
                    count += 1
            if self.mic_combo.count() == 0:
                self.mic_combo.addItem('No microphone detected', -1)
            else:
                self.mic_combo.setCurrentIndex(selected)
        except Exception as exc:
            self.mic_combo.addItem(f'Error: {exc}', -1)

    def _selected_device(self):
        data = self.mic_combo.currentData()
        return int(data) if data is not None else -1

    def _device_sample_rate(self, device):
        try:
            info = sd.query_devices(device)
            fs = int(round(float(info.get('default_samplerate', DEFAULT_FS))))
            if fs < 16000 or fs > 192000:
                fs = DEFAULT_FS
            return fs
        except Exception:
            return DEFAULT_FS

    def _calibrate_noise(self):
        if self.recording:
            QMessageBox.information(self, 'Stop listening first', 'Stop the current recording before learning room noise.')
            return
        device = self._selected_device()
        if device < 0:
            QMessageBox.warning(self, 'Microphone', 'No usable microphone is selected.')
            return
        self.calibrate_btn.setEnabled(False)
        self.status_label.setText('LEARNING ROOM NOISE — do not play FSK now')
        self.sample_rate = self._device_sample_rate(device)
        self.noise_worker = NoiseWorker(device, self.sample_rate, self)
        self.noise_worker.finished_profile.connect(self._noise_done)
        self.noise_worker.failed.connect(self._noise_failed)
        self.noise_worker.start()

    def _noise_done(self, profile):
        self.noise_profile = profile
        self.noise_label.setText(f'Noise profile learned (RMS {profile.get("rms", 0):.4f})')
        self.status_label.setText('READY')
        self.calibrate_btn.setEnabled(True)

    def _noise_failed(self, message):
        self.calibrate_btn.setEnabled(True)
        self.status_label.setText('READY')
        QMessageBox.critical(self, 'Noise calibration error', message)

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.recording:
            return
        if status:
            pass
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-15))
        with self.lock:
            self.last_level = rms
        try:
            self.audio_queue.put_nowait(mono)
        except queue.Full:
            pass

    def _start_recording(self):
        if self.recording:
            return
        device = self._selected_device()
        if device < 0:
            QMessageBox.warning(self, 'Microphone', 'No usable microphone is selected.')
            return

        self._reset_audio()
        self.message_output.clear()
        self.bits_output.clear()
        self.detail_output.clear()
        self.quality_bar.setValue(0)

        try:
            self.sample_rate = self._device_sample_rate(device)
            self.stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype='float32',
                device=device, blocksize=2048, callback=self._audio_callback
            )
            self.recording = True
            self.stream.start()
        except Exception as exc:
            self.recording = False
            self.stream = None
            QMessageBox.critical(self, 'Microphone error', str(exc))
            return

        self.status_label.setText('LISTENING — send the message from your phone now')
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.mic_combo.setEnabled(False)
        self.refresh_btn.setEnabled(False)
        self.calibrate_btn.setEnabled(False)
        self.wav_btn.setEnabled(False)

    def _open_wav(self):
        if self.recording:
            QMessageBox.information(self, 'Stop listening first', 'Stop the current microphone recording before opening a WAV file.')
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Open FSK WAV recording', '', 'WAV audio (*.wav)')
        if not path:
            return
        try:
            fs, data = wavfile.read(path)
            x = np.asarray(data)
            if x.ndim > 1:
                x = x.astype(np.float64).mean(axis=1)
            if np.issubdtype(x.dtype, np.integer):
                info = np.iinfo(x.dtype)
                scale = max(abs(info.min), abs(info.max))
                x = x.astype(np.float32) / float(scale)
            else:
                x = x.astype(np.float32)
            self.status_label.setText('DECODING WAV…')
            self.start_btn.setEnabled(False)
            self.wav_btn.setEnabled(False)
            self.decode_worker = DecodeWorker(x, int(fs), None, self)
            self.decode_worker.finished_result.connect(self._decode_done)
            self.decode_worker.failed.connect(self._decode_failed)
            self.decode_worker.start()
        except Exception as exc:
            self._restore_controls()
            QMessageBox.critical(self, 'WAV error', str(exc))

    def _stop_stream(self):
        self.recording = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self._drain_audio_queue()

    def _stop_and_decode(self):
        if not self.recording:
            return
        self._stop_stream()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.status_label.setText('DECODING…')

        if self.total_samples < self.sample_rate:
            self._restore_controls()
            self.status_label.setText('READY')
            QMessageBox.information(self, 'Recording too short', 'Record at least one second of audio.')
            return

        audio = np.concatenate(list(self.audio_chunks)) if self.audio_chunks else np.array([], dtype=np.float32)
        self.decode_worker = DecodeWorker(audio, self.sample_rate, self.noise_profile, self)
        self.decode_worker.finished_result.connect(self._decode_done)
        self.decode_worker.failed.connect(self._decode_failed)
        self.decode_worker.start()

    def _decode_done(self, result):
        self._restore_controls()
        self.quality_bar.setValue(int(result.get('quality', 0)))
        self.bits_output.setPlainText(result.get('bits', ''))
        audio = np.concatenate(list(self.audio_chunks)) if self.audio_chunks else np.array([], dtype=np.float32)
        if audio.size:
            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            peak = float(np.max(np.abs(audio)))
            signal_stats = f"Recorded audio: {audio.size / self.sample_rate:.2f} s | RMS {rms:.5f} | peak {peak:.5f} | sample rate {self.sample_rate} Hz"
        else:
            signal_stats = "Audio statistics unavailable (WAV decoding or empty recording)."
        self.detail_output.setPlainText(result.get('detail', '') + "\n" + signal_stats)

        messages = result.get('messages') or []
        if result.get('status') == 'ok' and messages:
            self.status_label.setText('MESSAGE RECEIVED — CRC PASSED')
            self.message_output.setPlainText('\n'.join(messages))
            packets = result.get('packets', [])
            details = [result.get('detail', '')]
            for i, p in enumerate(packets, 1):
                if p.get('ok'):
                    details.append(
                        f'Packet {i}: {p.get("payload_len")} bytes, quality {p.get("quality")}%, '
                        f'CRC received 0x{p.get("crc_received",0):04X}, calculated 0x{p.get("crc_calculated",0):04X}.'
                    )
                else:
                    details.append(f'Packet {i}: rejected — {p.get("reason", "CRC failed")}.')
            self.detail_output.setPlainText('\n'.join(details))
        elif result.get('status') == 'waiting':
            self.status_label.setText('INCOMPLETE MESSAGE')
            self.message_output.setPlainText('The transmission appears incomplete. Start again and let the phone finish before pressing Stop & Decode.')
        else:
            self.status_label.setText('NO VALID PACKET')
            detail = result.get('detail', 'Decoder did not find a valid packet.')
            # Surface the decoder's actual reason instead of showing only a generic failure.
            self.message_output.setPlainText(
                'No valid FSK message was recovered.\n\n'
                f'Decoder report: {detail}\n\n'
                'Check that the microphone level moves while the phone transmits. '
                'For the first test, do not run room-noise calibration. Keep the phone '
                '20–40 cm from the microphone, use high but undistorted speaker volume, '
                'and press Stop & Decode only after the transmitter says Finished.'
            )

    def _decode_failed(self, message):
        self._restore_controls()
        self.status_label.setText('DECODER ERROR')
        QMessageBox.critical(self, 'Decode error', message)

    def _restore_controls(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.mic_combo.setEnabled(True)
        self.refresh_btn.setEnabled(True)
        self.calibrate_btn.setEnabled(True)
        self.wav_btn.setEnabled(True)

    def _drain_audio_queue(self):
        while True:
            try:
                chunk = self.audio_queue.get_nowait()
            except queue.Empty:
                break
            self.audio_chunks.append(chunk)
            self.total_samples += len(chunk)

        max_samples = int(MAX_RECORD_SECONDS * self.sample_rate)
        while self.total_samples > max_samples and self.audio_chunks:
            old = self.audio_chunks.popleft()
            self.total_samples -= len(old)

    def _ui_tick(self):
        self._drain_audio_queue()
        seconds = self.total_samples / self.sample_rate
        self.time_label.setText(f'{seconds:.1f} s')
        with self.lock:
            rms = self.last_level
        # Log-ish meter so normal microphone levels are visible.
        level = int(np.clip((20 * np.log10(rms + 1e-6) + 60) * (100 / 60), 0, 100))
        self.level_bar.setValue(level)

        if self.recording and seconds >= MAX_RECORD_SECONDS:
            self.status_label.setText('MAX RECORDING REACHED — decoding')
            self._stop_and_decode()

    def _reset_audio(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        self.audio_chunks.clear()
        self.total_samples = 0
        with self.lock:
            self.last_level = 0.0
        self.time_label.setText('0.0 s')
        self.level_bar.setValue(0)

    def _clear(self):
        if self.recording:
            self._stop_stream()
            self._restore_controls()
        self._reset_audio()
        self.message_output.clear()
        self.bits_output.clear()
        self.detail_output.clear()
        self.quality_bar.setValue(0)
        self.status_label.setText('READY')

    def closeEvent(self, event):
        self._stop_stream()
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = ReceiverWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
