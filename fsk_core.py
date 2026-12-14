import math
import numpy as np
from scipy import signal

FREQ_0 = 1200.0
FREQ_1 = 1800.0
SYMBOL_DURATION = 0.080  # 80 ms, robust classroom mode
PREAMBLE_BITS = [1, 0] * 16  # 32 alternating bits
SYNC_BITS = [1,1,0,1,0,0,1,1,1,0,0,1,0,1,1,0]  # 0xD396
MAX_PAYLOAD_BYTES = 220


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def bytes_to_bits(data: bytes):
    bits = []
    for b in data:
        bits.extend((b >> shift) & 1 for shift in range(7, -1, -1))
    return bits


def bits_to_bytes(bits):
    if len(bits) % 8:
        raise ValueError("Bit count must be a multiple of 8")
    out = bytearray()
    for i in range(0, len(bits), 8):
        v = 0
        for bit in bits[i:i+8]:
            v = (v << 1) | int(bit)
        out.append(v)
    return bytes(out)


def build_frame(message: str) -> bytes:
    payload = message.encode("utf-8")
    if not payload:
        raise ValueError("Message cannot be empty")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"Message is too long. Maximum UTF-8 payload is {MAX_PAYLOAD_BYTES} bytes.")
    length = len(payload).to_bytes(2, "big")
    body = length + payload
    crc = crc16_ccitt(body).to_bytes(2, "big")
    return body + crc


def build_packet_bits(message: str):
    return PREAMBLE_BITS + SYNC_BITS + bytes_to_bits(build_frame(message))


def generate_fsk_wave(message: str, fs: int = 44100, symbol_duration: float = SYMBOL_DURATION,
                      amplitude: float = 0.75, lead_silence: float = 0.30,
                      tail_silence: float = 0.25):
    bits = build_packet_bits(message)
    n = int(round(fs * symbol_duration))
    # Raised-cosine-ish edge ramp to reduce clicks without hurting symbol identity.
    ramp_n = max(1, int(round(0.004 * fs)))
    edge = np.ones(n, dtype=np.float64)
    if ramp_n * 2 < n:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp_n))
        edge[:ramp_n] = ramp
        edge[-ramp_n:] = ramp[::-1]

    chunks = [np.zeros(int(round(lead_silence * fs)), dtype=np.float64)]
    phase = 0.0
    for bit in bits:
        f = FREQ_1 if bit else FREQ_0
        idx = np.arange(n)
        phase_inc = 2 * np.pi * f / fs
        tone = np.sin(phase + phase_inc * idx)
        phase = (phase + phase_inc * n) % (2 * np.pi)
        chunks.append(amplitude * tone * edge)
    chunks.append(np.zeros(int(round(tail_silence * fs)), dtype=np.float64))
    return np.concatenate(chunks).astype(np.float32), bits


def _bit_errors(a, b):
    return sum(int(x != y) for x, y in zip(a, b))


def _stft_symbol_metrics(x: np.ndarray, fs: int, noise_floor_0=0.0, noise_floor_1=0.0):
    """Return 10 ms-spaced evidence for 1200/1800 Hz.

    Evidence > 0 favors bit 1; evidence < 0 favors bit 0.
    Strength is the combined narrowband energy after learned-floor subtraction.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = np.ravel(x)
    if len(x) < int(fs * 0.1):
        return np.array([]), np.array([]), np.array([])

    # Focus on the FSK band before time/frequency analysis.
    sos = signal.butter(5, [900, 2100], btype="bandpass", fs=fs, output="sos")
    try:
        xbp = signal.sosfiltfilt(sos, x)
    except ValueError:
        xbp = signal.sosfilt(sos, x)

    hop = max(1, int(round(0.010 * fs)))
    win = max(hop * 2, int(round(0.030 * fs)))
    # Keep hop exact by deriving overlap.
    overlap = win - hop
    f, t, z = signal.stft(
        xbp, fs=fs, window="hann", nperseg=win, noverlap=overlap,
        boundary=None, padded=False
    )
    p = np.abs(z) ** 2

    def band_energy(center):
        mask = (f >= center - 70) & (f <= center + 70)
        if not np.any(mask):
            idx = int(np.argmin(np.abs(f-center)))
            return p[idx]
        return p[mask].sum(axis=0)

    e0 = band_energy(FREQ_0)
    e1 = band_energy(FREQ_1)

    # Learned room-noise floors are in the same STFT-energy domain when provided.
    e0 = np.maximum(e0 - float(noise_floor_0), 1e-15)
    e1 = np.maximum(e1 - float(noise_floor_1), 1e-15)

    # Log-ratio is robust to overall amplitude changes.
    evidence = np.log10(e1 + 1e-15) - np.log10(e0 + 1e-15)
    strength = e0 + e1
    return t, evidence, strength


def estimate_noise_profile(x: np.ndarray, fs: int):
    """Estimate narrowband background energy at the two FSK frequencies."""
    _, evidence, strength = _stft_symbol_metrics(x, fs, 0.0, 0.0)
    if len(evidence) == 0:
        return {"e0": 0.0, "e1": 0.0}

    # Recompute raw e0/e1 approximately from ratio + strength is unnecessary;
    # instead use direct STFT for accurate per-frequency floors.
    x = np.asarray(x, dtype=np.float64)
    sos = signal.butter(5, [900, 2100], btype="bandpass", fs=fs, output="sos")
    try:
        xbp = signal.sosfiltfilt(sos, x)
    except ValueError:
        xbp = signal.sosfilt(sos, x)
    hop = max(1, int(round(0.010 * fs)))
    win = max(hop * 2, int(round(0.030 * fs)))
    overlap = win - hop
    f, _, z = signal.stft(xbp, fs=fs, window="hann", nperseg=win, noverlap=overlap, boundary=None, padded=False)
    p = np.abs(z) ** 2

    def be(center):
        mask = (f >= center - 70) & (f <= center + 70)
        if not np.any(mask):
            return p[int(np.argmin(np.abs(f-center)))]
        return p[mask].sum(axis=0)

    e0 = be(FREQ_0)
    e1 = be(FREQ_1)
    # High percentile captures persistent room noise but not rare spikes.
    return {
        "e0": float(np.percentile(e0, 75)) if len(e0) else 0.0,
        "e1": float(np.percentile(e1, 75)) if len(e1) else 0.0,
    }


def _aggregate_symbols(evidence, strength, phase, frames_per_symbol=8):
    bits = []
    conf = []
    st = []
    i = phase
    while i + frames_per_symbol <= len(evidence):
        ev = evidence[i:i+frames_per_symbol]
        ss = strength[i:i+frames_per_symbol]
        # Trim one frame at each edge to reduce transition contamination.
        core = ev[1:-1] if frames_per_symbol >= 5 else ev
        score = float(np.median(core))
        bits.append(1 if score >= 0 else 0)
        conf.append(abs(score))
        st.append(float(np.median(ss)))
        i += frames_per_symbol
    return bits, np.asarray(conf), np.asarray(st)


def _find_sync(bits, conf, strength, max_preamble_errors=8, max_sync_errors=2):
    plen = len(PREAMBLE_BITS)
    slen = len(SYNC_BITS)
    need = plen + slen
    best = None
    for start in range(0, len(bits) - need + 1):
        pre = bits[start:start+plen]
        syn = bits[start+plen:start+need]
        pe = _bit_errors(pre, PREAMBLE_BITS)
        se = _bit_errors(syn, SYNC_BITS)
        if pe <= max_preamble_errors and se <= max_sync_errors:
            c = float(np.mean(conf[start:start+need])) if len(conf) else 0.0
            s = float(np.median(strength[start:start+need])) if len(strength) else 0.0
            # Prefer low errors; confidence only breaks ties.
            score = -(pe * 3 + se * 5) + min(c, 4.0) + 0.05 * math.log10(s + 1e-15)
            if best is None or score > best[0]:
                best = (score, start, pe, se)
    return best


def decode_audio(x: np.ndarray, fs: int = 44100, noise_profile=None):
    """Decode one or more FSK packets from recorded audio.

    Returns a dict with status, messages, diagnostics, and bit preview.
    status: 'ok', 'waiting', or 'no_signal'.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = np.ravel(x)
    if len(x) < int(fs * 1.0):
        return {"status": "waiting", "messages": [], "detail": "Need more audio.", "bits": "", "quality": 0}

    nf0 = (noise_profile or {}).get("e0", 0.0)
    nf1 = (noise_profile or {}).get("e1", 0.0)
    _, evidence, strength = _stft_symbol_metrics(x, fs, nf0, nf1)
    if len(evidence) < 80:
        return {"status": "waiting", "messages": [], "detail": "Need more audio.", "bits": "", "quality": 0}

    # Reject very low overall signal energy relative to numeric floor.
    if float(np.percentile(strength, 95)) < 1e-10:
        return {"status": "no_signal", "messages": [], "detail": "No usable FSK tone detected.", "bits": "", "quality": 0}

    frames_per_symbol = max(4, int(round(SYMBOL_DURATION / 0.010)))
    candidates = []
    for phase in range(frames_per_symbol):
        bits, conf, st = _aggregate_symbols(evidence, strength, phase, frames_per_symbol)
        sync = _find_sync(bits, conf, st)
        if sync is not None:
            candidates.append((sync[0], phase, bits, conf, st, sync))

    if not candidates:
        return {"status": "no_signal", "messages": [], "detail": "No valid preamble/sync pattern found yet.", "bits": "", "quality": 0}

    candidates.sort(key=lambda q: q[0], reverse=True)
    _, phase, bits, conf, st, sync = candidates[0]
    _, start, pe, se = sync
    cursor = start + len(PREAMBLE_BITS) + len(SYNC_BITS)

    messages = []
    packet_results = []
    bit_preview = ''.join(str(b) for b in bits[max(0, start): min(len(bits), start+160)])

    # Parse packet at the strongest sync. Additional packets can be found by continuing.
    search_from = start
    while search_from < len(bits):
        local = _find_sync(bits[search_from:], conf[search_from:], st[search_from:])
        if local is None:
            break
        _, rel_start, pe, se = local
        pstart = search_from + rel_start
        cursor = pstart + len(PREAMBLE_BITS) + len(SYNC_BITS)

        if cursor + 16 > len(bits):
            return {
                "status": "waiting", "messages": messages,
                "detail": "Packet start detected; waiting for length field.",
                "bits": bit_preview, "quality": max(0, min(100, int(100 - pe*2 - se*5)))
            }
        length_bytes = bits_to_bytes(bits[cursor:cursor+16])
        payload_len = int.from_bytes(length_bytes, "big")
        if payload_len <= 0 or payload_len > MAX_PAYLOAD_BYTES:
            packet_results.append({"ok": False, "reason": f"Invalid payload length {payload_len}"})
            search_from = pstart + 1
            continue

        total_data_bits = 16 + payload_len * 8 + 16
        if cursor + total_data_bits > len(bits):
            return {
                "status": "waiting", "messages": messages,
                "detail": f"Receiving packet ({payload_len} payload bytes expected)…",
                "bits": bit_preview, "quality": max(0, min(100, int(100 - pe*2 - se*5)))
            }

        frame = bits_to_bytes(bits[cursor:cursor+total_data_bits])
        body = frame[:-2]
        got_crc = int.from_bytes(frame[-2:], "big")
        calc_crc = crc16_ccitt(body)
        payload = body[2:]
        crc_ok = got_crc == calc_crc

        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            text = payload.decode("utf-8", errors="replace")
            crc_ok = False

        # Quality combines preamble/sync accuracy and symbol confidence.
        end_symbol = cursor + total_data_bits
        local_conf = conf[pstart:min(end_symbol, len(conf))]
        mean_conf = float(np.mean(np.clip(local_conf, 0, 2.0))) if len(local_conf) else 0.0
        quality = int(np.clip(65 + mean_conf * 18 - pe*1.5 - se*4, 0, 100))
        packet_results.append({
            "ok": crc_ok, "text": text, "payload_len": payload_len,
            "crc_received": got_crc, "crc_calculated": calc_crc,
            "quality": quality, "preamble_errors": pe, "sync_errors": se,
            "phase": phase,
        })
        if crc_ok:
            messages.append(text)

        search_from = cursor + total_data_bits

    ok_packets = [p for p in packet_results if p.get("ok")]
    if ok_packets:
        q = max(p["quality"] for p in ok_packets)
        return {
            "status": "ok", "messages": messages, "packets": packet_results,
            "detail": "Valid packet received (CRC passed).", "bits": bit_preview,
            "quality": q,
        }

    return {
        "status": "no_signal", "messages": [], "packets": packet_results,
        "detail": "A packet-like signal was found, but CRC validation failed.",
        "bits": bit_preview, "quality": 0,
    }
