#!/usr/bin/env python3
"""ATVV BLE microphone bridge for Chromecast with Google TV remote on BlueZ.

The remote's voice key streams 16kHz IMA-ADPCM audio over a private ATVV GATT
service (ab5e0001-...). This bridge subscribes to the control/audio
characteristics via BlueZ D-Bus and decodes each hold-to-talk utterance into a
WAV file, printing one line per utterance for voice-input daemon:

    UTTERANCE<TAB>/path/to.wav<TAB>duration_seconds<TAB>frames

Requirements: python3-dbus, python3-gi, a connected/trusted remote (BLE HID).
"""
import argparse
import math
import os
import struct
import sys
import time
import wave

import dbus
import dbus.mainloop.glib
from gi.repository import GLib

STEP_TABLE = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024,
    3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623,
    27086, 29794, 32767,
]
INDEX_TABLE = [-1, -1, -1, -1, 2, 4, 6, 8]

ATVV_SERVICE = "ab5e0001-5a21-4f05-bc7d-af01f617b664"
ATVV_TRANSMIT = "ab5e0002-5a21-4f05-bc7d-af01f617b664"
ATVV_AUDIO = "ab5e0003-5a21-4f05-bc7d-af01f617b664"
ATVV_CONTROL = "ab5e0004-5a21-4f05-bc7d-af01f617b664"


class AdpcmDecoder:
    def __init__(self):
        self.predictor = 0
        self.step_index = 0

    def reset(self, predictor=0, step_index=0):
        self.predictor = max(-32768, min(32767, predictor))
        self.step_index = max(0, min(88, step_index))

    def _nibble(self, nibble):
        step = STEP_TABLE[self.step_index]
        diff = step >> 3
        if nibble & 1:
            diff += step >> 2
        if nibble & 2:
            diff += step >> 1
        if nibble & 4:
            diff += step
        if nibble & 8:
            self.predictor -= diff
        else:
            self.predictor += diff
        self.predictor = max(-32768, min(32767, self.predictor))
        self.step_index = max(0, min(88, self.step_index + INDEX_TABLE[nibble & 7]))
        return self.predictor

    def decode(self, data):
        out = []
        for b in data:
            out.append(self._nibble((b >> 4) & 0x0F))
            out.append(self._nibble(b & 0x0F))
        return out


def log(msg):
    print("ATVV %s" % msg, file=sys.stderr, flush=True)


def find_device_path(bus, mac):
    dev = "/org/bluez/hci0/dev_" + mac.upper().replace(":", "_")
    obj = bus.get_object("org.bluez", dev)
    props = dbus.Interface(obj, "org.freedesktop.DBus.Properties")
    if not bool(props.Get("org.bluez.Device1", "Connected")):
        raise RuntimeError("device %s is not connected" % mac)
    return dev


def find_characteristics(bus, dev_path):
    """Locate ATVV characteristic object paths via BlueZ ObjectManager."""
    om_obj = bus.get_object("org.bluez", "/")
    om = dbus.Interface(om_obj, "org.freedesktop.DBus.ObjectManager")
    objects = om.GetManagedObjects()
    found = {}
    for path, ifaces in objects.items():
        if "org.bluez.GattCharacteristic1" not in ifaces:
            continue
        if not str(path).startswith(dev_path + "/"):
            continue
        uuid = str(ifaces["org.bluez.GattCharacteristic1"].get("UUID", "")).lower()
        if uuid in (ATVV_TRANSMIT, ATVV_AUDIO, ATVV_CONTROL):
            found[uuid] = str(path)
    if len(found) != 3:
        raise RuntimeError("ATVV characteristics not found (got %d/3)" % len(found))
    return found


class Bridge:
    def __init__(self, bus, mac, out_dir, max_seconds=60.0):
        self.bus = bus
        self.mac = mac
        self.out_dir = out_dir
        self.max_samples = int(max_seconds * 16000)
        self.loop = GLib.MainLoop()
        self.sample_rate = 16000
        self.frame_size = 247
        self.version = 0x0100
        self.codec = 2
        self.caps = None
        self.mic_open = False
        self.streaming = False
        self.session_id = 0
        self.pending = bytearray()
        self.samples = []
        self.frames = 0
        self.sync = None
        self.decoder = AdpcmDecoder()
        self.tx_iface = None
        self.utterance_index = 0
        self.active_chars = []

    def start(self):
        dev_path = find_device_path(self.bus, self.mac)
        chars = find_characteristics(self.bus, dev_path)
        self.tx_iface = dbus.Interface(
            self.bus.get_object("org.bluez", chars[ATVV_TRANSMIT]),
            "org.bluez.GattCharacteristic1",
        )
        audio_iface = dbus.Interface(
            self.bus.get_object("org.bluez", chars[ATVV_AUDIO]),
            "org.bluez.GattCharacteristic1",
        )
        ctrl_iface = dbus.Interface(
            self.bus.get_object("org.bluez", chars[ATVV_CONTROL]),
            "org.bluez.GattCharacteristic1",
        )
        self.bus.add_signal_receiver(
            self.on_ctrl,
            dbus_interface="org.freedesktop.DBus.Properties",
            signal_name="PropertiesChanged",
            path=chars[ATVV_CONTROL],
        )
        self.bus.add_signal_receiver(
            self.on_audio,
            dbus_interface="org.freedesktop.DBus.Properties",
            signal_name="PropertiesChanged",
            path=chars[ATVV_AUDIO],
        )
        audio_iface.StartNotify()
        ctrl_iface.StartNotify()
        time.sleep(0.25)
        self.write_tx([0x0A, 0x01, 0x00, 0x00, 0x03, 0x03], "caps-request")
        os.makedirs(self.out_dir, exist_ok=True)
        log("listening on %s (ATVV 16k ADPCM)" % self.mac)

    def write_tx(self, data, label=""):
        try:
            self.tx_iface.WriteValue(
                dbus.Array([dbus.Byte(b) for b in data], signature="y"),
                dbus.Dictionary({}, signature="sv"),
            )
            log("TX %s %s" % (label, bytes(data).hex(" ")))
        except Exception as e:  # noqa: BLE001
            log("WriteValue error (%s): %s" % (label, e))

    @staticmethod
    def parse_caps(data):
        if len(data) < 7 or data[0] != 0x0B:
            return None
        version = (data[1] << 8) | data[2]
        if version >= 0x0100:
            codecs = data[3]
            interaction = data[4]
            if codecs == 0 and len(data) >= 9 and (data[4] & 0x03) != 0:
                codecs = data[4]
                interaction = 0x03
        else:
            if len(data) < 9:
                return None
            codecs = data[4]
            interaction = 0
        frame_size = (data[5] << 8) | data[6]
        if frame_size == 0:
            frame_size = 120
        codec = 0x02 if (codecs & 0x02) else 0x01
        return {
            "version": version,
            "codecs": codecs,
            "interaction": interaction,
            "frame_size": frame_size,
            "codec": codec,
            "sample_rate": 16000 if codec == 2 else 8000,
        }

    def on_ctrl(self, _iface, changed, _invalidated):
        if "Value" not in changed:
            return
        data = bytes(bytearray(changed["Value"]))
        if not data:
            return
        op = data[0]
        if op == 0x0B:
            caps = self.parse_caps(data)
            if caps:
                self.caps = caps
                self.frame_size = caps["frame_size"]
                self.sample_rate = caps["sample_rate"]
                self.codec = caps["codec"]
                self.version = caps["version"]
                log(
                    "CAPS version=0x%04x frame=%d codec=%d sr=%d"
                    % (caps["version"], caps["frame_size"], caps["codec"], caps["sample_rate"])
                )
        elif op == 0x08:
            log("MIC_OPEN_REQUEST")
            self.write_tx([0x0C, 0x00], "mic-open")
            self.mic_open = True
        elif op == 0x04 and len(data) >= 4:
            interaction, codec, session = data[1], data[2], data[3]
            if interaction == 0 and session == 0:
                log("STREAM_START echo")
                return
            log("STREAM_START interaction=%d codec=%d session=%d" % (interaction, codec, session))
            print("ATVV_START\t%d" % session, flush=True)
            if codec in (1, 2):
                self.codec = codec
                self.sample_rate = 16000 if codec == 2 else 8000
            self.session_id = session
            self.streaming = True
            self.pending.clear()
            self.samples = []
            self.frames = 0
            self.sync = None
            self.decoder.reset()
            if not self.mic_open:
                self.write_tx([0x0C, 0x00], "mic-open-on-stream")
                self.mic_open = True
        elif op == 0x0A and len(data) >= 7:
            bits = (data[4] << 8) | data[5]
            predictor = bits - 65536 if bits & 0x8000 else bits
            step_index = data[6]
            log("SYNC predictor=%d step=%d" % (predictor, step_index))
            self.pending.clear()
            self.decoder.reset(predictor, step_index)
            self.sync = (predictor, step_index)
        elif op == 0x00:
            if self.streaming:
                log("STREAM_STOP session=%d" % (self.session_id,))
                self.finish_utterance()
            self.streaming = False
            if self.mic_open:
                self.write_tx([0x0D, self.session_id & 0xFF], "mic-close")
                self.mic_open = False
        else:
            log("CTRL unknown %s" % data.hex(" "))

    def on_audio(self, _iface, changed, _invalidated):
        if "Value" not in changed:
            return
        data = bytes(bytearray(changed["Value"]))
        if not self.caps or not data:
            return
        if not self.streaming:
            log("implicit stream start")
            self.streaming = True
            self.pending.clear()
            self.samples = []
            self.frames = 0
            self.decoder.reset()
        self.pending.extend(data)
        fs = self.frame_size
        while len(self.pending) >= fs:
            frame = bytes(self.pending[:fs])
            del self.pending[:fs]
            if self.sync is not None:
                p, si = self.sync
                self.decoder.reset(p, si)
                self.sync = None
            self.samples.extend(self.decoder.decode(frame))
            self.frames += 1
            if len(self.samples) >= self.max_samples:
                log("max duration reached")
                self.finish_utterance()
                break

    def finish_utterance(self):
        if not self.samples:
            log("stop with no samples")
            return
        self.utterance_index += 1
        dur = len(self.samples) / float(self.sample_rate)
        rms = math.sqrt(sum(s * s for s in self.samples) / len(self.samples))
        peak = max(abs(s) for s in self.samples)
        out_path = os.path.join(
            self.out_dir, "atvv-%d-%d.wav" % (int(time.time()), self.utterance_index)
        )
        old_umask = os.umask(0o077)
        try:
            with wave.open(out_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.sample_rate)
                w.writeframes(
                    b"".join(
                        struct.pack("<h", max(-32768, min(32767, s))) for s in self.samples
                    )
                )
        finally:
            os.umask(old_umask)
        log("saved %s dur=%.2fs frames=%d rms=%.0f peak=%d" % (out_path, dur, self.frames, rms, peak))
        print("UTTERANCE\t%s\t%.3f\t%d" % (out_path, dur, self.frames), flush=True)

    def run(self):
        self.loop.run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mac", required=True, help="remote Bluetooth MAC, e.g. 4A:70:6D:2C:D1:1E")
    ap.add_argument("--out-dir", default="/dev/shm/voice-input-atvv")
    ap.add_argument("--max-seconds", type=float, default=60.0)
    args = ap.parse_args()
    dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    bridge = Bridge(bus, args.mac, args.out_dir, args.max_seconds)
    bridge.start()
    bridge.run()


if __name__ == "__main__":
    main()
