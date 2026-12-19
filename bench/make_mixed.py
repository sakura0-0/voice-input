#!/usr/bin/env python3
"""Build synthetic multi-speaker test clips from the user's enrollment audio + colleague test wavs."""
import wave, struct, math, os

SR = 16000
ENROLL = os.path.expanduser('~/.local/share/voice-input/enroll.wav')
VDIR = os.path.expanduser('~/.local/share/voice-input/test_wavs')
OUT = os.path.join(os.path.dirname(__file__), 'mixed')

def read_mono_16k(path):
    r = wave.open(path, 'rb')
    sr, ch, sw, n = r.getframerate(), r.getnchannels(), r.getsampwidth(), r.getnframes()
    raw = r.readframes(n); r.close()
    assert sw == 2, path
    s = struct.unpack('<%dh' % (len(raw)//2), raw)
    if ch > 1:
        s = [sum(s[i:i+ch])/ch for i in range(0, len(s), ch)]
    x = [v / 32768.0 for v in s]
    if sr != SR:
        # simple linear resample
        m = int(len(x) * SR / sr)
        x = [x[min(len(x)-1, int(i * sr / SR))] for i in range(m)]
    return x

def loop_to(x, n):
    if not x: return [0.0]*n
    while len(x) < n:
        x = x + x
    return x[:n]

def rms(x):
    return math.sqrt(sum(v*v for v in x)/max(1, len(x)))

def write(path, x):
    x = [max(-1.0, min(1.0, v)) for v in x]
    w = wave.open(path, 'wb')
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(b''.join(struct.pack('<h', int(v*32767)) for v in x))
    w.close()

def mix(user, col, alpha):
    ur = rms(user); cr = rms(col)
    if cr < 1e-6: return user[:]
    scale = alpha * ur / cr
    n = min(len(user), len(col))
    return [user[i] + col[i]*scale for i in range(n)]

os.makedirs(OUT, exist_ok=True)
user = read_mono_16k(ENROLL)
cols = {
    'f': read_mono_16k(os.path.join(VDIR, 'zh-voice-sample-f.wav')),
    'm': read_mono_16k(os.path.join(VDIR, 'zh-voice-sample-m.wav')),
}
S = SR
clips = {}
def add(name, arr):
    n = min(len(arr), int(25.5*S))
    clips[name] = arr[:n]
    write(os.path.join(OUT, name + '.wav'), arr[:n])

# full-length controls & mixes (25s, >15s -> VoxLock auto disabled by cap)
add('user_full', user)
for k, c in cols.items():
    cfull = loop_to(c, len(user))
    add(f'{k}_only_full', cfull)
    for a in (0.4, 0.8, 1.2):
        add(f'mix_{k}_a{a}_full', mix(user, cfull, a))

# 10s slices (2s-12s) suitable for VoxLock fallback
for k, c in cols.items():
    cfull = loop_to(c, len(user))
    add(f'user_10s', user[2*S:12*S])
    add(f'{k}_only_10s', cfull[2*S:12*S])
    for a in (0.4, 0.8, 1.2):
        add(f'mix_{k}_a{a}_10s', mix(user, cfull, a)[2*S:12*S])

# 2s clean/mixed short clips
add('user_2s', user[2*S:4*S])
add('mix_f_a0.8_2s', mix(user, loop_to(cols['f'], len(user)), 0.8)[2*S:4*S])
print('wrote', len(clips), 'clips to', OUT)
for k in sorted(clips):
    pass
