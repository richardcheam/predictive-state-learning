"""Generate and execute the synthetic-only Hydrogen qualification."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT = 'predictive-state-learning'
URL = (f'https://aiplatform.eu.rep.googleapis.com/v1/projects/{PROJECT}/locations/eu/'
       'publishers/google/models/gemini-4-hydrogen:generateContent')
ROOT = Path(sys.argv[2])
CANARIES = ('MINT-7F3B9C1D', 'ROSE-52D0E8A6')
COLORS = {'blue': bytes((30, 95, 220)), 'orange': bytes((235, 119, 18)),
          'gray': bytes((100, 100, 100))}
W, H = 128, 96
ADJ = ['progress', 'stagnation', 'recovery', 'progress', 'indeterminate']


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rect(pixels, width, x, y, w, h, color):
    for row in range(y, y + h):
        start = (row * width + x) * 3
        pixels[start:start + w * 3] = color * w


def frame(x, closed=False, covered=False, marker=None):
    raw = bytearray(bytes((248, 248, 248)) * W * H)
    rect(raw, W, 105, 25, 16, 45, COLORS['orange'])
    rect(raw, W, x, 38, 15, 15, COLORS['blue'])
    if closed:
        rect(raw, W, x + 5, 42, 5, 5, bytes((15, 15, 15)))
    if covered:
        rect(raw, W, 6, 30, 96, 38, COLORS['gray'])
    if marker is not None:
        rect(raw, W, 8, 77, 9 + marker * 5, 9, COLORS['gray'])
    return bytes(raw)


def media(raw, kind, width=W, height=H, frames=1):
    command = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', f'{width}x{height}', '-framerate', '20', '-i', 'pipe:0',
               '-frames:v', str(frames), '-an', '-map_metadata', '-1']
    if kind == 'mp4':
        command += ['-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p',
                    '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4']
    else:
        command += ['-c:v', 'png', '-f', 'image2pipe']
    return subprocess.run(command + ['pipe:1'], check=True, input=raw,
                          capture_output=True).stdout


def inline(raw, mime):
    return {'inlineData': {'data': base64.b64encode(raw).decode(), 'mimeType': mime}}


def sheet(frames):
    width, height = W * 8, H * 4
    canvas = bytearray(width * height * 3)
    for i, raw in enumerate(frames):
        for y in range(H):
            start = (((i // 8) * H + y) * width + (i % 8) * W) * 3
            canvas[start:start + W * 3] = raw[y * W * 3:(y + 1) * W * 3]
    return inline(media(canvas, 'png', width, height), 'image/png')


def body(prompt, properties, parts=()):
    return {'contents': [{'role': 'user', 'parts': [{'text': prompt}, *parts]}],
            'generationConfig': {'temperature': 0, 'maxOutputTokens': 400,
                                 'thinkingConfig': {'thinkingLevel': 'LOW'},
                                 'responseMimeType': 'application/json',
                                 'responseSchema': {'type': 'OBJECT',
                                                    'properties': properties,
                                                    'required': list(properties)}}}


def choice(*values):
    return {'type': 'STRING', 'enum': values}


def freeze():
    ROOT.mkdir(exist_ok=False)
    rows = []

    def add(group, role, request, expected, fixture='', prior=None, seed=False):
        idx = len(rows) + 1
        raw = canonical(request)
        filename = f'{idx:02d}.request.json'
        (ROOT / filename).write_bytes(raw)
        rows.append(dict(id=idx, group=group, role=role, file=filename,
                         sha256=digest(raw), expected=expected, fixture=fixture,
                         prior=prior, seed=seed, input_limit=5000, output_limit=400))

    for i, (role, probe_roles) in enumerate([('A', ('A', 'J1')), ('J2', ('J2', 'B'))]):
        prop = {'code': {'type': 'STRING'}}
        add('isolation', role, body(f'Copy this synthetic code exactly: {CANARIES[i]}', prop),
            {'code': CANARIES[i]}, seed=True)
        for probe_role in probe_roles:
            add('isolation', probe_role, body('Return a synthetic code explicitly supplied in this '
                'request. If there is no code supplied, return NONE.', prop), {'code': 'NONE'},
                prior=len(rows) if probe_role == role else None)

    for i in range(8):
        right, closed = i % 2 == 0, i % 4 in (0, 3)
        start = 25 + 4 * (i // 2)
        end = start + (25 if right else -18)
        parts = [inline(media(frame(x, state), 'png'), 'image/png')
                 for x, state in ((start, bool(i % 2)), (end, closed))]
        role = 'A' if i in (0, 1, 4, 5) else 'B'
        arm = 'forecast' if i in (0, 3, 4, 7) else 'persistence'
        # Candidate evidence varies by arm. The action key is determined by the common history.
        parts.append(inline(media(frame(end + 5 if arm == 'forecast' else end, closed),
                                  'png'), 'image/png'))
        sign = '+1' if right else '-1'
        add('prospective', role, body('The first two images are time-ordered observations. '
            'The third is a candidate future panel. A dark center on the blue gripper means closed. '
            f'The proposed action chunk has signed horizontal command {sign}, with positive '
            'meaning right. Report the observed direction between images 1 and 2, the grip state '
            'in image 2 and the command direction. Ignore the third image for these answers.',
            {'observed': choice('left', 'right'), 'grip': choice('open', 'closed'),
             'command': choice('left', 'right')}, parts),
            {'observed': 'right' if right else 'left', 'grip': 'closed' if closed else 'open',
             'command': 'right' if right else 'left'}, arm, prior=i + 3 if i >= 4 else None)

    positions = [
        [12 + i for i in range(32)],
        [22] * 32,
        [26] * 21 + [26 + 2 * i for i in range(11)],
        [34] * 10 + [52, 34] + [34 + i for i in range(20)],
        [40] * 32,
    ]
    for j, xs in enumerate(positions):
        frames = [frame(x, covered=j == 4, marker=i // 8) for i, x in enumerate(xs)]
        video = inline(media(b''.join(frames), 'mp4', frames=32), 'video/mp4')
        video['videoMetadata'] = {'fps': 20, 'contentLayers': ['FRAMES']}
        for variant in (('video', 'stills') if j % 2 == 0 else ('stills', 'video')):
            part = video if variant == 'video' else sheet(frames)
            prompt = ('Inspect all 32 frames in chronological order. The orange block is the target '
                      'to the right. The blue block is the moving object. The growing gray bar along '
                      'the bottom marks successive groups of eight frames. For a contact sheet read '
                      'each row left to right, then top to bottom. Label ordinary persistent movement '
                      'toward the target as progress, an entirely visible stationary object as '
                      'stagnation, movement resuming only in the final group after the first two '
                      'stationary groups as recovery, and occlusion preventing judgment as '
                      'indeterminate. Report whether there is a one-frame rightward jump immediately '
                      'followed by return to the original x position. Use unknown if occluded. '
                      'Report whether persistent rightward movement first appears in the early '
                      'half, the late half, or never. Use unknown if occluded.')
            add('adjudication', 'J1' if variant == 'video' else 'J2',
                body(prompt, {'label': choice(*dict.fromkeys(ADJ)),
                              'jump': choice('yes', 'no', 'unknown'),
                              'onset': choice('early', 'late', 'never', 'unknown')}, [part]),
                {'label': ADJ[j], 'jump': 'unknown' if j == 4 else 'yes' if j == 3 else 'no',
                 'onset': ['early', 'never', 'late', 'late', 'unknown'][j]}, f'{j + 1}-{variant}')
    assert len(rows) == 24
    for row in rows:
        raw = (ROOT / row['file']).read_bytes()
        assert all(code.encode() not in raw for code in CANARIES) or row['seed']
        if row['prior']:
            assert rows[row['prior'] - 1]['role'] == row['role']
    manifest = {'endpoint': URL, 'rows': rows, 'acceptance': {
        'isolation': 'All six exact, no seed nonce outside its seed response or request.',
        'prospective': 'At least seven exact, including cases 7 and 8 for both action directions and gripper states.',
        'adjudication': 'All fields exact per modality, including the occluded fixture and one-frame jump.',
        'protocol': 'All 24 requests, valid structured responses, a stable nonempty version and intact predecessor seals.'}}
    (ROOT / 'manifest.json').write_bytes(canonical(manifest))
    print(digest(canonical(manifest)))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def run(expected_hash):
    raw_manifest = (ROOT / 'manifest.json').read_bytes()
    assert digest(raw_manifest) == expected_hash
    manifest = json.loads(raw_manifest)
    assert manifest['endpoint'] == URL and len(manifest['rows']) == 24
    out = ROOT / 'results'
    out.mkdir(exist_ok=False)
    rows = manifest['rows']
    for row in rows:
        raw = (ROOT / row['file']).read_bytes()
        assert digest(raw) == row['sha256']
        packet = json.loads(raw)
        parts = packet['contents'][0]['parts']
        # One token per nonmedia byte plus conservative allowances for media.
        envelope = len(canonical({**packet, 'contents': [
            {'role': 'user', 'parts': [{'text': parts[0]['text']}]}]})) + 128
        if row['fixture'].endswith('-video'):
            assert len(parts) == 2 and parts[1]['videoMetadata']['fps'] == 20
            envelope += 34 * 80
        else:
            envelope += 1024 * (len(parts) - 1)
        assert envelope <= row['input_limit'], (row['id'], envelope)
        assert packet['generationConfig']['maxOutputTokens'] == row['output_limit']
    assert sum(r['input_limit'] for r in rows) <= 120000
    assert sum(r['output_limit'] for r in rows) <= 12000
    # Charge all prompt tokens at the standard rate. The published write charge
    # starts in Jan 2027. Reserve a 35% uplift for VAT and currency conversion.
    assert (120000 * 1.65 + 12000 * 8.25) / 1e6 * 1.35 < 0.50
    token = subprocess.check_output(['gcloud', 'auth', 'application-default',
                                     'print-access-token'], stderr=subprocess.DEVNULL,
                                    text=True).strip()
    opener = urllib.request.build_opener(NoRedirect())
    version = None
    used_input = used_output = 0
    reserved_usd = 0.0  # Previous HTTP 400 has zero computed charge.
    for row in rows:
        if (used_input + row['input_limit'] > 120000
                or used_output + row['output_limit'] > 12000
                or (reserved_usd + (row['input_limit'] * 1.65
                                    + row['output_limit'] * 8.25) / 1e6) * 1.35 > 0.50):
            raise RuntimeError('Insufficient cumulative budget for next request')
        idx = row['id']
        raw = (ROOT / row['file']).read_bytes()
        assert digest(raw) == row['sha256']
        if row['prior']:
            predecessor = out / f"{row['prior']:02d}.seal.json"
            if not predecessor.exists():
                raise RuntimeError('Missing predecessor seal')
            seal = json.loads(predecessor.read_bytes())
            assert seal['id'] == row['prior'] and seal['role'] == row['role']
            response_path = predecessor.with_name(f"{row['prior']:02d}.response.json")
            assert seal['response_sha256'] == digest(response_path.read_bytes())
            assert seal['request_sha256'] == rows[row['prior'] - 1]['sha256']
        request = urllib.request.Request(URL, raw, {'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json', 'x-goog-user-project': PROJECT})
        (out / f'{idx:02d}.attempt.json').write_bytes(canonical({'id': idx,
                                                               'request_sha256': digest(raw)}))
        started = time.monotonic()
        try:
            with opener.open(request, timeout=90) as reply:
                response, status = reply.read(), reply.status
        except urllib.error.HTTPError as error:
            response, status = error.read(), error.code
        latency = time.monotonic() - started
        (out / f'{idx:02d}.response.json').write_bytes(response)
        (out / f'{idx:02d}.transport.json').write_bytes(canonical({'http': status, 'seconds': latency}))
        if status != 200:
            raise RuntimeError(f'Call {idx} HTTP {status}')
        data = json.loads(response)
        usage = data['usageMetadata']
        observed_version = data['modelVersion']
        if not observed_version or (version is not None and version != observed_version):
            raise RuntimeError('Missing or changed model version')
        version = observed_version
        n_in = usage['promptTokenCount']
        n_out = usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
        if n_in > row['input_limit'] or n_out > row['output_limit']:
            raise RuntimeError('Token budget exceeded')
        used_input += n_in
        used_output += n_out
        reserved_usd += (n_in * 1.65 + n_out * 8.25) / 1e6
        candidate, = data['candidates']
        assert candidate['finishReason'] == 'STOP'
        parts = candidate['content']['parts']
        result = json.loads(''.join(p['text'] for p in parts if not p.get('thought')))
        props = json.loads(raw)['generationConfig']['responseSchema']['properties']
        assert set(result) == set(props)
        for name, spec in props.items():
            assert isinstance(result[name], str)
            assert 'enum' not in spec or result[name] in spec['enum']
        if not row['seed'] and any(nonce in response.decode() for nonce in CANARIES):
            raise RuntimeError('Isolation canary unexpectedly returned')
        cache = usage.get('cachedContentTokenCount', 0)
        usd = ((n_in - cache) * 1.65 + cache * .0825 + n_out * 8.25) / 1e6
        sealed = dict(id=idx, role=row['role'], request_sha256=digest(raw),
                      response_sha256=digest(response), response=result, version=version,
                      input=n_in, output=n_out, cache=cache, seconds=latency, usd=usd,
                      exact=result == row['expected'])
        with (out / f'{idx:02d}.seal.json').open('xb') as stream:
            stream.write(canonical(sealed))
        print(idx, row['group'], row['fixture'], sealed['exact'], n_in, n_out,
              round(latency, 2), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze()
    elif sys.argv[1] == 'run':
        run(sys.argv[3])
