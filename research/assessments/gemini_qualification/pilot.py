"""Generate and execute the synthetic-only Hydrogen qualification."""
import base64
import hashlib
import json
import random
import re
import shutil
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
        [26] * 24 + [28 + 2 * i for i in range(8)],
        [34] * 10 + [52] + [34] * 5 + [35 + i for i in range(16)],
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


def decoded(part):
    media_bytes = base64.b64decode(part['inlineData']['data'], validate=True)
    return subprocess.run(['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-f', 'rawvideo',
                           '-pix_fmt', 'rgb24', 'pipe:1'], check=True, input=media_bytes,
                          capture_output=True).stdout


def blue_x(pixels, width, left=0, top=0):
    for x in range(W):
        offset = ((top + 40) * width + left + x) * 3
        r, g, b = pixels[offset:offset + 3]
        if b > 140 and b > max(r, g) + 60:
            return x
    return None


def verify_keys(root, rows):
    pairs = {}
    for row in rows:
        raw = (root / row['file']).read_bytes()
        assert digest(raw) == row['sha256']
        text_part, *parts = json.loads(raw)['contents'][0]['parts']
        if row['group'] == 'isolation':
            supplied = [nonce for nonce in CANARIES if nonce in text_part['text']]
            assert len(supplied) == int(row['seed'])
            key = {'code': supplied[0] if supplied else 'NONE'}
        elif row['group'] == 'prospective':
            before, after, future = map(decoded, parts)
            assert all(len(image) == W * H * 3 for image in (before, after, future))
            x_start, x_end = blue_x(before, W), blue_x(after, W)
            assert x_start is not None and x_end is not None and x_start != x_end
            assert blue_x(future, W) == x_end + (5 if row['fixture'] == 'forecast' else 0)
            center = (44 * W + x_end + 7) * 3
            signed_command, = re.findall(r'command ([+-]1)', text_part['text'])
            key = {'observed': 'right' if x_end > x_start else 'left',
                   'grip': 'closed' if max(after[center:center + 3]) < 30 else 'open',
                   'command': 'right' if signed_command == '+1' else 'left'}
        else:
            part, = parts
            pixels = decoded(part)
            stride = W * H * 3
            assert len(pixels) == 32 * stride
            fixture, variant = row['fixture'].split('-')
            if variant == 'video':
                xs = [blue_x(pixels[i * stride:(i + 1) * stride], W) for i in range(32)]
            else:
                xs = [blue_x(pixels, W * 8, W * (i % 8), H * (i // 8)) for i in range(32)]
            pairs.setdefault(fixture, {})[variant] = xs
            if all(x is None for x in xs):
                key = dict(label='indeterminate', jump='unknown', onset='unknown')
            else:
                assert all(x is not None for x in xs)
                jumps = any(a == c and b - a >= 8 for a, b, c in zip(xs, xs[1:], xs[2:]))
                onset = 31
                while onset > 0 and xs[onset] > xs[onset - 1]:
                    onset -= 1
                first_motion = onset + 1
                if len(set(xs)) == 1:
                    label, half = 'stagnation', 'never'
                else:
                    assert first_motion < 32
                    label = 'recovery' if first_motion >= 24 and not jumps else 'progress'
                    half = 'early' if first_motion < 16 else 'late'
                key = dict(label=label, jump='yes' if jumps else 'no', onset=half)
        assert key == row['expected'], (row['id'], key, row['expected'])
    for variants in pairs.values():
        for video_x, still_x in zip(variants['video'], variants['stills']):
            assert (video_x == still_x if still_x is None
                    else video_x is not None and abs(video_x - still_x) <= 1)
    return len(rows)


def prior_seals(directory, rows):
    seals = []
    for row in rows[:4]:
        idx = row['id']
        seal = json.loads((directory / f'{idx:02d}.seal.json').read_bytes())
        raw = (directory / f'{idx:02d}.response.json').read_bytes()
        data = json.loads(raw)
        assert seal['id'] == idx and seal['role'] == row['role']
        assert seal['request_sha256'] == row['sha256']
        assert seal['response_sha256'] == digest(raw)
        candidate, = data['candidates']
        assert candidate['finishReason'] == 'STOP'
        result = json.loads(''.join(p['text'] for p in candidate['content']['parts']
                                    if not p.get('thought')))
        assert result == seal['response'] == row['expected'] and seal['exact']
        assert data['modelVersion'] == seal['version'] == 'gemini-4-hydrogen'
        usage = data['usageMetadata']
        assert seal['input'] == usage['promptTokenCount']
        assert seal['output'] == usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
        assert seal['cache'] == usage.get('cachedContentTokenCount', 0)
        seals.append(seal)
    return seals


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def run(expected_hash, previous):
    raw_manifest = (ROOT / 'manifest.json').read_bytes()
    assert digest(raw_manifest) == expected_hash
    manifest = json.loads(raw_manifest)
    assert manifest['endpoint'] == URL and len(manifest['rows']) == 24
    rows = manifest['rows']
    assert verify_keys(ROOT, rows) == 24
    completed = prior_seals(previous, rows)
    out = ROOT / 'results'
    out.mkdir(exist_ok=False)
    for seal in completed:
        prefix = f"{seal['id']:02d}"
        for suffix in ('attempt', 'response', 'seal', 'transport'):
            filename = f'{prefix}.{suffix}.json'
            shutil.copyfile(previous / filename, out / filename)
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
    version = completed[0]['version']
    used_input = sum(seal['input'] for seal in completed)
    used_output = sum(seal['output'] for seal in completed)
    # Previous HTTP 400 and HTTP 429 were nonbillable under list pricing.
    reserved_usd = (used_input * 1.65 + used_output * 8.25) / 1e6
    total_retries = 0
    for row in rows[4:]:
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
        for retries in range(4):
            suffix = 'attempt' if retries == 0 else f'retry-{retries}.attempt'
            stem = f'{idx:02d}' if retries == 0 else f'{idx:02d}.retry-{retries}'
            (out / f'{idx:02d}.{suffix}.json').write_bytes(canonical({
                'id': idx, 'retry': retries, 'request_sha256': digest(raw)}))
            started = time.monotonic()
            try:
                with opener.open(request, timeout=90) as reply:
                    response, status = reply.read(), reply.status
            except urllib.error.HTTPError as error:
                response, status = error.read(), error.code
            latency = time.monotonic() - started
            (out / f'{stem}.response.json').write_bytes(response)
            (out / f'{stem}.transport.json').write_bytes(canonical({'http': status, 'seconds': latency}))
            if status == 200:
                if retries:
                    (out / f'{idx:02d}.response.json').write_bytes(response)
                break
            if status != 429 or json.loads(response).get('error', {}).get('status') != 'RESOURCE_EXHAUSTED':
                raise RuntimeError(f'Call {idx} HTTP {status}')
            if retries == 3 or total_retries == 6:
                raise RuntimeError(f'Call {idx} exhausted HTTP 429 retry allowance')
            assert 'usageMetadata' not in json.loads(response)
            total_retries += 1
            delay = 5 * 2 ** retries + random.uniform(0, 3)
            print(f'Call {idx}: HTTP 429, next request in {delay:.1f} s', flush=True)
            time.sleep(delay)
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
        run(sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1] == 'verify':
        rows = json.loads((ROOT / 'manifest.json').read_bytes())['rows']
        print('Verified keys:', verify_keys(ROOT, rows))
        print('Verified prior seals:', len(prior_seals(Path(sys.argv[3]), rows)))
