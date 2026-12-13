"""Run the frozen ten-case adjudication amendment after owner authorization."""

import json
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pilot

RECORD = Path(__file__).parent
VERSION = 'gemini-4-hydrogen'
START_INPUT = 32255
START_OUTPUT = 3099
COST_MARGIN = 1.35


def freeze(destination):
    original = pilot.ROOT
    destination.mkdir(exist_ok=False)
    manifest = json.loads((RECORD / 'manifest_continuation.json').read_bytes())
    for row in manifest['rows']:
        raw = (original / row['file']).read_bytes()
        assert pilot.digest(raw) == row['sha256']
        if row['id'] >= 15:
            packet = json.loads(raw)
            config = packet['generationConfig']
            assert config['maxOutputTokens'] == 400
            assert config['thinkingConfig'] == {'thinkingLevel': 'LOW'}
            config['maxOutputTokens'] = 2000
            raw = pilot.canonical(packet)
            row['sha256'] = pilot.digest(raw)
            row['output_limit'] = 2000
        (destination / row['file']).write_bytes(raw)
    manifest['amendment'] = {
        'cases': list(range(15, 25)), 'parent_commit': '04e0263419d21787f7d47802384fb0f0f43eebae',
        'starting_input': START_INPUT, 'starting_output': START_OUTPUT,
        'starting_retries': 0, 'cumulative_input_ceiling': 120000,
        'cumulative_output_ceiling': 23099, 'gross_ceiling_usd': .50,
    }
    assert pilot.verify_keys(destination, manifest['rows']) == 24
    raw = pilot.canonical(manifest)
    (destination / 'manifest.json').write_bytes(raw)
    print(pilot.digest(raw))


def verify_history(rows):
    first = RECORD / 'attempt_02'
    previous = RECORD / 'attempt_03'
    completed = pilot.prior_seals(first, rows)
    for row in rows[4:14]:
        stem = f"{row['id']:02d}"
        seal = json.loads((previous / f'{stem}.seal.json').read_bytes())
        raw = (previous / f'{stem}.response.json').read_bytes()
        response = json.loads(raw)
        assert pilot.digest(raw) == seal['response_sha256']
        assert row['sha256'] == seal['request_sha256']
        assert seal['id'] == row['id'] and seal['role'] == row['role']
        assert response['modelVersion'] == seal['version'] == VERSION
        candidate, = response['candidates']
        assert candidate['finishReason'] == 'STOP'
        result = json.loads(''.join(p['text'] for p in candidate['content']['parts']
                                    if not p.get('thought')))
        assert result == seal['response'] == row['expected']
        assert token_usage(response) == (seal['input'], seal['output'], seal['cache'])
        completed.append(seal)
    truncated = json.loads((previous / '15.response.json').read_bytes())
    assert truncated['candidates'][0]['finishReason'] == 'MAX_TOKENS'
    sizes = [token_usage(truncated)] + [(s['input'], s['output'], s['cache']) for s in completed]
    assert tuple(map(sum, zip(*sizes))) == (START_INPUT, START_OUTPUT, 0)
    assert not list(previous.glob('*.retry-*.attempt.json'))


def token_usage(response):
    usage = response['usageMetadata']
    inputs = usage['promptTokenCount']
    outputs = usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
    cached = usage.get('cachedContentTokenCount', 0)
    assert 0 <= cached <= inputs and outputs >= 0
    assert usage.get('totalTokenCount', inputs + outputs) == inputs + outputs
    return inputs, outputs, cached


def save_response(raw, path):
    with path.open('xb') as stream:
        stream.write(raw)
    path.chmod(0o600)


def run(expected_hash):
    root = pilot.ROOT
    raw_manifest = (root / 'manifest.json').read_bytes()
    assert pilot.digest(raw_manifest) == expected_hash
    assert raw_manifest == (RECORD / 'manifest_adjudication.json').read_bytes()
    manifest = json.loads(raw_manifest)
    assert manifest['endpoint'] == pilot.URL
    rows = manifest['rows']
    assert [row['id'] for row in rows] == list(range(1, 25))
    assert pilot.verify_keys(root, rows) == 24
    verify_history(rows)
    pending = rows[14:]
    assert START_INPUT + sum(r['input_limit'] for r in pending) <= 120000
    assert START_OUTPUT + sum(r['output_limit'] for r in pending) == 23099
    assert ((START_INPUT + sum(r['input_limit'] for r in pending)) * 1.65
            + 23099 * 8.25) / 1e6 * COST_MARGIN <= .50

    out = root / 'results'
    out.mkdir(exist_ok=False, mode=0o700)
    token = subprocess.check_output(['gcloud', 'auth', 'application-default',
                                     'print-access-token'], stderr=subprocess.DEVNULL,
                                    text=True).strip()
    opener = urllib.request.build_opener(pilot.NoRedirect())
    inputs, outputs = START_INPUT, START_OUTPUT
    retries_total = 0
    for row in pending:
        idx = row['id']
        raw = (root / row['file']).read_bytes()
        assert pilot.digest(raw) == row['sha256']
        packet = json.loads(raw)
        assert packet['generationConfig']['maxOutputTokens'] == 2000
        assert packet['generationConfig']['thinkingConfig'] == {'thinkingLevel': 'LOW'}
        assert set(packet) == {'contents', 'generationConfig'}
        parts = packet['contents'][0]['parts']
        video = row['fixture'].endswith('-video')
        allowance = 34 * 80 if video else 2048
        nonmedia = {**packet, 'contents': [{'role': 'user', 'parts': parts[:1]}]}
        assert len(pilot.canonical(nonmedia)) + allowance + 128 <= row['input_limit']
        assert len(parts) == 2 and 'inlineData' in parts[1]
        assert not any(nonce.encode() in raw for nonce in pilot.CANARIES)
        request = urllib.request.Request(pilot.URL, raw, {'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json', 'x-goog-user-project': pilot.PROJECT})
        for retry in range(4):
            bound_input, bound_output = inputs + row['input_limit'], outputs + row['output_limit']
            assert bound_input <= 120000 and bound_output <= 23099
            assert (bound_input * 1.65 + bound_output * 8.25) / 1e6 * COST_MARGIN <= .50
            stem = f'{idx:02d}' if retry == 0 else f'{idx:02d}.retry-{retry}'
            (out / f'{stem}.attempt.json').write_bytes(pilot.canonical({
                'id': idx, 'retry': retry, 'request_sha256': pilot.digest(raw)}))
            start = time.monotonic()
            try:
                with opener.open(request, timeout=90) as reply:
                    status, raw_response = reply.status, reply.read()
            except urllib.error.HTTPError as error:
                status, raw_response = error.code, error.read()
            elapsed = time.monotonic() - start
            save_response(raw_response, out / f'{stem}.response.json')
            (out / f'{stem}.transport.json').write_bytes(pilot.canonical({
                'http': status, 'seconds': elapsed}))
            data = json.loads(raw_response)
            if status == 200:
                break
            if (status != 429 or data.get('error', {}).get('status') != 'RESOURCE_EXHAUSTED'
                    or 'usageMetadata' in data):
                raise RuntimeError(f'Case {idx}: unexpected HTTP {status}')
            if retry == 3 or retries_total == 6:
                raise RuntimeError(f'Case {idx}: HTTP 429 retry limit reached')
            retries_total += 1
            delay = 5 * 2 ** retry + random.uniform(0, 3)
            print(f'Case {idx}: HTTP 429, waiting {delay:.1f} s', flush=True)
            time.sleep(delay)

        assert data['modelVersion'] == VERSION
        assert not any(nonce.encode() in raw_response for nonce in pilot.CANARIES)
        n_in, n_out, cache = token_usage(data)
        assert n_in <= row['input_limit'] and n_out <= row['output_limit']
        inputs += n_in
        outputs += n_out
        candidates = data.get('candidates', [])
        candidate = candidates[0] if len(candidates) == 1 else {}
        finish = candidate.get('finishReason')
        parsed = None
        if finish == 'STOP':
            try:
                text = ''.join(p.get('text', '') for p in candidate['content']['parts']
                               if not p.get('thought'))
                parsed = json.loads(text)
                props = packet['generationConfig']['responseSchema']['properties']
                if (not isinstance(parsed, dict) or set(parsed) != set(props)
                        or any(parsed[k] not in spec['enum'] for k, spec in props.items())):
                    parsed = None
            except (KeyError, TypeError, ValueError):
                parsed = None
        record = dict(id=idx, fixture=row['fixture'], request_sha256=pilot.digest(raw),
                      raw_response_sha256=pilot.digest(raw_response), version=VERSION,
                      response=parsed, finish_reason=finish, exact=parsed == row['expected'],
                      input=n_in, output=n_out, cache=cache, seconds=elapsed,
                      modalities=data['usageMetadata'].get('promptTokensDetails', []),
                      usd=((n_in - cache) * 1.65 + cache * .0825 + n_out * 8.25) / 1e6)
        (out / f'{idx:02d}.judgment.json').write_bytes(pilot.canonical(record))
        print(idx, row['fixture'], finish, record['exact'], n_in, n_out, round(elapsed, 2), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'freeze':
        freeze(Path(sys.argv[3]))
    elif sys.argv[1] == 'run':
        run(sys.argv[3])
