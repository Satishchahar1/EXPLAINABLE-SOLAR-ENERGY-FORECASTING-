import json
import threading

from read_live_evidence import read_bytes, read_json, read_text


def test_bytes_and_bom_preserved_for_hashing(tmp_path):
    path = tmp_path / 'bytes.json'
    payload = b'\xef\xbb\xbf' + '{"value":"solar"}\r\n'.encode('utf-8')
    path.write_bytes(payload)
    assert read_bytes(path) == payload
    assert read_text(path) == '{"value":"solar"}\r\n'
    assert read_json(path) == {'value': 'solar'}


def test_concurrent_atomic_replace_is_not_blocked_by_reader(tmp_path):
    path = tmp_path / 'progress.json'
    path.write_text(json.dumps({'counter': 0}))
    errors = []

    def writer():
        try:
            for counter in range(1, 501):
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps({'counter': counter}))
                temporary.replace(path)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    observed = []
    while thread.is_alive():
        observed.append(read_json(path)['counter'])
    thread.join()
    assert not errors
    assert observed == sorted(observed)
    assert read_json(path) == {'counter': 500}
