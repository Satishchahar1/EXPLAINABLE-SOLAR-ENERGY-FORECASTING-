"""Independent process/crash and invocation checks for the compute dispatcher."""
import os
from pathlib import Path
import subprocess
import sys
import pytest
import parallel_explanation_runner as dispatch


@pytest.mark.skipif(os.name!='nt',reason='Reviewed Windows byte-range lease semantics')
def test_lease_excludes_another_process_and_survives_abrupt_exit(tmp_path):
    lock=tmp_path/'independent.lock'
    code=(f'import sys;sys.path.insert(0,{str(Path(dispatch.__file__).parent)!r});'
          'import parallel_explanation_runner as d;'
          f'claim=d.lease({str(lock)!r});claim.__enter__();'
          'print("held",flush=True);sys.stdin.readline();'
          'import os;os._exit(71)')
    process=subprocess.Popen([sys.executable,'-X','utf8','-c',code],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        assert process.stdout.readline().strip()=='held'
        with pytest.raises(OSError):
            with dispatch.lease(lock):
                pytest.fail('A different process entered the held lease')
        process.stdin.write('exit\n');process.stdin.flush()
        assert process.wait(timeout=15)==71
        # os._exit deliberately bypassed finally; OS release is the required guarantee.
        with dispatch.lease(lock):
            assert lock.exists()
    finally:
        if process.poll() is None:
            process.kill();process.wait(timeout=15)
        process.stdin.close();process.stdout.close();process.stderr.close()


def test_distinct_partition_staging_does_not_alias_mutable_progress(tmp_path):
    root=tmp_path/'control';root.mkdir()
    left=dispatch.safe_path(root,root/'run'/'staging'/'h4_2018-10')
    right=dispatch.safe_path(root,root/'run'/'staging'/'h12_2018-10')
    left.mkdir(parents=True);right.mkdir(parents=True)
    (left/'progress.json').write_text('{"partition":"left"}')
    (right/'progress.json').write_text('{"partition":"right"}')
    assert (left/'progress.json').read_text()=='{"partition":"left"}'
    assert (right/'progress.json').read_text()=='{"partition":"right"}'
