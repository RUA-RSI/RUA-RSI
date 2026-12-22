"""Direct policy runner keeps its trusted import path after environment scrubbing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import unittest
from unittest.mock import patch

import rua_rsi
from rua_rsi import loop
from rua_rsi.sandbox import SandboxSpec


class Admin:
    def _admin(self, name, *args):
        if name == 'success_info':
            return {'success_any_step': False, 'success_at_end': False, 'first_success_step': None}
        if name == 'info':
            return {'benchmark': 'test'}
        if name == 'save_video':
            return None
        return {}

    def state(self):
        return {'steps_used': 0}


class TestPolicySandboxImport(unittest.TestCase):
    def test_trusted_path_is_set_after_scrubbing(self):
        class Sandbox:
            def prefix(self, *args, **kwargs):
                return ['bwrap', '--unsetenv', 'PYTHONPATH', '--']

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); ws = root / 'workspace'; ws.mkdir()
            (ws / 'policy.py').write_text('def run(robot): pass\n')
            captured = []
            def run(cmd, **kwargs):
                captured.append(cmd)
                (ws / '.policy_result.json').write_text(json.dumps({'status': 'finished'}))
            with patch.object(loop.subprocess, 'run', side_effect=run):
                result = loop.execute_and_evaluate(Admin(), '/unused.sock', root, ws, root, Sandbox())
            command = captured[0]
            self.assertEqual(result['status'], 'finished')
            self.assertLess(command.index('--unsetenv'), command.index('--setenv'))
            self.assertEqual(command[command.index('--setenv') + 1:command.index('--setenv') + 3],
                             ['PYTHONPATH', str(loop.REPO_ROOT)])
            self.assertNotIn('LIBERO', str(loop.REPO_ROOT))

    @unittest.skipUnless(shutil.which('bwrap'), 'Linux bubblewrap integration')
    def test_real_sandbox_reaches_policy_checker_with_scrubbed_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); ws = root / 'workspace'; ws.mkdir()
            # This rejection happens before a RobotClient connects, so no simulator or API is involved.
            (ws / 'policy.py').write_text('import mujoco\ndef run(robot): pass\n')
            keys = root / 'keys'; keys.mkdir(); (keys / 'agent.key').write_bytes(b'unit-test-only')
            endpoint = root / 'reality.sock'
            sock = socket.socket(socket.AF_UNIX); sock.bind(str(endpoint))
            try:
                package_root = Path(rua_rsi.__file__).resolve().parent.parent
                with patch.dict(os.environ, {'PYTHONPATH': str(package_root) + ':/not-exposed/LIBERO'}), \
                     patch.object(loop, 'REPO_ROOT', package_root):
                    result = loop.execute_and_evaluate(Admin(), str(endpoint), keys, ws, root, SandboxSpec.default())
                self.assertEqual(result['status'], 'rejected', (root / 'policy_stdout.txt').read_text())
                self.assertIn('forbidden import: mujoco', result['policy_result']['problems'])
            finally:
                sock.close()


if __name__ == '__main__':
    unittest.main()
