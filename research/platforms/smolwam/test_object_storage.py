import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from object_storage import transfer


class ObjectStorageTests(unittest.TestCase):
    def test_create_streams_and_get_pins_generation(self):
        requests = []
        def server(request, timeout):
            if "metadata.google" in request.full_url:
                return io.BytesIO(b'{"access_token":"fake"}')
            requests.append(request.full_url)
            if request.get_method() == "POST":
                self.assertEqual(request.data.read(), b"payload")
                return io.BytesIO(b'{"name":"runs/demo/a","generation":"42","size":"7"}')
            return io.BytesIO(b"payload")

        with tempfile.TemporaryDirectory() as temp, patch("object_storage.urlopen", side_effect=server):
            source = Path(temp) / "source"
            recovered = Path(temp) / "recovered"
            source.write_bytes(b"payload")
            uri = "gs://bucket/runs/demo/a"
            self.assertEqual(transfer("put", uri, source), "42")
            transfer("get", uri + "#42", recovered)
            self.assertEqual(source.read_bytes(), recovered.read_bytes())
            self.assertIn("ifGenerationMatch=0", requests[0])
            self.assertIn("runs%2Fdemo%2Fa?alt=media&generation=42", requests[1])
            with self.assertRaises(ValueError):
                transfer("get", uri, Path(temp) / "invalid")
