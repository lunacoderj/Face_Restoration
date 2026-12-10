import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import restoration


class VideoAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.video = Path(self.temp_dir.name) / "sample.mp4"
        self.video.write_bytes(b"video")
        self.upload_roots_patch = patch("restoration._upload_roots", return_value=[self.video.parent])
        self.upload_roots_patch.start()

    def tearDown(self):
        self.upload_roots_patch.stop()
        self.temp_dir.cleanup()

    @patch("restoration.subprocess.run")
    def test_analyze_video_returns_required_stream_metadata(self, run):
        run.return_value.stdout = json.dumps({
            "format": {"duration": "4.5"},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 640,
                    "height": 480,
                    "avg_frame_rate": "30000/1001",
                    "r_frame_rate": "30/1",
                    "pix_fmt": "yuv420p",
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        })
        result = restoration.analyze_video(self.video)
        self.assertEqual(result["duration_seconds"], 4.5)
        self.assertEqual((result["width"], result["height"]), (640, 480))
        self.assertAlmostEqual(result["frame_rate"], 30000 / 1001)
        self.assertEqual(result["video_codec"], "h264")
        self.assertTrue(result["has_audio"])
        self.assertEqual(result["pixel_format"], "yuv420p")

    def test_rejects_non_video_extensions(self):
        image = self.video.with_suffix(".txt")
        image.write_text("not a video")
        with self.assertRaisesRegex(restoration.RestorationError, "Unsupported video format"):
            restoration.analyze_video(image)

    def test_rejects_video_outside_upload_root(self):
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "sample.mp4"
            path.write_bytes(b"video")
            with self.assertRaisesRegex(restoration.RestorationError, "configured Gradio upload directory"):
                restoration.analyze_video(path)

    def test_fraction_handles_unknown_values(self):
        self.assertIsNone(restoration._fraction("N/A"))
        self.assertIsNone(restoration._fraction("0/0"))
        self.assertEqual(restoration._fraction("24/1"), 24.0)

    @patch("restoration.subprocess.run")
    def test_ffprobe_frame_timestamps_keep_order_and_unknown_values(self, run):
        run.return_value.stdout = "-0.1\n0.0\nN/A\n"
        self.assertEqual(restoration._probe_frame_timestamps(self.video), [-0.1, 0.0, None])

    @patch("restoration.analyze_video", return_value={"duration_seconds": 4.5, "frame_rate": 30.0})
    def test_create_job_persists_manifest_and_returns_id(self, analyze):
        with tempfile.TemporaryDirectory() as root:
            with patch("restoration.DATA_DIR", Path(root) / "jobs"):
                job_id = restoration.create_job(self.video, fidelity=0.2, batch_seconds=20)
                manifest = restoration.get_job_status(job_id)
        self.assertRegex(job_id, r"^[a-f0-9]{32}$")
        self.assertEqual(manifest["status"], "queued")
        self.assertEqual(manifest["configuration"]["overlap_frames"], 2)
        self.assertEqual(manifest["configuration"]["fidelity"], 0.2)
        restoration._cancel_events.pop(job_id, None)


class TrackingTests(unittest.TestCase):
    def test_tracker_smooths_same_face_across_frames(self):
        tracker = restoration._FaceTracker()
        first = tracker.update([[10, 10, 50, 50]])
        second = tracker.update([[14, 10, 54, 50]])
        self.assertEqual(first, [[10, 10, 50, 50]])
        for actual, expected in zip(second[0], [11.4, 10, 51.4, 50]):
            self.assertAlmostEqual(actual, expected)

    def test_job_ids_are_confined_to_expected_format(self):
        with self.assertRaisesRegex(restoration.RestorationError, "Invalid job ID"):
            restoration.get_job_status("../outside")

    def test_worker_lock_prevents_duplicate_processing(self):
        with tempfile.TemporaryDirectory() as root:
            with patch("restoration.DATA_DIR", Path(root)):
                job_id = "a" * 32
                restoration._job_dir(job_id).mkdir()
                lock = restoration._acquire_job_lock(job_id)
                try:
                    with self.assertRaisesRegex(restoration.RestorationError, "already being processed"):
                        restoration._acquire_job_lock(job_id)
                finally:
                    restoration._release_job_lock(lock)

    def test_cancel_request_is_visible_without_local_event(self):
        with tempfile.TemporaryDirectory() as root:
            with patch("restoration.DATA_DIR", Path(root)):
                job_id = "b" * 32
                job_dir = restoration._job_dir(job_id)
                job_dir.mkdir()
                event = restoration.threading.Event()
                (job_dir / "cancel.request").touch()
                self.assertTrue(restoration._cancel_requested(job_id, event))


if __name__ == "__main__":
    unittest.main()
