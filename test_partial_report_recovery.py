"""Regression coverage for incomplete analysis; synthetic evidence only."""
import asyncio
import os
import unittest
from unittest.mock import patch

import app

GEOMETRY = {"staff_systems_detected": 3, "multiple_head_candidates": 0,
            "pitch_transcription_verified": False}

def partial(score=None, audio=None):
    return app._partial_report(score, audio, None, None, None, "pdf", "score", "test_failure")

class PartialRecoveryTests(unittest.TestCase):
    def test_structure_without_audio(self):
        result = partial({"notes": [], "geometry": GEOMETRY})
        self.assertEqual(result["analysis_status"], "partial")
        self.assertEqual(result["score_geometry"], GEOMETRY)
        self.assertIn("score_geometry", result["completed_stages"])
        self.assertNotIn("audio", result["completed_stages"])
        self.assertIsNone(result["comparison"])
        self.assertIsNone(result["professional_report"]["overall_grade_100"])

    def test_attacks_without_pitch_sequence(self):
        result = partial(audio={"notes": [], "attack_times_seconds": [0, .5, 1, 1.5, 2]})
        self.assertIn("audio", result["completed_stages"])
        self.assertEqual(result["audio_observations"]["attack_count"], 5)
        self.assertEqual(result["audio_observations"]["median_attack_interval_seconds"], .5)
        self.assertIsNone(result["partial_grading"])

    def test_no_measurement_no_report(self):
        self.assertIsNone(partial({"notes": [], "geometry": {"staff_systems_detected": 0}},
                                  {"notes": [], "events": []}))

    def test_both_inputs_fail_but_structure_is_retained(self):
        from fastapi import HTTPException
        with patch.dict(os.environ, {"NOTA_LONG_AUDIO_ENABLED": "false",
                                     "NOTA_OMR_V3_ENABLED": "false",
                                     "NOTA_SCORE_GEOMETRY_ENABLED": "true"}), \
             patch.object(app, "audio_to_notes", side_effect=HTTPException(422, "bad audio")), \
             patch.object(app, "normalize_score", return_value=(b"%PDF-test", "pdf")), \
             patch.object(app, "pdf_to_notes", side_effect=HTTPException(502, "omr failed")), \
             patch("score_geometry.inspect_first_page", return_value=GEOMETRY):
            result = asyncio.run(app._run_files(b"score", b"audio", "score.pdf", "audio.wav",
                                               None, None, None, None, None))
        self.assertEqual(result["score_geometry"], GEOMETRY)
        self.assertEqual(result["analysis_status"], "partial")
        self.assertEqual(len(result["stage_failures"]), 2)
        self.assertIsNone(result["professional_report"]["overall_grade_100"])

if __name__ == "__main__":
    unittest.main()
