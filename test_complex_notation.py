"""Synthetic regression tests; not evidence of real-instrument accuracy."""
import unittest
import numpy as np
from musicxml_score import read_musicxml
from polyphonic_audio import inspect_windows,summarize
from polyphonic_compare import compare_windows

def xml(body):
    return ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part id="P1"><measure number="1"><attributes><divisions>4</divisions></attributes>'+body+'</measure></part></score-partwise>').encode()
def note(step,alter,duration,extra="",voice="1"):
    return f'<note>{extra}<pitch><step>{step}</step><alter>{alter}</alter><octave>4</octave></pitch><duration>{duration}</duration><voice>{voice}</voice></note>'

class ComplexNotationTests(unittest.TestCase):
    def test_accidentals_durations_chord_rest(self):
        result=read_musicxml(xml(note("F",1,6)+note("A",-1,6,"<chord/>")+ '<note><rest/><duration>2</duration></note>'+note("G",0,1)))
        self.assertEqual(result["notes"],[66,68,67])
        self.assertEqual([e["onset_beats"] for e in result["events"]],[0,0,2])
        self.assertEqual([e["duration_beats"] for e in result["events"]],[1.5,1.5,.25])
        self.assertIn("polyphony",result["warnings"])
    def test_independent_voice(self):
        result=read_musicxml(xml(note("C",0,8)+ '<backup><duration>8</duration></backup>'+note("E",0,4,voice="2")+note("F",1,4,voice="2")))
        self.assertEqual(result["notes"],[60,64,66])
        self.assertEqual([e["onset_beats"] for e in result["events"]],[0,0,1])
        self.assertEqual([e["duration_beats"] for e in result["events"]],[2,1,1])
    def test_reject_internal_entities(self):
        with self.assertRaises(ValueError):
            read_musicxml(b'<!DOCTYPE score-partwise [<!ENTITY x "bad">]><score-partwise/>')
    def test_tie(self):
        result=read_musicxml(xml(note("C",0,4).replace("</note>",'<tie type="start"/></note>')+note("C",0,4).replace("</note>",'<tie type="stop"/></note>')))
        self.assertEqual(result["notes"],[60])
        self.assertEqual(result["events"][0]["duration_beats"],2)

class PolyphonicTests(unittest.TestCase):
    def test_two_distinct_harmonic_tones(self):
        rate=16000;t=np.arange(rate)/rate
        f1=261.625565;f2=329.627557
        x=.32*np.sin(2*np.pi*f1*t)+.12*np.sin(4*np.pi*f1*t)+.29*np.sin(2*np.pi*f2*t)+.13*np.sin(4*np.pi*f2*t)
        n,found=inspect_windows(x,rate)
        self.assertGreaterEqual(sum(w["candidate_midi"]==[60,64] for w in found),3)
        self.assertGreaterEqual(summarize(found,n)["independent_pair_candidates"],3)
    def test_single_pitch_harmonics_not_two_voices(self):
        rate=16000;t=np.arange(rate)/rate;f=261.625565
        x=.35*np.sin(2*np.pi*f*t)+.2*np.sin(4*np.pi*f*t)+.12*np.sin(6*np.pi*f*t)
        n,found=inspect_windows(x,rate)
        self.assertEqual(summarize(found,n)["independent_pair_candidates"],0)
    def test_anchor_comparison_and_difference(self):
        score=read_musicxml(xml(note("C",0,4)+note("E",0,4,"<chord/>")+note("D",0,4)+note("F",1,4,"<chord/>")+note("E",0,4)+note("G",0,4,"<chord/>")+note("F",0,4)+note("A",0,4,"<chord/>")))
        observations=[]
        for start,pitches in [(0.2,[60,64]),(.8,[60,64]),(1.2,[62,66]),(1.8,[62,66]),(2.2,[64,67]),(2.8,[64,67]),(3.2,[65,69]),(3.8,[65,69]),(1.4,[62,67])]:
            observations.append({"start_seconds":start,"duration_seconds":.2,"candidate_midi":pitches,"independent_pair":True})
        result=compare_windows(score,{"polyphonic_observations":{"sample_windows":observations}},60)
        self.assertIsNotNone(result)
        self.assertEqual(result["matching_windows"],8)
        self.assertEqual(result["possible_difference_windows"],1)
        self.assertIsNone(result["professional_score_100"])
    def test_no_bpm_no_comparison(self):
        self.assertIsNone(compare_windows({"omr_engine":"musicxml_no_ai"},{},None))

class PipelineIntegrationTests(unittest.TestCase):
    def test_pairs_after_monophonic_intro(self):
        single=[{"start_seconds":i*.2,"duration_seconds":.2,"candidate_midi":[60],"independent_pair":False} for i in range(40)]
        pair={"start_seconds":8.0,"duration_seconds":.2,"candidate_midi":[60,64],"independent_pair":True}
        result=summarize(single+[pair],41)
        self.assertEqual(result["pair_sample_windows"],[pair])

    def test_authenticated_api_musicxml_and_wav(self):
        import io, os, wave, shutil
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        import app
        self.assertIsNotNone(shutil.which("ffmpeg"),"FFmpeg required for integration test")
        score=xml(note("C",0,4)+note("E",0,4,"<chord/>")+note("D",0,4)+note("F",1,4,"<chord/>")+note("E",0,4)+note("G",0,4,"<chord/>")+note("F",0,4)+note("A",0,4,"<chord/>"))
        rate=16000;t=np.arange(rate)/rate
        tones=[]
        for pair in [(60,64),(62,66),(64,67),(65,69)]:
            segment=np.zeros(rate)
            for n in pair:
                f=440*2**((n-69)/12)
                segment+=.26*np.sin(2*np.pi*f*t)+.12*np.sin(4*np.pi*f*t)
            ramp=np.minimum(1,np.minimum(t/.01,(1-t)/.01))
            tones.append(segment*ramp)
        buffer=io.BytesIO()
        with wave.open(buffer,"wb") as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(rate)
            wav.writeframes((np.concatenate(tones)*32767).astype("<i2").tobytes())
        with patch.dict(os.environ,{"NOTA_API_TOKEN":"test-only","NOTA_LONG_AUDIO_ENABLED":"false","NOTA_POLYPHONIC_AUDIO_ENABLED":"true"}):
            with TestClient(app.app) as client:
                result=client.post("/v1/analyze-files",files={"score":("piece.musicxml",score,"application/xml"),"audio":("piece.wav",buffer.getvalue(),"audio/wav")},data={"bpm":"60"},headers={"Authorization":"Bearer test-only"})
        self.assertEqual(result.status_code,200,result.text)
        data=result.json()
        self.assertEqual(data["score_input_type"],"musicxml")
        self.assertEqual(data["analysis_status"],"partial")
        self.assertGreaterEqual(data["audio_observations"]["polyphonic_observations"]["independent_pair_candidates"],3)
        self.assertIsNotNone(data["polyphonic_comparison"])
        self.assertGreaterEqual(data["polyphonic_comparison"]["matching_windows"],3)
        self.assertIsNone(data["professional_report"]["overall_grade_100"])


if __name__=="__main__":
    unittest.main()
