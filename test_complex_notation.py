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


class RegionalFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_region_failure_then_configured_fallback(self):
        import os, httpx
        from unittest.mock import patch
        from PIL import Image
        import score_omr_v3
        calls=[]
        def handler(request):
            calls.append(request.url.host)
            if request.url.host=="generativelanguage.googleapis.com":
                return httpx.Response(400,json={"error":{"message":"User location is not supported"}})
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop","message":{"content":'{"notes":[60,66],"events":[{"midi":60,"onset_beats":0,"duration_beats":1,"bar":1},{"midi":66,"onset_beats":1,"duration_beats":0.5,"bar":1}],"confidence":"high","warnings":[]}'}}]})
        env={"GEMINI_API_KEY":"test-only","GEMINI_MODEL":"gemini-test","GEMINI_BACKUP_MODEL":"","NOTA_ENABLE_VISION_FALLBACK":"true","OPENROUTER_API_KEY":"test-only","NOTA_OPENROUTER_VISION_MODEL":"test/vision","GROQ_API_KEY":""}
        state={}
        with patch.dict(os.environ,env):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                image=Image.new("RGB",(200,200),"white")
                for page in (1,2):
                    result=await score_omr_v3._gemini_page(image,page_number=page,exercise=None,client=client,provider_state=state)
                    self.assertEqual(result["notes"],[60,66])
                    self.assertTrue(result["needs_review"])
                    self.assertEqual(result["confidence"],"low")
        self.assertEqual(calls,["generativelanguage.googleapis.com","openrouter.ai","openrouter.ai"])

    async def test_no_configured_fallback_fails_without_inventing_notes(self):
        import os, httpx
        from unittest.mock import patch
        from PIL import Image
        from fastapi import HTTPException
        import score_omr_v3
        with patch.dict(os.environ,{"NOTA_ENABLE_VISION_FALLBACK":"false"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
                with self.assertRaises(HTTPException) as err:
                    await score_omr_v3._gemini_page(Image.new("RGB",(200,200)),page_number=1,exercise=None,client=client,provider_state={"gemini_disabled_reason":"gemini_400_region_unsupported"})
                self.assertEqual(err.exception.detail,"gemini_400_region_unsupported")


class ScoreSourceTests(unittest.TestCase):
    def archive(self, path="score.musicxml"):
        import io, zipfile
        result=io.BytesIO()
        with zipfile.ZipFile(result,"w",compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("META-INF/container.xml",'<container><rootfiles><rootfile full-path="'+path+'"/></rootfiles></container>')
            z.writestr(path,xml(note("F",1,6)+note("A",-1,6,"<chord/>")))
        return result.getvalue()

    def test_mxl_preserves_pitch_and_duration(self):
        from score_sources import read_score_document
        result=read_score_document(self.archive())
        self.assertEqual(result["notes"],[66,68])
        self.assertEqual([e["duration_beats"] for e in result["events"]],[1.5,1.5])

    def test_mxl_rejects_traversal(self):
        from score_sources import read_score_document
        with self.assertRaises(ValueError):
            read_score_document(self.archive("../score.musicxml"))

    def test_local_optical_engine_absent(self):
        from unittest.mock import patch
        from score_sources import read_optical_pdf
        with patch("score_sources.audiveris_binary",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"audiveris_not_installed"):
                read_optical_pdf(b"")

    def test_optical_adapter_export_is_unverified_and_child_has_no_keys(self):
        import fitz, subprocess
        from pathlib import Path
        from unittest.mock import patch
        from score_sources import read_optical_pdf
        with fitz.open() as doc:
            doc.new_page()
            raw=doc.tobytes()
        fixture=xml(note("F",1,6))
        def fake_run(command,**kwargs):
            self.assertIn("-transcribe",command)
            self.assertNotIn("GEMINI_API_KEY",kwargs["env"])
            self.assertNotIn("NOTA_API_TOKEN",kwargs["env"])
            target=Path(command[command.index("-output")+1])
            (target/"score.musicxml").write_bytes(fixture)
            return subprocess.CompletedProcess(command,0)
        with patch("score_sources.audiveris_binary",return_value="/opt/audiveris"),patch("score_sources.subprocess.run",side_effect=fake_run),patch.dict("os.environ",{"GEMINI_API_KEY":"test-only","NOTA_API_TOKEN":"test-only"}):
            score=read_optical_pdf(raw)
        self.assertEqual(score["notes"],[66])
        self.assertEqual(score["confidence"],"low")
        self.assertTrue(score["incomplete"])
        self.assertEqual(score["omr_engine"],"audiveris_local")


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_bridge_validated_and_low_confidence(self):
        import httpx
        from PIL import Image
        from unittest.mock import patch
        import score_omr_v3
        calls=[]
        def handler(request):
            self.assertEqual(str(request.url),"https://notai.uz/api/nota-omr-bridge")
            self.assertEqual(request.headers["Authorization"],"Bearer test-only")
            calls.append(request.method)
            return httpx.Response(200,json={"result":{"notes":[60,66],"events":[{"midi":60,"onset_beats":0,"duration_beats":1,"bar":1},{"midi":66,"onset_beats":1,"duration_beats":.5,"bar":1}],"confidence":"high","needs_review":False,"warnings":[]}})
        with patch.dict("os.environ",{"NOTA_API_TOKEN":"test-only","NOTA_ENABLE_VISION_FALLBACK":"true","NOTA_ENABLE_OMR_BRIDGE":"true"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                result=await score_omr_v3._optional_vision_fallback(Image.new("RGB",(200,200)),score_omr_v3.PROMPT,1,client,"gemini_400_region_unsupported")
        self.assertEqual(calls,["POST"])
        self.assertEqual(result["notes"],[60,66])
        self.assertEqual(result["confidence"],"low")
        self.assertTrue(result["needs_review"])
    async def test_bridge_rejects_invalid_notes(self):
        import httpx
        from PIL import Image
        from unittest.mock import patch
        import score_omr_v3
        with patch.dict("os.environ",{"NOTA_API_TOKEN":"test-only","NOTA_ENABLE_VISION_FALLBACK":"true","NOTA_ENABLE_OMR_BRIDGE":"true"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,json={"result":{"notes":[500],"confidence":"high"}}))) as client:
                result=await score_omr_v3._bridge_read(Image.new("RGB",(200,200)),score_omr_v3.PROMPT,1,client,"gemini_400_region_unsupported")
        self.assertIsNone(result)


class RemoteOpticalTests(unittest.IsolatedAsyncioTestCase):
    def fixture(self):
        return {"score":{"omr_engine":"audiveris_local","notes":[66,69],"events":[{"midi":66,"onset_beats":0,"duration_beats":.5},{"midi":69,"onset_beats":0,"duration_beats":.5}],"confidence":"high","warnings":["polyphony"]}}

    async def test_remote_worker_validates_and_retains_review_only_result(self):
        import httpx
        from unittest.mock import patch
        from remote_optical import read_remote_pdf, URL
        def handler(request):
            self.assertEqual(str(request.url),URL)
            self.assertEqual(request.headers["Authorization"],"Bearer test-only")
            self.assertEqual(request.content,b"%PDF-test")
            return httpx.Response(200,json=self.fixture())
        with patch.dict("os.environ",{"NOTA_ENABLE_OPTICAL_WORKER":"true","NOTA_OPTICAL_WORKER_TOKEN":"test-only"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                result=await read_remote_pdf(b"%PDF-test",client=client)
        self.assertEqual(result["notes"],[66,69])
        self.assertEqual(result["omr_engine"],"audiveris_remote")
        self.assertEqual(result["confidence"],"low")
        self.assertTrue(result["needs_review"])
        self.assertTrue(result["incomplete"])

    def test_invalid_remote_pitch_and_time_rejected(self):
        from remote_optical import validate_score
        for field,value in (("midi",999),("duration_beats",0),("onset_beats",-1),("duration_beats",float("nan"))):
            result=self.fixture()
            result["score"]["events"][0][field]=value
            with self.assertRaises(ValueError):
                validate_score(result)

    async def test_remote_worker_does_not_follow_redirect(self):
        import httpx
        from unittest.mock import patch
        from remote_optical import read_remote_pdf
        calls=[]
        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(302,headers={"Location":"https://example.org/"})
        with patch.dict("os.environ",{"NOTA_ENABLE_OPTICAL_WORKER":"true","NOTA_OPTICAL_WORKER_TOKEN":"test-only"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaisesRegex(RuntimeError,"optical_worker_http_302"):
                    await read_remote_pdf(b"%PDF-test",client=client)
        self.assertEqual(len(calls),1)


if __name__=="__main__":
    unittest.main()
