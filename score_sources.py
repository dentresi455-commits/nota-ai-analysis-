"""Bounded MusicXML/MXL input and optional local Audiveris optical transcription.
No archive extraction, shell commands, provider credentials or network calls.
Optical results remain unverified estimates, not teacher-validated scores.
"""
import io
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import zipfile
from xml.etree import ElementTree as ET
from musicxml_score import read_musicxml

MAX_XML=8*1024*1024
MAX_ARCHIVE=16*1024*1024

def read_score_document(raw):
    if not raw or len(raw)>MAX_ARCHIVE:
        raise ValueError("score_document_size_limit")
    if not raw.startswith(b"PK"):
        return read_musicxml(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=z.infolist()
        if len(entries)>64 or sum(i.file_size for i in entries)>32*1024*1024:
            raise ValueError("musicxml_archive_limit")
        names=[i.filename for i in entries]
        if len(set(names))!=len(names):
            raise ValueError("musicxml_duplicate_entry")
        container=z.getinfo("META-INF/container.xml")
        if container.file_size>65536:
            raise ValueError("musicxml_container_limit")
        manifest=z.read(container)
        if b"<!DOCTYPE" in manifest.upper() or b"<!ENTITY" in manifest.upper() or b"\x00" in manifest:
            raise ValueError("musicxml_unsafe_container")
        root=ET.fromstring(manifest)
        files=[n.get("full-path") for n in root.iter() if n.tag.rsplit("}",1)[-1]=="rootfile" and n.get("full-path")]
        if len(files)!=1:
            raise ValueError("musicxml_archive_root_ambiguous")
        name=files[0]
        path=PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("musicxml_archive_root_invalid")
        info=z.getinfo(name)
        if info.file_size>MAX_XML or info.is_dir():
            raise ValueError("musicxml_archive_root_limit")
        return read_musicxml(z.read(info))

def audiveris_binary():
    path=os.getenv("NOTA_AUDIVERIS_BIN","").strip()
    if path and os.path.isabs(path) and os.path.isfile(path) and os.access(path,os.X_OK):
        return path
    return None

def read_optical_pdf(raw, *, timeout=50):
    binary=audiveris_binary()
    if not binary:
        raise RuntimeError("audiveris_not_installed")
    import fitz
    with fitz.open(stream=raw,filetype="pdf") as doc:
        # Bound local engine memory and runtime. Larger documents still use
        # system-by-system OMR, with checkpoints.
        if doc.needs_pass or not 1<=len(doc)<=4:
            raise ValueError("audiveris_page_limit")
    with tempfile.TemporaryDirectory(prefix="nota_omr_") as directory:
        root=Path(directory)
        source=root/"score.pdf";source.write_bytes(raw)
        target=root/"result";target.mkdir()
        # The child receives no service or provider credentials.
        env={k:v for k,v in os.environ.items() if k in ("PATH","LANG","LC_ALL","JAVA_HOME","LD_LIBRARY_PATH","TESSDATA_PREFIX")}
        try: heap=max(192,min(1024,int(os.getenv("NOTA_AUDIVERIS_HEAP_MB","1024"))))
        except ValueError: heap=1024
        options=f"-Xms32m -Xmx{heap}m -XX:ActiveProcessorCount=2 -Djava.awt.headless=true"
        env.update(HOME=str(root),XDG_CONFIG_HOME=str(root/"config"),XDG_CACHE_HOME=str(root/"cache"),XDG_DATA_HOME=str(root/"data"),JAVA_TOOL_OPTIONS=options,_JAVA_OPTIONS=options,OMP_THREAD_LIMIT="1")
        command=[binary,"-batch","-transcribe","-export","-output",str(target),"--",str(source)]
        with (root/"engine.log").open("wb") as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                  timeout=max(1,min(120,float(timeout))),env=env,check=False)
        if result.returncode:
            raise RuntimeError("audiveris_exit_"+str(result.returncode))
        outputs=[p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in (".mxl",".xml",".musicxml")]
        # Multiple books/movements need explicit selection; do not silently
        # select the first file or assign missing pages an invented score.
        if len(outputs)!=1 or outputs[0].stat().st_size>MAX_ARCHIVE:
            raise ValueError("audiveris_export_ambiguous")
        score=read_score_document(outputs[0].read_bytes())
    score["confidence"]="low"
    score["needs_review"]=True
    score["incomplete"]=True
    score["stop_reason"]="optical_transcription_requires_review"
    score["transcription_status"]="estimated_unverified"
    score["timing_status"]="estimated_from_omr"
    score["omr_engine"]="audiveris_local"
    score["warnings"]=sorted(set(score.get("warnings",[])+["optical_transcription_requires_review"]))
    return score
