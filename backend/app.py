import os, uuid, subprocess, base64, asyncio
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from openai import OpenAI
import edge_tts

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", "/tmp/ai-narrator"))
DATA.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="AI解说大师")
batches = {}
MAX_BYTES = 200 * 1024 * 1024
VOICES = {"zh-CN":"zh-CN-YunxiNeural","en-US":"en-US-GuyNeural","ja-JP":"ja-JP-KeitaNeural","ko-KR":"ko-KR-InJoonNeural","fr-FR":"fr-FR-HenriNeural","es-ES":"es-ES-AlvaroNeural"}

def run_ffmpeg(*args):
    p = subprocess.run(["ffmpeg","-y",*map(str,args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="ignore")[-1200:])

def analyze(video: Path, style: str, language: str, extra: str) -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("服务器尚未配置 OPENAI_API_KEY")
    probe = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(video)],capture_output=True,text=True)
    duration = float(probe.stdout.strip() or 0)
    frames = []
    for i, t in enumerate([0, duration*.25, duration*.5, duration*.75, max(0,duration-1)]):
        frame = video.parent / f"frame_{uuid.uuid4().hex}_{i}.jpg"
        run_ffmpeg("-ss",t,"-i",video,"-frames:v",1,"-vf","scale=640:-1",frame)
        if frame.exists() and frame.stat().st_size:
            frames.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(frame.read_bytes()).decode()}})
            frame.unlink(missing_ok=True)
    prompt = f"你是专业短视频解说编导。根据视频关键帧写自然、连贯、原创的配音解说。风格：{style}。语言：{language}。要求：{extra or '无'}。不要编造画面无法确认的事实。只输出可朗读的解说词。"
    client = OpenAI(api_key=key)
    result = client.chat.completions.create(model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),messages=[{"role":"user","content":[{"type":"text","text":prompt},*frames]}],max_tokens=1000)
    return result.choices[0].message.content.strip()

async def process_job(batch_id, job_id, style, language, extra):
    job = batches[batch_id]["jobs"][job_id]
    job["status"] = "running"
    folder = DATA / batch_id
    source = folder / job["stored_name"]
    output = folder / (job_id + "_narrated.mp4")
    try:
        script = await asyncio.to_thread(analyze, source, style, language, extra)
        job["script"] = script
        audio = folder / (job_id + ".mp3")
        await edge_tts.Communicate(script, VOICES.get(language, VOICES["zh-CN"])).save(str(audio))
        run_ffmpeg("-i",source,"-i",audio,"-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-shortest","-movflags","+faststart",output)
        job.update(status="done",download_url=f"/jobs/{job_id}/download?batch_id={batch_id}")
    except Exception as exc:
        job.update(status="error",error=str(exc)[:500])

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT.parent / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/batch")
async def create_batch(background: BackgroundTasks, files: List[UploadFile] = File(...), style: str = Form("专业精彩解说"), language: str = Form("zh-CN"), extra: str = Form("")):
    if not files:
        raise HTTPException(400,"请先选择视频")
    if len(files) > 5:
        raise HTTPException(400,"单批最多处理5个视频")
    batch_id = uuid.uuid4().hex[:12]
    folder = DATA / batch_id
    folder.mkdir(parents=True)
    batches[batch_id] = {"jobs":{}}
    for upload in files:
        suffix = Path(upload.filename or "video.mp4").suffix.lower()
        if suffix not in {".mp4",".mov",".m4v",".webm",".mkv",".avi"}:
            raise HTTPException(400,f"不支持的视频格式：{suffix}")
        job_id = uuid.uuid4().hex[:10]
        target = folder / (job_id + suffix)
        size = 0
        with target.open("wb") as stream:
            while chunk := await upload.read(1024*1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    target.unlink(missing_ok=True)
                    raise HTTPException(413,"单个视频不能超过200MB")
                stream.write(chunk)
        batches[batch_id]["jobs"][job_id] = {"filename":upload.filename,"stored_name":target.name,"status":"queued"}
        background.add_task(process_job,batch_id,job_id,style,language,extra)
    return {"batch_id":batch_id}

@app.get("/batches/{batch_id}")
def batch_status(batch_id: str):
    if batch_id not in batches:
        raise HTTPException(404,"任务不存在或服务已重启")
    return {"batch_id":batch_id,"jobs":[{"id":key,**{k:v for k,v in value.items() if k!="stored_name"}} for key,value in batches[batch_id]["jobs"].items()]}

@app.get("/jobs/{job_id}/download")
def download(job_id: str, batch_id: str):
    if batch_id not in batches or job_id not in batches[batch_id]["jobs"]:
        raise HTTPException(404,"文件不存在")
    job = batches[batch_id]["jobs"][job_id]
    path = DATA / batch_id / (job_id + "_narrated.mp4")
    if job["status"] != "done" or not path.exists():
        raise HTTPException(404,"视频尚未完成")
    return FileResponse(path,media_type="video/mp4",filename=Path(job["filename"]).stem+"_解说版.mp4")
