import os
import random
import shutil
import subprocess
import time
from pathlib import Path
import requests
import cloudinary
import cloudinary.api
import cloudinary.utils
import imageio_ffmpeg
from bson import ObjectId
from dotenv import load_dotenv
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gridfs import GridFSBucket
from pydantic import BaseModel
from pymongo import MongoClient

load_dotenv()

cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME"),
    api_key=os.getenv("CLOUDINARY_API_KEY"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET"),
    secure=True,
)
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
BASE_DIR = Path(__file__).resolve().parent

router = APIRouter(prefix="/api/video", tags=["Video Generator"])


class RenderRequest(BaseModel):
    folder: str = "samples"
    selected_ids: list[str] = []
    image_count: int = 4
    text: str = "Dynamic Video Preview"
    text_animation: str = "slide_up"
    audio_id: str | None = None
    mode: str = "preview"


def get_random_cloudinary_url(public_id: str) -> str:
    effects = [
        {"effect": "art:audrey"},
        {"effect": "vignette:30"},
        {"effect": "vibrance:40"},
        {"effect": "sepia:50"},
        {"effect": "improve"},
    ]
    url, _ = cloudinary.utils.cloudinary_url(
        public_id,
        transformation=[
            {"width": 1280, "height": 720, "crop": "fill", "gravity": "auto"},
            random.choice(effects),
            {"fetch_format": "jpg", "quality": "auto"},
        ],
    )
    return url


def download_mp3_from_mongo(audio_id: str, dest_path: str):
    client = MongoClient(os.getenv("MONGO_URI"))
    try:
        db = client.get_default_database()
        bucket = GridFSBucket(db, bucket_name="audio_tracks")
        with open(dest_path, "wb") as f:
            bucket.download_to_stream(ObjectId(audio_id), f)
    finally:
        client.close()


# Serve the external studio.html file
@router.get("/studio")
def serve_studio():
    html_path = BASE_DIR / "studio.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="studio.html not found.")
    return FileResponse(html_path, media_type="text/html")


@router.get("/images")
def list_cloudinary_images(folder: str = ""):
    try:
        params = {"type": "upload", "max_results": 40}
        if folder.strip():
            params["prefix"] = f"{folder.strip()}/"
        res = cloudinary.api.resources(**params)

        items = []
        for r in res.get("resources", []):
            thumb_url, _ = cloudinary.utils.cloudinary_url(
                r["public_id"],
                transformation=[{"width": 240, "height": 160, "crop": "fill", "quality": "auto"}],
            )
            items.append({"public_id": r["public_id"], "thumb": thumb_url})
        return {"images": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/tracks")
def list_mongo_tracks():
    client = MongoClient(os.getenv("MONGO_URI"))
    try:
        db = client.get_default_database()
        files = db["audio_tracks.files"].find({}, {"_id": 1, "filename": 1}).limit(50)
        tracks = [{"id": str(f["_id"]), "name": f.get("filename", str(f["_id"]))} for f in files]
        return {"tracks": tracks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        client.close()


@router.post("/render")
def render_video(req: RenderRequest, background_tasks: BackgroundTasks):
    job_dir = os.path.join("temp_renders", str(int(time.time() * 1000)))
    os.makedirs(job_dir, exist_ok=True)

    try:
        if req.selected_ids:
            chosen_ids = list(req.selected_ids)
            random.shuffle(chosen_ids)
        else:
            params = {"type": "upload", "max_results": 30}
            if req.folder.strip():
                params["prefix"] = f"{req.folder.strip()}/"
            res = cloudinary.api.resources(**params)
            resources = res.get("resources", [])
            if not resources:
                raise HTTPException(status_code=404, detail="No images found in Cloudinary.")
            picked = random.sample(resources, min(req.image_count, len(resources)))
            chosen_ids = [item["public_id"] for item in picked]

        local_images = []
        for idx, pub_id in enumerate(chosen_ids):
            img_url = get_random_cloudinary_url(pub_id)
            img_path = os.path.join(job_dir, f"img_{idx}.jpg")
            img_data = requests.get(img_url, timeout=15).content
            with open(img_path, "wb") as f:
                f.write(img_data)
            local_images.append(img_path)

        audio_path = os.path.join(job_dir, "track.mp3")
        has_audio = False
        if req.audio_id:
            download_mp3_from_mongo(req.audio_id, audio_path)
            has_audio = True

        safe_text = req.text.replace(":", "\\:").replace("'", "")
        base_style = f"drawtext=text='{safe_text}':fontcolor=white:fontsize=54:box=1:boxcolor=black@0.5:boxborderw=12"

        if req.text_animation == "slide_up":
            text_filter = f"{base_style}:x=(w-text_w)/2:y='if(lt(t,2), h-((h/2)*(t/2)), h/2)'"
        elif req.text_animation == "scroll_left":
            text_filter = f"{base_style}:y=(h-text_h)/2:x='w-(t*250)'"
        else:
            text_filter = f"{base_style}:x=(w-text_w)/2:y=(h-text_h)/2:alpha='if(lt(t,1.5), t/1.5, 1)'"

        output_path = os.path.join(job_dir, "output.mp4")
        cmd = [FFMPEG_BIN, "-y"]

        for img in local_images:
            cmd.extend(["-loop", "1", "-t", "3", "-i", img])

        if has_audio:
            cmd.extend(["-i", audio_path])

        scale_filters = [f"[{i}:v]scale=1280:720,setsar=1[v{i}]" for i in range(len(local_images))]
        concat_inputs = "".join([f"[v{i}]" for i in range(len(local_images))])
        filter_complex = (
            f"{';'.join(scale_filters)};"
            f"{concat_inputs}concat=n={len(local_images)}:v=1:a=0[basev];"
            f"[basev]{text_filter}[outv]"
        )

        cmd.extend(["-filter_complex", filter_complex, "-map", "[outv]"])
        if has_audio:
            cmd.extend(["-map", f"{len(local_images)}:a", "-shortest"])

        cmd.extend([
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-r", "30",
            "-movflags", "+faststart",
            output_path,
        ])

        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        background_tasks.add_task(shutil.rmtree, job_dir, True)

        disposition = "attachment" if req.mode == "extract" else "inline"
        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            filename="generated-video.mp4",
            content_disposition_type=disposition,
        )

    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)
