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
from flask import Blueprint, Flask, after_this_request, jsonify, request, send_file
from flask_cors import CORS
from gridfs import GridFSBucket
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

video_bp = Blueprint("video_service", __name__, url_prefix="/api/video")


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


@video_bp.get("/studio")
def serve_studio():
    html_path = BASE_DIR / "studio.html"
    if not html_path.exists():
        return jsonify({"error": "studio.html not found."}), 404
    return send_file(html_path, mimetype="text/html")


@video_bp.get("/images")
def list_cloudinary_images():
    folder = request.args.get("folder", "").strip()
    try:
        params = {"type": "upload", "max_results": 40}
        if folder:
            params["prefix"] = f"{folder}/"
        res = cloudinary.api.resources(**params)

        items = []
        for r in res.get("resources", []):
            thumb_url, _ = cloudinary.utils.cloudinary_url(
                r["public_id"],
                transformation=[{"width": 240, "height": 160, "crop": "fill", "quality": "auto"}],
            )
            items.append({"public_id": r["public_id"], "thumb": thumb_url})
        return jsonify({"images": items})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@video_bp.get("/tracks")
def list_mongo_tracks():
    client = MongoClient(os.getenv("MONGO_URI"))
    try:
        db = client.get_default_database()
        files = db["audio_tracks.files"].find({}, {"_id": 1, "filename": 1}).limit(50)
        tracks = [{"id": str(f["_id"]), "name": f.get("filename", str(f["_id"]))} for f in files]
        return jsonify({"tracks": tracks})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        client.close()


@video_bp.post("/render")
def render_video():
    data = request.get_json(silent=True) or {}
    folder = data.get("folder", "samples").strip()
    selected_ids = data.get("selected_ids", [])
    image_count = int(data.get("image_count", 4))
    text = data.get("text", "Dynamic Video Preview")
    text_animation = data.get("text_animation", "slide_up")
    audio_id = data.get("audio_id")
    mode = data.get("mode", "preview")

    job_dir = os.path.join("temp_renders", str(int(time.time() * 1000)))
    os.makedirs(job_dir, exist_ok=True)

    @after_this_request
    def cleanup(response):
        shutil.rmtree(job_dir, ignore_errors=True)
        return response

    try:
        if selected_ids:
            chosen_ids = list(selected_ids)
            random.shuffle(chosen_ids)
        else:
            params = {"type": "upload", "max_results": 30}
            if folder:
                params["prefix"] = f"{folder}/"
            res = cloudinary.api.resources(**params)
            resources = res.get("resources", [])
            if not resources:
                return jsonify({"error": "No images found in Cloudinary."}), 404
            picked = random.sample(resources, min(image_count, len(resources)))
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
        if audio_id:
            download_mp3_from_mongo(audio_id, audio_path)
            has_audio = True

        safe_text = text.replace(":", "\\:").replace("'", "")
        base_style = f"drawtext=text='{safe_text}':fontcolor=white:fontsize=54:box=1:boxcolor=black@0.5:boxborderw=12"

        if text_animation == "slide_up":
            text_filter = f"{base_style}:x=(w-text_w)/2:y='if(lt(t,2), h-((h/2)*(t/2)), h/2)'"
        elif text_animation == "scroll_left":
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

        return send_file(
            output_path,
            mimetype="video/mp4",
            as_attachment=(mode == "extract"),
            download_name="generated-video.mp4",
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Standalone execution support
if __name__ == "__main__":
    app = Flask(__name__)
    CORS(app)
    app.register_blueprint(video_bp)
    app.run(port=5000, debug=True)
