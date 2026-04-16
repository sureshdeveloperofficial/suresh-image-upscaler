import os
import sys
import uuid
import tempfile
from pathlib import Path
from flask import (
    Flask,
    render_template,
    request,
    send_file,
    jsonify,
    send_from_directory,
)
from werkzeug.utils import secure_filename
import threading
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

from main import ImageSuperResolution, create_isr
from image_classifier import ImageType

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

isr_instances = {}
processing_lock = threading.Lock()


def get_isr(scale_factor):
    global isr_instances
    if scale_factor not in isr_instances:
        with processing_lock:
            if scale_factor not in isr_instances:
                logger.info(f"Creating ISR with scale_factor={scale_factor}")
                isr_instances[scale_factor] = create_isr(scale_factor=scale_factor)
    return isr_instances[scale_factor]


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    try:
        logger.info("Upload request received")

        if "file" not in request.files:
            logger.error("No file in request")
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if file.filename == "":
            logger.error("Empty filename")
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            logger.error(f"Invalid file type: {file.filename}")
            return jsonify({"error": "Invalid file type"}), 400

        filename = secure_filename(file.filename)
        scale_factor = int(request.form.get("scale", 2))

        unique_name = f"{uuid.uuid4().hex}_{filename}"
        input_path = UPLOAD_DIR / unique_name
        output_path = UPLOAD_DIR / f"upscaled_{unique_name}"

        logger.info(f"Saving input to: {input_path}")
        file.save(str(input_path))

        if not input_path.exists():
            logger.error(f"File not saved: {input_path}")
            return jsonify({"error": "Failed to save file"}), 500

        isr_instance = get_isr(scale_factor)
        logger.info(f"Starting upscaling with {scale_factor}x")

        result = isr_instance.upscale(str(input_path), str(output_path))

        if not output_path.exists():
            logger.error(f"Output file not created: {output_path}")
            return jsonify({"error": "Upscaling failed - output not created"}), 500

        classification = isr_instance.classify(result)

        from PIL import Image

        with Image.open(output_path) as img:
            output_dims = f"{img.width} × {img.height}"

        logger.info(f"Upscaling complete: {output_dims}")

        return jsonify(
            {
                "success": True,
                "output_url": f"/download/{unique_name}",
                "detected_type": classification.image_type.value,
                "confidence": round(classification.confidence, 2),
                "output_dims": output_dims,
            }
        )

    except Exception as e:
        logger.exception("Upload failed")
        return jsonify({"error": str(e)}), 500


@app.route("/download/<filename>")
def download(filename):
    filepath = UPLOAD_DIR / f"upscaled_{filename}"
    if filepath.exists():
        return send_file(filepath, as_attachment=True)
    return jsonify({"error": "File not found"}), 404


@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    print("=" * 50)
    print("Image Super Resolution Web App")
    print("=" * 50)
    print("Open http://localhost:5000 in your browser")
    print("=" * 50)
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True, reloader_type="stat")
