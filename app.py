from flask import Flask, render_template, request, send_file, redirect, flash, url_for, session
import os
from model import process_audio_and_generate_report

# ================================
# Flask App Initialization
# ================================
app = Flask(__name__)
app.secret_key = "supersecret"

# ================================
# Upload Folder Setup
# ================================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global variables to store last report
last_report_file = None
last_report_data = None

# ================================
# Routes
# ================================
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/patient_info", methods=["GET"])
def patient_info():
    # Get parameters from URL if passed
    name = request.args.get("patient_name", "")
    age = request.args.get("patient_age", "")
    return render_template("patient_info.html", name=name, age=age)

@app.route("/record", methods=["GET"])
def record():
    # Get patient info from query parameters
    patient_name = request.args.get("patient_name", "Unknown")
    patient_age = request.args.get("patient_age", "Unknown")
    return render_template("voice_record.html", patient_name=patient_name, patient_age=patient_age)

@app.route("/predict", methods=["POST"])
def predict():
    global last_report_file, last_report_data

    # Check for uploaded files
    if "before" not in request.files or "after" not in request.files:
        flash("Please upload both Normal and Affected audio files.")
        return redirect(url_for("record"))

    before_audio = request.files["before"]
    after_audio = request.files["after"]
    patient_name = request.form.get("patient_name", "Unknown")
    patient_age = request.form.get("patient_age", "Unknown")

    # Validate file selection
    if before_audio.filename == "" or after_audio.filename == "":
        flash("No file selected for one or both audio fields.")
        return redirect(url_for("record"))

    # Restrict file types
    allowed_ext = (".wav", ".flac", ".ogg", ".opus")
    if not (before_audio.filename.lower().endswith(allowed_ext) and
            after_audio.filename.lower().endswith(allowed_ext)):
        flash("Only .wav, .flac, .opus, or .ogg files are allowed.")
        return redirect(url_for("record"))

    # Save uploaded files
    before_path = os.path.join(UPLOAD_FOLDER, f"before_{before_audio.filename}")
    after_path = os.path.join(UPLOAD_FOLDER, f"after_{after_audio.filename}")
    before_audio.save(before_path)
    after_audio.save(after_path)

    try:
        # Process audio and generate PDF report
        pdf_file, report = process_audio_and_generate_report(
            before_path, after_path, patient_name, patient_age
        )

        # Ensure we have an absolute path and store in session
        last_report_file = os.path.abspath(pdf_file)
        last_report_data = report
        
        # Also store in session for better reliability
        session['pdf_file'] = last_report_file
        
        print(f"PDF generated at: {last_report_file}")
        print(f"File exists: {os.path.exists(last_report_file)}")

        # Render result page with analysis report
        return render_template("result.html", report=report)

    except Exception as e:
        flash(f"Error during processing: {str(e)}")
        return redirect(url_for("record"))

@app.route("/download")
def download():
    global last_report_file
    
    # Try to get from session first, then fall back to global variable
    pdf_file = session.get('pdf_file', last_report_file)
    
    # Debug print to see what's happening
    print(f"Download route called. pdf_file: {pdf_file}")
    
    if pdf_file and os.path.exists(pdf_file):
        print(f"File exists: {pdf_file}")
        try:
            return send_file(
                pdf_file, 
                as_attachment=True,
                download_name=f"parkinsons_report_{os.path.basename(pdf_file)}"
            )
        except Exception as e:
            print(f"Error sending file: {str(e)}")
            flash(f"Error downloading report: {str(e)}")
            return redirect(url_for("record"))
    else:
        print(f"File not found or doesn't exist. Path: {pdf_file}")
        flash("No report available. Please upload audio first.")
        return redirect(url_for("record"))

# ================================
# Run Flask Server
# ================================
if __name__ == "__main__":
    app.run(debug=True)