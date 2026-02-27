import pandas as pd
import numpy as np
import librosa, matplotlib.pyplot as plt
import librosa.display
from fpdf import FPDF
from sklearn.ensemble import RandomForestRegressor
import zipfile, glob, os
from datetime import datetime
from scipy.io import wavfile


# ================================
# Step 1: Load dataset and train model once
# ================================
def train_model():
    dataset_zip_path = "dataset/Dataset.zip"
    if os.path.exists(dataset_zip_path):
        with zipfile.ZipFile(dataset_zip_path, "r") as zip_ref:
            zip_ref.extractall("dataset")
    
    data_files = glob.glob("dataset/*.data")
    if not data_files:
        raise Exception("No dataset file found!")
    
    df = pd.read_csv(data_files[0])
    target_col = 'total_UPDRS' if 'total_UPDRS' in df.columns else df.columns[-1]
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    X = df[numeric_cols]
    y = df[target_col]
    
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)
    return model, X


model, X = train_model()


# ================================
# Step 2: Feature Extraction
# ================================
def extract_features(file_path):
    """Extract dataset-compatible features and table display values."""
    
    # Load audio using scipy (better WAV compatibility)
    try:
        sr, y = wavfile.read(file_path)
        print(f"✅ Loaded with scipy: {file_path}")
        print(f"   Sample rate: {sr}, Shape: {y.shape}, Type: {y.dtype}")
        
        # Convert to float32 and normalize
        if y.dtype == np.int16:
            y = y.astype(np.float32) / 32768.0
        elif y.dtype == np.int32:
            y = y.astype(np.float32) / 2147483648.0
        elif y.dtype == np.uint8:
            y = (y.astype(np.float32) - 128) / 128.0
        else:
            y = y.astype(np.float32)
        
        # Convert stereo to mono if needed
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
        
    except Exception as e:
        print(f"⚠️ scipy failed, trying librosa: {str(e)}")
        # Fallback to librosa
        y, sr = librosa.load(file_path, sr=None)
    
    # Extract pitch using librosa.yin
    pitch = librosa.yin(y, fmin=50, fmax=500, sr=sr)
    
    # Features for ML model
    features = {}
    features['MDVP:Fo(Hz)'] = np.mean(pitch)
    features['MDVP:Jitter(Abs)'] = np.std(pitch)
    features['MDVP:Shimmer'] = np.mean(librosa.feature.rms(y=y))
    
    # Calculate display values for table (real audio features)
    mean_pitch = np.mean(pitch[pitch > 0]) if np.any(pitch > 0) else 0.0
    jitter = np.std(pitch) if len(pitch) > 0 else 0.0
    shimmer = features['MDVP:Shimmer']
    
    print(f"   Features - Mean Pitch: {mean_pitch:.2f}, Jitter: {jitter:.4f}, Shimmer: {shimmer:.4f}")
    
    return features, mean_pitch, jitter, shimmer


def build_full_feature_row(user_features):
    data = {}
    for col in X.columns:
        if col in user_features:
            data[col] = user_features[col]
        else:
            data[col] = X[col].mean()
    return data


# ================================
# Step 3: Risk & Summaries
# ================================
def get_risk_label(pred_score, max_score=100, threshold=30):
    """Calculate risk score as percentage out of 100"""
    risk_score = min(pred_score / max_score * 100, 100)
    
    # Determine label and color based on risk
    if pred_score > threshold:
        label = "Parkinson's Detected"
        color = "red"
    else:
        label = "Healthy"
        color = "green"
    
    return round(risk_score, 2), label, color


def generate_audio_summary(label, risk_score, audio_type="Normal"):
    if label == "Healthy":
        return f"The {audio_type} voice is healthy and shows normal vocal characteristics."
    else:
        if risk_score < 50:
            desc = "mild vocal irregularities detected; monitoring recommended."
        elif risk_score < 75:
            desc = "moderate vocal irregularities; consult a specialist."
        else:
            desc = "significant vocal irregularities; immediate medical consultation advised."
        return f"The {audio_type} voice shows signs of Parkinson's: {desc}"


# ================================
# Step 4: Spectrogram
# ================================
def save_spectrogram(audio_file, title, output_file):
    # Load audio with scipy first
    try:
        sr, y = wavfile.read(audio_file)
        
        # Convert to float32 and normalize
        if y.dtype == np.int16:
            y = y.astype(np.float32) / 32768.0
        elif y.dtype == np.int32:
            y = y.astype(np.float32) / 2147483648.0
        elif y.dtype == np.uint8:
            y = (y.astype(np.float32) - 128) / 128.0
        else:
            y = y.astype(np.float32)
        
        # Convert stereo to mono if needed
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
            
    except Exception as e:
        print(f"⚠️ scipy failed for spectrogram, using librosa: {str(e)}")
        y, sr = librosa.load(audio_file, sr=None)
    
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048,
                                       hop_length=512, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    plt.figure(figsize=(6, 4))
    librosa.display.specshow(S_dB, sr=sr, hop_length=512,
                            x_axis="time", y_axis="mel", cmap="magma")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close()


# ================================
# Step 5: PDF Generator
# ================================
def sanitize(text):
    if text is None:
        return ""
    replacements = {"—":"-","–":"-","'":"'","'":"'",""":'"',""":'"',"…":"..."}
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    text = text.encode("latin-1", "ignore").decode("latin-1")
    return text


def process_audio_and_generate_report(before_audio, after_audio, patient_name, patient_age):
    # Create reports directory
    reports_dir = os.path.join(os.getcwd(), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    # Generate unique filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_filename = f"parkinsons_report_{patient_name.replace(' ', '_')}_{timestamp}.pdf"
    pdf_file = os.path.join(reports_dir, pdf_filename)
    
    # Spectrogram paths
    before_spec_path = os.path.join(reports_dir, f"before_spec_{timestamp}.png")
    after_spec_path = os.path.join(reports_dir, f"after_spec_{timestamp}.png")
    
    # Extract features for ML
    before_feat, before_mean_pitch, before_jitter, before_shimmer = extract_features(before_audio)
    after_feat, after_mean_pitch, after_jitter, after_shimmer = extract_features(after_audio)
    
    before_filled = build_full_feature_row(before_feat)
    after_filled = build_full_feature_row(after_feat)
    
    before_df = pd.DataFrame([before_filled], columns=X.columns)
    after_df = pd.DataFrame([after_filled], columns=X.columns)
    
    # ML Predictions
    before_pred = model.predict(before_df)[0]
    after_pred = model.predict(after_df)[0]
    
    print(f"   ML Predictions - Before UPDRS: {before_pred:.2f}, After UPDRS: {after_pred:.2f}")
    
    # Calculate risk scores (SINGLE SOURCE OF TRUTH - out of 100)
    before_risk, before_label, before_color = get_risk_label(before_pred)
    after_risk, after_label, after_color = get_risk_label(after_pred)
    
    # Create table values with BOTH total_UPDRS and risk percentage
    before_table = {
        "Mean Pitch": round(before_mean_pitch, 4),
        "Jitter": round(before_jitter, 4),
        "Shimmer": round(before_shimmer, 4),
        "Total UPDRS": round(before_pred, 2),
        "Risk Score": f"{before_risk*100}%"
    }
    
    after_table = {
        "Mean Pitch": round(after_mean_pitch, 4),
        "Jitter": round(after_jitter, 4),
        "Shimmer": round(after_shimmer, 4),
        "Total UPDRS": round(after_pred, 2),
        "Risk Score": f"{after_risk*100}%"
    }
    
    # Summaries
    before_summary_text = generate_audio_summary(before_label, before_risk, "Normal Audio")
    after_summary_text = generate_audio_summary(after_label, after_risk, "Affected Audio")
    
    # Comparison
    if before_risk < after_risk:
        comparison_text = f"Affected audio shows higher risk ({after_risk}%) compared to normal audio ({before_risk}%)."
    elif before_risk > after_risk:
        comparison_text = f"Normal audio shows slightly higher risk ({before_risk}%) compared to affected audio ({after_risk}%)."
    else:
        comparison_text = "Both audio samples show similar risk levels."
    
    # Generate spectrograms
    save_spectrogram(before_audio, "Normal Audio Spectrogram", before_spec_path)
    save_spectrogram(after_audio, "Affected Audio Spectrogram", after_spec_path)
    
    # Calculate average risk (already out of 100)
    avg_risk = round((before_risk + after_risk) / 2, 2)
    avg_updrs = round((before_pred + after_pred) / 2, 2)
    
    # Final summary with percentages out of 100
    final_summary = (
        f"Patient {patient_name}: Age {patient_age}, underwent Parkinsons voice assessment "
        f"using normal and affected speech samples. The normal audio was classified as {before_label} "
        f"with {before_risk*100}% risk (UPDRS: {round(before_pred, 2)}), the affected audio as {after_label} "
        f"with {after_risk*100}% risk (UPDRS: {round(after_pred, 2)}). "
        f"The average risk score is {avg_risk*100}% with average UPDRS of {avg_updrs}. "
    )
    
    if abs(before_risk - after_risk) < 5:
        final_summary += "Both audio samples are at similar levels."
    elif after_risk > before_risk:
        final_summary += "The affected audio shows higher Parkinson's risk than the normal audio."
    else:
        final_summary += "The normal audio unexpectedly shows higher Parkinson's risk than the affected audio."
    
    # ================================
    # Create PDF Report
    # ================================
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, sanitize("Parkinson's Disease Prediction Report"), ln=True, align='C')
    pdf.set_font('Arial', '', 12)
    pdf.ln(5)
    pdf.cell(0, 10, sanitize(f"Patient Name: {patient_name}"), ln=True)
    pdf.cell(0, 10, sanitize(f"Patient Age: {patient_age}"), ln=True)
    pdf.ln(5)
    pdf.cell(0, 10, sanitize(f"Normal Audio File: {os.path.basename(before_audio)}"), ln=True)
    pdf.cell(0, 10, sanitize(f"Affected Audio File: {os.path.basename(after_audio)}"), ln=True)
    pdf.ln(8)
    
    # Audio Summary
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, sanitize("Audio Summary:"), ln=True)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 10, sanitize(before_summary_text + "\n" + after_summary_text))
    pdf.ln(4)
    
    # Comparison Summary
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, sanitize("Comparison Summary:"), ln=True)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 10, sanitize(comparison_text))
    pdf.ln(8)
    
    # Final Summary
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, sanitize("Final Summary:"), ln=True)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 10, sanitize(final_summary))
    pdf.ln(8)
    
    # ================================
    # Normal Audio Table (WITH TOTAL UPDRS)
    # ================================
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Normal Audio Features:", ln=True)
    
    # Updated column widths to fit 5 columns
    col_widths = [38, 30, 30, 38, 34]
    headers = ["Mean Pitch", "Jitter", "Shimmer", "Total UPDRS", "Risk Score"]
    
    pdf.set_font("Arial", "B", 10)
    for i, header in enumerate(headers):
        pdf.cell(col_widths[i], 10, header, 1, 0, "C")
    pdf.ln()
    
    pdf.set_font("Arial", "", 10)
    pdf.cell(col_widths[0], 10, str(before_table["Mean Pitch"]), 1, 0, "C")
    pdf.cell(col_widths[1], 10, str(before_table["Jitter"]), 1, 0, "C")
    pdf.cell(col_widths[2], 10, str(before_table["Shimmer"]), 1, 0, "C")
    pdf.cell(col_widths[3], 10, str(before_table["Total UPDRS"]), 1, 0, "C")
    pdf.cell(col_widths[4], 10, str(before_table["Risk Score"]), 1, 0, "C")
    pdf.ln(12)
    
    # ================================
    # Affected Audio Table (WITH TOTAL UPDRS)
    # ================================
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Affected Audio Features:", ln=True)
    
    pdf.set_font("Arial", "B", 10)
    for i, header in enumerate(headers):
        pdf.cell(col_widths[i], 10, header, 1, 0, "C")
    pdf.ln()
    
    pdf.set_font("Arial", "", 10)
    pdf.cell(col_widths[0], 10, str(after_table["Mean Pitch"]), 1, 0, "C")
    pdf.cell(col_widths[1], 10, str(after_table["Jitter"]), 1, 0, "C")
    pdf.cell(col_widths[2], 10, str(after_table["Shimmer"]), 1, 0, "C")
    pdf.cell(col_widths[3], 10, str(after_table["Total UPDRS"]), 1, 0, "C")
    pdf.cell(col_widths[4], 10, str(after_table["Risk Score"]), 1, 0, "C")
    pdf.ln(12)
    
    # ================================
    # Spectrograms Page
    # ================================
    pdf.add_page()
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, sanitize("Spectrograms:"), ln=True)
    pdf.cell(0, 10, sanitize("Normal Audio Spectrogram:"), ln=True)
    pdf.image(before_spec_path, x=30, w=150)
    pdf.ln(15)
    pdf.cell(0, 10, sanitize("Affected Audio Spectrogram:"), ln=True)
    pdf.image(after_spec_path, x=30, w=150)
    
    # Save PDF
    pdf.output(pdf_file)
    
    # Verify file creation
    if not os.path.exists(pdf_file):
        raise Exception(f"PDF file was not created at {pdf_file}")
    
    print(f"✅ PDF successfully created at: {pdf_file}")
    print(f"✅ File size: {os.path.getsize(pdf_file)} bytes")
    
    # Return results for frontend (percentages already out of 100)
    report = {
        "patient_name": patient_name,
        "patient_age": patient_age,
        "before_score": f"{before_risk}%",
        "after_score": f"{after_risk}%",
        "before_updrs": round(before_pred, 2),
        "after_updrs": round(after_pred, 2),
        "before_color": before_color,
        "after_color": after_color,
        "before_label": before_label,
        "after_label": after_label,
        "final_summary": final_summary
    }
    
    return os.path.abspath(pdf_file), report
