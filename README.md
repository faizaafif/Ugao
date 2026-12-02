# Ugao: Plant Disease Detection and Farmer Advisory

Ugao checks a photo of an Apple, Corn, Potato or Tomato leaf and shows:
- the disease (21 classes);
- a heatmap of where the model looked;
- how much of the leaf is affected;
- a weather-based risk score.

It also has a farming chatbot that answers in English, Hindi or Marathi. Everything is free and runs locally: PyTorch (EfficientNet-B4), Streamlit, SQLite, Ollama (Llama 3.1 8B) and OpenWeatherMap.

| Test | Accuracy |
|---|---|
| PlantVillage (lab photos, crop selected) | 98.5% (98.7% with the app's flip/zoom averaging) |
| PlantDoc (field photos, crop selected) | 65.2% (37.9% before field fine-tuning) |
| PlantSeg (held-out field photos, crop selected) | 66.9% (68.6% with the app's flip/zoom averaging) |

## Quick start (Windows, Python 3.13)

```powershell
python -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt

.\.venv313\Scripts\python.exe -m streamlit run app.py              # app:  http://localhost:8501
.\.venv313\Scripts\python.exe -m pytest                            # tests
```

**Optional:**
- **Weather:** put `OPENWEATHER_API_KEY` in `.streamlit/secrets.toml`. That file is git-ignored.
- **Chatbot:** install Ollama, then run `ollama pull llama3.1:8b`.
- **Better severity on field photos:** install MobileSAM and put its weights in `outputs/sam/mobile_sam.pt` (commands in `requirements.txt`). Without it the app uses a simpler colour-based leaf outline.

## Licence

MIT. See [LICENSE](LICENSE). The project started from Saketh Jangala's open-source plant-disease-detection app.
