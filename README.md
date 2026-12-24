# Ugao: Plant Disease Detection and Farmer Advisory

Ugao checks a photo of an Apple, Corn, Potato or Tomato leaf and shows:
- the disease (21 classes);
- a heatmap of where the model looked;
- how much of the leaf is affected;
- a weather-based risk score.

It also has a farming chatbot that answers in English, Hindi or Marathi. It uses Google Gemini when a key is set, and falls back to a local Llama 3.1 8B model (Ollama). The rest runs locally: PyTorch (EfficientNet-B4), Streamlit and SQLite, plus OpenWeatherMap for the weather.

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
- **Chatbot:** put `GEMINI_API_KEY` in `.streamlit/secrets.toml` (optional: `GEMINI_MODEL`, default `gemini-3.5-flash-lite`). For offline use or as a fallback, install Ollama and run `ollama pull llama3.1:8b`. `CHAT_PROVIDER = "ollama"` forces the local model. With Gemini, questions and the result on screen are sent to Google; the farmer's name and email are not.
- **Better severity on field photos:** install MobileSAM and put its weights in `outputs/sam/mobile_sam.pt` (commands in `requirements.txt`). Without it the app uses a simpler colour-based leaf map outline.

## Licence

MIT. See [LICENSE](LICENSE).

## Team Contributions

### [Pratibha](https://github.com/Pratibhamanyam)
- Contributed to the development of the Ugao project.
