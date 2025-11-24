# DiceWatcher

DiceWatcher is a computer vision system for real-time detection, counting, and evaluation of dice throws.  
It is designed for tabletop wargames, where players often roll dozens of dice and apply complex rules. The system automates dice recognition and rule evaluation, letting players focus on gameplay.

## Features
- Webcam input with real-time processing (≥25 FPS target).
- Detection and counting of multiple dice per frame.
- Pip recognition (1–6) on standard six-sided dice.
- Rule-based evaluation (e.g., thresholds for hits, conditional rerolls).
- Visualization with bounding boxes and overlays on the video stream.

## Installation
### Setup
```bash
git clone https://github.com/NikitaMensh/DiceWatcher.git
cd DiceWatcher/src
docker compose up
```
A Streamlit app will appear in browser
## Dataset

Training uses a mix of public and custom datasets:

* [Six-sided Dice Dataset (Kaggle, Nell Byler)](https://www.kaggle.com/datasets/nellbyler/d6-dice)
* [Dice Detection Dataset (Roboflow)](https://universe.roboflow.com/yolo-hkw8z/dice-detection-3rsln)
* Self-recorded webcam dice throws for validation.
  
## License

MIT License. See [LICENSE](LICENSE).
