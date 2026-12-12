# Ähnliche Projekte und was die Xense UMI nativ liefert

Stand: 11.12.2026. Alle Links wurden geprüft.

## 1. Was die Xense UMI nativ aufzeichnet

**Annahme:** Unser Gerät ist das **XTAC UMI G1** von Xense. Bitte am echten Gerät prüfen (Typenschild / Software).
Quelle: [Xense-Produktseite XTAC UMI G1](https://www.xenserobotics.com/product/392226/detail/22)

| Datenstrom | Laut Hersteller (verifiziert) |
|---|---|
| Handgelenk-Kamera | Fisheye 190°, bis 1920×1080 @ 60 FPS, MJPEG |
| 2 Taktilsensoren (Gel + Kamera) | bis 640×480 @ 120 FPS, MJPEG, Bereich 0–25 N |
| Taktil-Ausgaben | Rohbild, 3D-Form (Tiefe), 3D-Kraftverteilung, 6D-Gesamtkraft |
| IMU | 9-Achsen, 200 Hz |
| Position im Raum | Genauigkeit < 3 mm (womit getrackt wird, steht nicht da: SLAM, VR-Tracker?) |
| Greifer | Öffnung 0–150 mm, Winkel −9° bis +50° wird ausgegeben |
| Synchronisation | zwischen Geräten 5 ms |
| Exportformat | „kompatibel mit **LeRobot** und **MCAP**“ (Details nicht dokumentiert) |
| Software | Xense-Studio, XenseSDK (Python), GripperSDK (Greiferdaten mit 200 Hz) |

Aus der [XenseSDK-Doku (Data Collection)](https://xensedoc.readthedocs.io/en/2.0.1/XenseSDK/usr/data_collection_process.html):
- Das SDK liest pro Sensor Ausgaben wie `Sensor.OutputType.Rectify` (entzerrtes Rohbild), `Depth`, `Force`, `Difference`.
- Im Beispiel: Rohbilder als PNG speichern (`{sensor_id}_{i:03d}.png`) + Kalibrierung mit `exportRuntimeConfig` (Ordner `runtime_{sensor_id}`).
  Daraus kann man Tiefe/Kraft **später offline** neu berechnen. Es reicht also, die Rohbilder zu speichern.

**Offen / nicht verifiziert:**
- Wie genau der LeRobot-/MCAP-Export aussieht (Feature-Namen, Version v2.1 oder v3?). Falls Xense-Studio schon LeRobot exportiert, spart das viel Konvertierungsarbeit. **Als Erstes am Gerät ausprobieren.**
- Woher die Pose kommt (SLAM aus der Kamera wie beim Original-UMI, oder externer Tracker).
- Zeitstempel-Format pro Frame.
- Das GitHub-Repo [XenseRobotics/xensesdk](https://github.com/XenseRobotics/xensesdk) konnte ich von hier nicht öffnen.

## 2. Ähnliche Projekte

### UMI (Original)
- Chi et al., RSS 2024. Handgreifer mit GoPro, Pose per SLAM, Diffusion Policy.
- [Projektseite](https://umi-gripper.github.io) · [Code](https://github.com/real-stanford/universal_manipulation_interface) · [Paper](https://arxiv.org/abs/2402.10329v3)
- Nützlich: Referenz für Pipeline (SLAM → Zarr-Datensatz → Policy). Unser Konverter liest das Zarr-Format schon.

### Taktile UMI-Varianten
- **ViTaMIn** (2025): Handgreifer wie UMI, Fin-Ray-Taktilfinger, Taktil-Encoder vortrainiert, Diffusion Policy. Taktil hilft stark (z. B. 0,7 vs. 0,1 Erfolg).
  [Paper](https://arxiv.org/html/2504.06156v2) · [Projektseite](https://chuanyune.github.io/ViTaMIn_page)
- **ViTaMIn-B** (2025): zweihändig, Pose per Meta Quest 3 statt SLAM, Taktil als Punktwolke.
  [Paper](https://arxiv.org/pdf/2511.05858) · [Projektseite](https://chuanyune.github.io/ViTaMIn-B_page/)
- **FreeTacMan** (2025): tragbarer Greifer am Finger, Motion-Capture-Tracking, >10k Trajektorien, ACT + Taktil-Encoder (71 % vs. 21 % ohne Taktil). **Datensatz offen.**
  [Paper](https://arxiv.org/abs/2506.01941) · [Projektseite](https://opendrivelab.com/FreeTacMan) · [Datensatz](https://huggingface.co/datasets/OpenDriveLab/FreeTacMan)
- **exUMI** (2025): UMI mit Quest-3-Tracking und Magnet-Encoder für die Greiferbreite statt SLAM/ArUco, Taktil-Pretraining auf 1M Frames.
  [Paper](https://arxiv.org/html/2509.14688v1) · [Projektseite](https://silicx.github.io/exUMI)

### Visuotaktiles Imitation Learning
- **3D-ViTac** (NeurIPS/CoRL 2024): Drucksensor-Matten, Taktil + Kamera als gemeinsame Punktwolke, Diffusion Policy.
  [Paper](https://arxiv.org/abs/2410.24091) · [Projektseite](https://binghao-huang.github.io/3D-ViTac/)
- **LeFlexiTac** (Columbia, 2026): **Taktil direkt in LeRobot** (SO-100/101). Neuer Beobachtungs-Key `observation.tactile.*`, getestet mit ACT, Diffusion Policy, π0.5 und SmolVLA. Tipp aus dem Projekt: wenige (≈4) Taktil-Tokens reichen.
  [Projektseite](https://tna001-ai.github.io/tactile-lerobot-website/) · [Code](https://github.com/TNA001-AI/lerobot_tactile)

### LeRobot-Datensätze mit Taktil auf Hugging Face
- [eunjuri/filled_can_img_tactile](https://huggingface.co/datasets/eunjuri/filled_can_img_tactile): LeRobot v2.1, Taktil als Bild-Features `observation.tactiles.left_tactile_*`. Dazu ein trainiertes [SmolVLA-Modell mit Taktil](https://huggingface.co/eunjuri/smolvla_filled_can_depth_tactile).
- [yuezh23/UMI-Gripper-Grasping](https://huggingface.co/datasets/yuezh23/UMI-Gripper-Grasping): UMI-Greifer + GelSight links/rechts + Kraftsensor, LeRobot-Ordnerstruktur.
- [OpenDriveLab/FreeTacMan](https://huggingface.co/datasets/OpenDriveLab/FreeTacMan): großer visuotaktiler Datensatz (nicht LeRobot).

## 3. Was das für uns heißt
1. Zuerst prüfen, ob Xense-Studio direkt LeRobot exportiert. Wenn ja: unser Skript wird eher ein „Nachbearbeiter“ (v2.1 → v3, Keys umbenennen).
2. Taktil als Video-Features speichern (`observation.images.tactile_left/right`) funktioniert mit allen LeRobot-Policies ohne Code-Änderung. Kraftwerte (6D) könnten zusätzlich in `observation.state` oder einen eigenen Key.
3. Raten passen: Kamera 60, Taktil 120, IMU/Greifer 200 Hz. Für LeRobot alles auf eine Rate (z. B. 30 FPS) herunterrechnen.
4. Für den Bericht: ViTaMIn, FreeTacMan und LeFlexiTac zeigen den Vergleich „mit vs. ohne Taktil“, genau unsere Kernfrage.
