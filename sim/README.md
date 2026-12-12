# MuJoCo-Simulation: Xense-UMI-Greifer mit Tastsinn

Stand: 11.12.2026, MuJoCo 4.1, lerobot 0.7.1, Python 3.13, nur CPU.

Die Simulation baut den Handgreifer so nah wie möglich an der Xense UMI nach und schreibt Episoden im selben Ordnerformat, das `../umi_to_lerobot.py` liest. Damit läuft die ganze Kette **Simulation → LeRobot v3 → ACT-Training** schon jetzt, ohne echte Daten.

## Was drin ist

| Teil | Wie simuliert | Echtes Gerät (laut Hersteller) |
|---|---|---|
| Greifer | frei geführt (Hand), 0–120 mm, 40 N Antrieb | 0–150 mm |
| Handgelenk-Kamera | Weitwinkel mit Fisheye-Verzerrung, 120° | Fisheye 190°, 1080p @ 60 FPS |
| Taktilsensoren | Tiefenkamera im Gel-Pad → Abdruck, Schattierung, Marker mit Scherung (Prinzip TACTO) | Gel + Kamera, 640×480 @ 120 FPS |
| Kräfte | Normal- und Scherkraft pro Pad aus der Physik | 6D-Kraft, 0–25 N |
| Hand | Zittern 8–12 Hz, Driften, gebogene Bahnen | Mensch |
| Objekte | Quader, Zylinder, Kugel; 50–350 g; Reibung 0,35–1,0; optional Bruchgrenze 6–12 N | beliebig |

## Dateien

| Datei | Wozu |
|---|---|
| `umi_sim.py` | Simulation und Episoden-Export (folder-Format) |
| `make_dataset.py` | N erfolgreiche Demos parallel erzeugen |
| `experiment.py` | Vergleich mit vs. ohne Tastsinn (ohne Rendering, schnell) |
| `results_experiment.json` | Ergebnis: 1.400 Versuche |
| `render_hero.py`, `render_slides.py`, `render_force_pair.py` | Bilder und Video für Folien |
| (nicht im Repo) | Der fertige Sim-Datensatz (30 Demos, 4.597 Frames, ca. 28 MB Videos/Parquet) wird mit `make_dataset.py` + Konverter neu erzeugt, ca. 25 min auf 4 CPU-Kernen |
| `media/` | Demo-Video, Kamera- und Taktilbilder |

## Benutzen

```bash
pip install mujoco imageio imageio-ffmpeg pillow av
# Linux ohne Bildschirm: Offscreen-Rendering über EGL
export MUJOCO_GL=egl

python make_dataset.py --out sim_raw --episodes 30 --workers 4
python ../umi_to_lerobot.py --input sim_raw --format folder --repo-id <user>/xense_umi_sim --out lerobot_sim --fps 30
python experiment.py --n 200 --seed 9000 --out results.json

# kurzer Trainingstest (CPU)
lerobot-train --dataset.repo_id=<user>/xense_umi_sim --dataset.root=lerobot_sim --policy.type=act \
  --policy.device=cpu --policy.push_to_hub=false --policy.pretrained_backbone_weights=null \
  --steps=20 --batch_size=4 --num_workers=0 --output_dir=act_test
```

Getestet am 11.12.2026: Export, Konvertierung (30 Episoden) und 20 ACT-Schritte auf der CPU laufen (Loss 63 → 13).

## Ergebnis des Experiments

Zerbrechliche Objekte, je 200 Versuche, neue Zufallsobjekte (Seeds 9000–9199, die Regler wurden auf anderen Seeds eingestellt):

| Strategie | Erfolg | fallen gelassen | zerdrückt |
|---|---|---|---|
| Mit Tastsinn (Kraftregelung + Nachgreifen) | 86,5 % | 12,5 % | 1,0 % |
| Nur Kamera, 1 mm Vorspannung | 47,5 % | 52,0 % | 1,0 % |
| Nur Kamera, 2 mm | 58,5 % | 40,5 % | 1,5 % |
| Nur Kamera, 4 mm | 73,0 % | 23,5 % | 4,0 % |
| Nur Kamera, 6 mm | 80,5 % | 12,0 % | 7,5 % |
| Nur Kamera, 8 mm | 75,0 % | 5,0 % | 20,0 % |
| Nur Kamera, 10 mm | 60,0 % | 1,5 % | 38,5 % |

Lesart: Ohne Tastsinn gibt es keinen festen Wert, der für alle Objekte passt. Mit Tastsinn passt sich die Kraft an, ohne Einstellen.

## Grenzen

- Das Gel ist kein weicher Körper (keine FEM). Die Taktilbilder sind eine Näherung und sehen anders aus als echte Xense-Bilder.
- MuJoCo-Kontakte sind weich und „kriechen“ unter Last. Rutschen zählt deshalb erst ab 3 mm pro Frame.
- MuJoCo nimmt bei zwei Reibwerten das Maximum. Das Pad hat µ = 0,3, damit das Objekt bestimmt.
- Fisheye nur 120° (MuJoCo rendert Lochkamera).
- Beide Greifstrategien sind von Hand geschrieben. Das Experiment zeigt, dass die Information im Tastsinn steckt, nicht, dass eine gelernte Policy sie nutzt.
