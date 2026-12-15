# Handgeführte XTac-UMI G1

Die Originaldateien in diesem Ordner sind eine Auswahl aus [XenseRobotics-AI/xtac-umi-description](https://github.com/XenseRobotics-AI/xtac-umi-description/tree/832d5f2bf6f20f25f95b9350f4e49e1b99b9639f). Der verwendete Commit ist `832d5f2bf6f20f25f95b9350f4e49e1b99b9639f`.

Enthalten sind die MJCF- und URDF-Dateien der Master für beide Hände, die 34 in den MJCF-Dateien referenzierten STL-Meshes, die Konfiguration, die Koordinatenbeschreibung und die Lizenzhinweise. Die [Hersteller-README](ros/taccap_master_description/README.md) beschreibt darüber hinaus optionale Formate und Werkzeuge des vollständigen Repositories.

[MIT-Lizenz von Xense Robotics](LICENSE) · [Herkunft und Hinweise](ros/taccap_master_description/NOTICE.md) · [Apache-2.0](ros/taccap_master_description/LICENSES/apache-2.0.txt) · [Koordinatensysteme](docs/TACCAP_FLANGE_FRAMES.md)

Die Dateien des Herstellers bleiben unverändert. [xtac_model.py](../xtac_model.py) ergänzt im Arbeitsspeicher die Namenspräfixe und lokalen Meshpfade und führt die Mocap-Körper. [test_replay_xtac.py](../test_replay_xtac.py) vergleicht die SHA-256-Prüfsummen der Meshes mit der [Herstellerkonfiguration](ros/taccap_master_description/config/master.json).
