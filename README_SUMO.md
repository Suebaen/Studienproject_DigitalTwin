# JetBot-Sumo: Gegner aus dem Ring schieben – nur mit der Kamera

Zwei JetBots stehen in einem Ring. Jeder soll den anderen hinausschieben und
sieht dabei **nur sein eigenes Kamerabild**: keine Odometrie, keine Positionen,
kein Lidar. Hier steht, was gebaut wurde, wie man es benutzt und **warum**
es so gebaut ist.

```
Kamera (640x480) ──▶ sumo_net.onnx (kleines CNN, OpenCV) ──▶ Regeln ──▶ /cmd_vel ──▶ Motortreiber
                         │
                         └─ sagt: Gegner sichtbar? wo im Bild? wie weit weg? wie weit bis zum Ringrand?
```

## Schnellstart

```bash
cd ~/new_ws && colcon build --packages-select jetbot_digitaltwin --symlink-install
source install/setup.bash

# Welt mit Ring und zwei JetBots ansehen
ros2 launch jetbot_digitaltwin sumo.launch.py

# Match: beide Bots fahren mit dem Netz (nur Kamera) ...
ros2 launch jetbot_digitaltwin sumo.launch.py drivers:=true
# ... und in einem zweiten Terminal setzt der Schiedsrichter Runden auf und zählt Siege
ros2 run jetbot_digitaltwin sumo_referee.py --ros-args -p rounds:=10

# Einzeln, z. B. nur jetbot_1 gegen einen stehenden Gegner (Parameter siehe Kopf von sumo_driver_node.py):
ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true
ros2 run jetbot_digitaltwin sumo_referee.py --ros-args -p opponent:=opp_armor   # Gegner: jetbot_2 oder opp_wedge/armor/skirt/mast
```

Auf dem echten JetBot (im Jazzy-Container, neben `jetbot_camera_node.py` und
`jetbot_motor_driver.py` aus [jetbot-ag/driver](https://github.com/Chombled/jetbot-ag)):

```bash
# drei Dateien auf den Bot kopieren: src/sumo_driver_node.py, src/sumo_train.py, models/sumo_net.onnx
python3 sumo_driver_node.py --ros-args -p model:=/jetbot/sumo_net.onnx
```

Fehlen im Container OpenCV oder numpy: `apt install python3-opencv` (zieht numpy mit).

Der Node liest `/camera/image_raw` und schreibt `/cmd_vel` – genau die Topics
der vorhandenen Treiber. Er braucht nur `rclpy`, `numpy` und `opencv`,
**kein PyTorch** und keine GPU. Fällt er aus, hält der Watchdog des
Motortreibers den Bot nach 0,5 s an.

## Was gebaut wurde

| Datei | Inhalt |
|---|---|
| `gazebo/worlds/jetbot_labor.sdf` | Labor + **Sumo-Ring** (Ø 1,5 m, schwarz mit weißem Rand) + **jetbot_1/jetbot_2** + „Garage“ unter dem Boden für Gegner-Varianten |
| `gazebo/models/jetbot/model.sdf` | Kamera auf 160° gestellt (siehe unten) |
| `gazebo/make_variants.py` → `gazebo/models/jetbot_{wedge,armor,skirt,mast}` | **umgebaute Gegner**: Keil, Panzer, Schürzen, Mast – so wie andere Teams ihre Bots verändern |
| `launch/sumo.launch.py` | Gazebo + ROS-Bridge pro Bot: `/jetbot_N/camera/image_raw`, `/jetbot_N/cmd_vel`, dazu `/sumo/poses` für den Schiedsrichter. `gui:=false` = ohne Fenster |
| `src/sumo_dataset_collector.py` | erzeugt den **Trainingsdatensatz** automatisch |
| `src/sumo_train.py` | trainiert das Netz und exportiert `models/sumo_net.onnx` |
| `src/sumo_driver_node.py` | Fahr-Node: Bild → Netz → Regeln → `cmd_vel` (Sim und echter Bot) |
| `src/sumo_referee.py` | Schiedsrichter für Sim-Matches, zählt Siege |
| `models/sumo_net.onnx` | das trainierte Netz (1,6 MB) |

Jedes Skript mit Logik hat einen Selbsttest ohne ROS/Sim:
`python3 src/sumo_dataset_collector.py --selftest`, `python3 src/sumo_driver_node.py --selftest`,
`python3 src/sumo_train.py --selftest` (braucht torch).

## Warum so? – die Entscheidungen

### 1. Nur Kamera, aber Labels gratis aus der Simulation
Der Roboter bekommt nur das Bild. Zum **Trainieren** braucht man aber zu jedem
Bild die richtige Antwort. In Gazebo kennen wir die exakten Positionen beider
Bots, also rechnet der Collector die Antwort aus und niemand muss tausende
Bilder von Hand beschriften. Die Positionen nutzt nur das Training, nie der
fahrende Roboter.

Ablauf pro Bild: beide Bots an eine Zufallsposition im Ring teleportieren
→ warten, bis ein **neues** Kamerabild da ist (Zeitstempel geprüft) → Bild + Labels speichern.

Gezielt gemischte Szenen: 55 % Gegner im Blickfeld, 35 % irgendwo, 10 % Gegner
schon **außerhalb** des Rings. Letzteres zählt als „nicht sichtbar“, damit der Bot
einem besiegten Gegner nicht hinterherfährt. 20 % der Szenen stehen nah am Rand
und schauen nach außen, damit der Rand gut gelernt wird.

### 2. Das Netz sagt *was es sieht*, Regeln entscheiden *was zu tun ist*
Statt „Bild rein, Lenkbefehl raus“ (End-to-End) gibt das Netz vier Zahlen aus:

| Ausgabe | Bedeutung |
|---|---|
| `opp_visible` | Gegner im Ring und im Bild? |
| `opp_x` | wo im Bild: −1 links … +1 rechts |
| `opp_dist` | Abstand zum Gegner in m |
| `edge_dist` | Abstand von der Front bis zum Ringrand geradeaus in m |

Daraus entscheiden ein paar Regeln in `decide()` (Reihenfolge = Priorität):

1. **Gegner nah vorne → mit Vollgas schieben.** Der Rand zählt dann nicht, er liegt hinter dem Gegner.
2. **Seit `stuck_time` in Kontakt, aber nichts bewegt sich → wackeln** (abwechselnd links/rechts drehen, weiter Vollgas). Verschiebt den Kontaktpunkt und dreht den Gegner los.
3. **Rand nah → kurz zurück und wegdrehen.**
4. **Gegner sichtbar → hinfahren**, Lenkung proportional zu `opp_x`.
5. **Nichts sichtbar → auf der Stelle drehen**, in die Richtung, in der er zuletzt war.

Warum Regeln statt End-to-End? Sie sind **nachvollziehbar und einstellbar**.
Im Log steht jede Sekunde `opp YES x=+0.12 d=0.30m edge=0.55m -> v=… w=…`.
Fährt der echte Bot falsch, sieht man sofort, ob das Netz falsch *sieht* oder
eine Regel falsch *entscheidet*. Die Regeln dreht man per Parameter
(`max_speed`, `kp`, `push_dist`, `edge_stop`, `stuck_time`, …) ohne neues Training.
End-to-End bräuchte außerdem „richtige Fahrbefehle“ als Labels, und die gibt es nicht.

### 3. Kleines CNN + ONNX + OpenCV statt ResNet + PyTorch
Ihr wolltet: Das Modell darf nicht zu groß sein, ROS und Fahren müssen daneben laufen.
Auf eurem Bot läuft ROS 2 Jazzy **im Container**. CUDA-PyTorch gibt es dort
praktisch nicht, OpenCV schon. Deshalb:

| | ResNet-18 (JetBot-Standard) | **sumo_net** |
|---|---|---|
| Parameter | 11,7 M | **0,39 M** |
| Multiply-Adds pro Bild | 1,8 G | **15 M** (~120× weniger) |
| Datei | 45 MB | **1,6 MB** |
| Laufzeit | braucht GPU/TensorRT | **0,36 ms auf 1 PC-Kern** → geschätzt 5–10 ms auf einem Nano-Kern |
| Abhängigkeiten | torch, torchvision | **nur OpenCV** (`cv2.dnn`) |

Bei 15 Bildern/s braucht das Netz also unter ⅓ **eines** der 4 Nano-Kerne.
Eingang 128×96 Pixel: für „wo ist der Gegner / wo ist der Rand“ reicht das.
Nach dem Export prüft das Trainingsskript, dass OpenCV dasselbe rechnet wie PyTorch
(„cv2.dnn parity ok“). Geprüft mit OpenCV 4.5 und 5.1.

### 4. Kamera: 160° Weitwinkel, als Fisheye nachgebildet
Die Waveshare-JetBot-Kamera (IMX219) hat ein **160°-Weitwinkelobjektiv**.
Gazebo kann nur Lochkamera. Eine 160°-Lochkamera quetscht die Bildmitte zusammen:
Ein Bot 40 cm vor der Kamera war nur 6 Pixel breit. Darum rendert Gazebo
640×640 und `sim_to_fisheye()` rechnet das in ein Fisheye-Bild um, wie es ein
echtes Weitwinkelobjektiv liefert (Pixelabstand ∝ Winkel).
`camera_host.py` liefert 640×480 (4:3). Das Netz bekommt deshalb in Sim *und*
Realität denselben 4:3-Ausschnitt mit vollen 160° in der Breite.

**Unsicher:** ob „160°“ horizontal oder diagonal gemeint ist (dann ≈128° horizontal).
Gegen beides hilft die Zoom-Augmentation im Training (128°–160°, Labels werden
exakt mitgerechnet). → *Bitte am echten Bot prüfen*, siehe „Offene Punkte“.

### 5. Umgebaute Gegner (andere Teams)
Andere Teams bauen Panzer, Keile usw. an ihre Bots (siehe `addons/` in jetbot-ag).
Hätte das Netz nur den Standard-JetBot gesehen, würde es einen roten Panzer
vielleicht nicht als Gegner erkennen. Deshalb gibt es vier Varianten mit eigenen
Farben und **echten Kollisionsformen** (sie schieben also auch anders):

* `wedge` – orangefarbene Keilschaufel vorne (wie „Manta“)
* `armor` – roter Kasten-Panzer (wie „Samurai“)
* `skirt` – blaue Schürzen rundherum
* `mast` – grünes Dach mit Mast und Fahne

Der Collector setzt pro Bild zufällig einen davon (oder den normalen JetBot) als
Gegner ein. Gelernt wird so „ein Roboter im Ring“, nicht „ein grüner JetBot“.
Neue Varianten: Eintrag in `VARIANTS` in `gazebo/make_variants.py`, Skript ausführen,
`<include>` in der Welt und Eintrag in `PARK` im Collector ergänzen.

### 6. Robust gegen Sim ≠ Realität
Simulierte Bilder sehen nie genau wie echte aus. Beim Training wird jedes Bild
zufällig verändert: Helligkeit, Kontrast, Farbstich, Unschärfe, Rauschen,
Spiegeln (dabei wird `opp_x` mitgespiegelt) und Zoom (siehe 4).
So lernt das Netz Formen und Kanten statt exakter Pixelfarben.

## Ergebnisse

### Netz (Validierung auf ungesehenen Sim-Bildern)
RESULTS_NET

### Matches in der Simulation (`sumo_referee.py`, Start 60 cm auseinander, zufällige Blickrichtung)
RESULTS_MATCH

**Wichtige Erkenntnis aus den Matches:** Frontal gegen einen gleich schweren Bot
mit gleichen Reifen gibt es ein Patt, egal wie gut die Software ist. In Gazebo
halten die Räder eines stehenden Bots wie eine Bremse. Gewonnen wird über
**Seitenkontakt/Wackeln** (deshalb Regel 2) oder über die Mechanik.
Für den echten Wettkampf heißt das:

* **mehr Gewicht** über den Antriebsrädern (nicht über dem Stützrad) → mehr Schubkraft
* **griffige Reifen** (Gummi statt Plastik)
* **flacher Keil vorne** hebt den Gegner leicht an → seine Räder verlieren Grip

Das bringt mehr als jede weitere Optimierung des Netzes.

## Eigene Daten erzeugen und neu trainieren

```bash
# Sim ohne Fenster + Collector (mehrere parallel: je eigene ROS_DOMAIN_ID und IGN_PARTITION/GZ_PARTITION)
ros2 launch jetbot_digitaltwin sumo.launch.py gui:=false
ros2 run jetbot_digitaltwin sumo_dataset_collector.py --ros-args -p samples:=20000 -p out_dir:=$HOME/sumo_dataset/w0

# Training (PC mit GPU; braucht torch, torchvision, onnx)
python3 src/sumo_train.py --data ~/sumo_dataset/w* --out models/sumo_net.onnx --epochs 40
```

Eine Sim schafft etwa 2 Bilder/s, weil jeder Teleport-Aufruf ~0,5 s auf die
ign-transport-Discovery wartet. Darum liefen hier 12 Sims parallel (~22 Bilder/s,
16 Kerne). Mehr Sims brachten nichts mehr, dann wird die CPU zum Engpass.
Die GPU ist dabei kaum ausgelastet, sie rendert nur.
Der Physik-Takt der Welt ist 4 ms statt 1 ms (2 mm pro Schritt bei 0,5 m/s).
Das spart ~4× CPU pro Sim.

## Offene Punkte – bitte am echten Bot prüfen

1. **Kamera-Sichtfeld:** ein Foto vom Ring aus der Bot-Perspektive machen und mit den
   Sim-Bildern vergleichen. Ist das echte Bild deutlich enger oder weiter, in
   `model.sdf` (`horizontal_fov`) und `sumo_train.py` (`HALF_FOV`) anpassen und neu sammeln.
2. **Kamera steht auf dem Kopf?** → `camera_host.py --flip 2`.
3. **Echter Ring** muss wie in der Sim aussehen: schwarz, weißer Rand, ~1,5 m.
4. **Fahrparameter kalibrieren:** `max_speed` ≤ `max_wheel_speed` des Motortreibers (0,4 m/s),
   `edge_stop` erhöhen, falls der Bot zu spät bremst (echte Motoren rollen nach).
5. **Erst mit echten Bildern testen**, bevor er fährt: `motor_driver` mit `-p backend:=dry`
   starten und im Log von `sumo_driver_node` prüfen, ob `opp`/`edge` stimmen.
6. Falls die Erkennung real schlecht ist: ein paar hundert echte Bilder aufnehmen,
   von Hand labeln und mit dem Sim-Datensatz zusammen nachtrainieren (Fine-Tuning).
