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

# Mit CAD-Mod (Empfehlung, siehe unten) gegen einen normalen JetBot:
ros2 launch jetbot_digitaltwin sumo.launch.py drivers:=true bot1:=jetbot_mod_keil_ballast

# Einzeln, z. B. nur jetbot_1 gegen einen stehenden Gegner (Parameter siehe Kopf von sumo_driver_node.py):
ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true -p use_sim_time:=true
ros2 run jetbot_digitaltwin sumo_referee.py --ros-args -p opponent:=opp_armor -p use_sim_time:=true
# Gegner: jetbot_2 oder opp_wedge/armor/skirt/mast/rand0..rand7
```

`use_sim_time:=true` (macht `drivers:=true` automatisch): Alle Zeiten (Rundenlimit,
Wackeln, Zurücksetzen) laufen in Sim-Zeit. So hängt das Ergebnis nicht davon ab,
wie ausgelastet der PC ist.

Mit dem echten JetBot läuft der Fahr-Node **in der VM**. Auf dem Bot läuft nur `./start_all.sh 42`.
Am echten Bot ist er standardmäßig im **Trockenlauf**: Er schreibt nur ins Terminal, was er tun
würde (Modus, Gegner, Rand, v/w), und sendet nichts auf `/cmd_vel`.

```bash
# VM, mit ROS_DOMAIN_ID=42 und ROS_STATIC_PEERS=192.168.50.2
python3 src/sumo_driver_node.py --ros-args -p topic:=/camera/image_raw/compressed               # nur anzeigen
python3 src/sumo_driver_node.py --ros-args -p topic:=/camera/image_raw/compressed -p show:=true # + Fenster: Kamerabild, rote Linie = erkannter Gegner
python3 src/sumo_driver_node.py --ros-args -p topic:=/camera/image_raw/compressed -p dry:=false # fährt wirklich: erst nach 'go' + Enter, 'stop' + Enter hält an
```

Modi im Log: `SEARCH` (drehen und suchen), `CHASE` (auf den Gegner zu), `RAM` (Gegner nah, voll
schieben), `WIGGLE` (festgefahren, hin und her), `EDGE` (Rand, zurück und drehen), `DODGE`
(nur mit `dodge:=true`).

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
| `gazebo/make_variants.py` → `gazebo/models/jetbot_*` | **umgebaute Gegner** (4 von Hand + 8 zufällige) und **eigene Mods** `jetbot_mod_*`; trägt die Gegner auch in die Welt-Garage ein |
| `cad/sumo_mods.py` → `cad/sumo_mods.FCStd`, `cad/stl/*.stl` | **CAD-Mods** zum Drucken (FreeCAD, parametrisch, Team-Halterung), Vorschau `cad/sumo_mods_preview.png` |
| `launch/sumo.launch.py` | Gazebo + ROS-Bridge pro Bot: `/jetbot_N/camera/image_raw`, `/jetbot_N/cmd_vel`, dazu `/sumo/poses` für den Schiedsrichter. `gui:=false` = ohne Fenster |
| `src/sumo_dataset_collector.py` | erzeugt den **Trainingsdatensatz** automatisch |
| `src/sumo_train.py` | trainiert das Netz und exportiert `models/sumo_net.onnx` |
| `src/sumo_bot.sh` | startet den Fahrer **auf dem Bot** im laufenden `jetbot_bringup`-Container (`dry`, langsam = Standard, `fast`). Wartet auf `go`, beendet sich bei Strg+C oder SSH-Abbruch |
| `src/sumo_driver_node.py` | Fahr-Node: Bild → Netz → Regeln → `cmd_vel` (Sim und echter Bot) |
| `src/sumo_referee.py` | Schiedsrichter für Sim-Matches, zählt Siege. Raus ist, wer den Boden außerhalb des weißen Kreises berührt |
| `src/sumo_tournament.py` | **Turnier**: jeder Mod gegen jeden, Hin- und Rückrunde, bis 3 Siege, parallel |
| `models/sumo_net.onnx` | das trainierte Netz, **v5** = v4 + echte JetBot-Fotos + „kein Gegner“-Bilder (3,6 MB), Trainings-Log daneben. Standard für Sim und Bot |
| `models/sumo_net_v4.onnx` | v4: echte Kamera + 380 echte Manta-Bilder |
| `models/sumo_net_v3m.onnx`, `sumo_net_v3.onnx`, `sumo_net_v2.onnx`, `sumo_net_v1.onnx` | ältere Versionen, auf das runde Sim-Fisheye trainiert. In der Sim nur mit `-p fisheye:=true`. Auf dem echten Bot unbrauchbar (siehe „Version 4“) |
| `src/sumo_real_capture.py` | **echte Bilder vom Bot** aufnehmen, gelabelt durch Hinstellen der Manta; misst die Erkennung real und die Rechenzeit auf dem Nano |
| `src/sumo_oracle_driver.py` | Sparringspartner: gleiche Fahrregeln, aber perfekte Wahrnehmung aus der Sim (z. B. für die Manta) |
| `gazebo/models/manta_meshes`, `jetbot_mod_manta`, `jetbot_manta_b/w` | die **Manta** des Teams (Original-STLs), siehe „Gegen die Manta“ |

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
v3 ist größer (0,91 M Parameter, 40 M Multiply-Adds, ~2× Rechenzeit): geschätzt 20–40 ms
auf einem Nano-Kern, also höchstens ⅔ eines Kerns. Ist das zu viel, `-p model:=…/sumo_net_v2.onnx`.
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

**Seit v4 gemessen** (siehe „Version 4“): Die echte Kamera hat ~124° horizontal,
füllt das ganze Bild ohne schwarzen Rand und schaut ~9° nach oben. `sim_to_real()`
rechnet die Sim-Bilder darauf um.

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
Gegner ein. Gelernt werden soll „ein Roboter im Ring“, nicht „ein grüner JetBot“.

**Test, ob das wirklich klappt:** Netz ohne `armor` trainiert, dann nur auf `armor`
geprüft (`--holdout opp_armor`). Ergebnis: Der rote Panzer wurde nur in **28 %** der
Fälle erkannt (die vier bekannten Gegner: 98–99 %). Vier Varianten reichen also nicht,
das Netz lernt sie auswendig. Deshalb:

* **8 zufällige Gegner** (`rand0..rand7`): je 2–4 zufällige Teile (Dach, Seitenwände,
  Schaufel, Front-/Heckplatte, Mast, Kiste, Schürze). Farbe meist **schwarz oder weiß**
  (so drucken die meisten Teams ihre PLA-Teile), seltener grau oder bunt. Schwarz auf dem
  schwarzen Ring ist für die Kamera der schwerste Fall, genau der muss in die Daten.
* **Farbdrehung** beim Training: Alle Farben werden zufällig im Farbkreis gedreht,
  Grau/Schwarz/Weiß (Ring, Labor) bleiben gleich. Damit ist die Farbe des Gegners kein Merkmal mehr.

Neue Varianten: Eintrag in `VARIANTS` in `gazebo/make_variants.py`, Skript ausführen.
Es trägt die Modelle selbst in die Garage der Welt ein, der Collector liest sie von dort.

### 6. Robust gegen Sim ≠ Realität
Simulierte Bilder sehen nie genau wie echte aus. Beim Training wird jedes Bild
zufällig verändert: Helligkeit, Kontrast, Farbstich, Unschärfe, Rauschen,
Spiegeln (dabei wird `opp_x` mitgespiegelt), Zoom (siehe 4) und Farbdrehung (siehe 5).
Der untere Bildrand (ab 80 % Höhe) wird schwarz gemacht: Dort sieht die Kamera
den eigenen Keil/Mod, das soll das Netz nicht verwirren.
So lernt das Netz Formen und Kanten statt exakter Pixelfarben.

## Ergebnisse

### Netz (Validierung auf ungesehenen Sim-Bildern)
v1, 30 Epochen, ~92.000 Sim-Bilder (davon 10 % zur Prüfung zurückgehalten):

| Gegner | erkannt (sichtbar/nicht sichtbar richtig) | Fehler Bildposition `opp_x` | Fehler Abstand | Fehler Randabstand |
|---|---|---|---|---|
| jetbot_2 (normal) | 98,9 % | 0,026 | 2,5 cm | 1,4 cm |
| opp_armor | 98,7 % | 0,023 | 2,4 cm | 1,5 cm |
| opp_mast | 99,0 % | 0,018 | 1,9 cm | 1,4 cm |
| opp_skirt | 99,0 % | 0,015 | 1,5 cm | 1,4 cm |
| opp_wedge | 98,6 % | 0,020 | 1,9 cm | 1,6 cm |

`opp_x` geht von −1 bis +1 über 160°, 0,02 sind also ≈ 1,6°.

v2 (`models/sumo_net_v2.onnx`), ~165.000 Bilder, 13 verschiedene Gegner: alle Gegner
**97,7–99,2 %** erkannt (auch die schwarzen/weißen Zufallsgegner), Fehler `opp_x` 0,015–0,022,
Abstand 2–3 cm, Randabstand 1,4–1,8 cm. Die Blickrichtung des Gegners stimmt auf ~21° genau.
Details pro Gegner: `models/sumo_net_v2_train.log`.

v3 (`models/sumo_net_v3.onnx`): siehe „Version 3“, Details in `models/sumo_net_v3_train.log`. Aktuell ist v3m (siehe „Gegen die Manta“).

### Matches in der Simulation (`sumo_referee.py`, Start 60 cm auseinander, zufällige Blickrichtung)
Beide Bots fahren mit demselben Netz (v1), 30 Runden pro Paarung, gleicher Zufalls-Seed.
(Ältere Regel: raus erst, wenn die *Mitte* des Bots über den weißen Rand ist. Das Turnier unten nutzt die neue Regel.)
Nur `jetbot_1` bekommt den Mod, `jetbot_2` ist immer der normale JetBot:

| jetbot_1 | Siege | Niederlagen | Patt | Ø Zeit bis Sieg |
|---|---|---|---|---|
| ohne Mod | 11 | 15 | 4 | 10,6 s |
| `pflug` (V-Pflug) | 8 | 18 | 4 | 12,1 s |
| `keil` (Keilschaufel) | 20 | 6 | 4 | 9,8 s |
| `rammbock` | 25 | 5 | 0 | 5,7 s |
| **`keil_ballast` (Keil + 150 g)** | **29** | **0** | 1 | **5,1 s** |
| `ballast` (nur 150 g, kein Keil; Kontrolle) | 30 | 0 | 0 | – |

Ohne Mod ist es ungefähr ausgeglichen (11 : 15), wie zu erwarten bei zwei gleichen Bots.

**Wichtige Erkenntnis aus den Matches:** Frontal gegen einen gleich schweren Bot
mit gleichen Reifen gibt es ein Patt, egal wie gut die Software ist. In Gazebo
halten die Räder eines stehenden Bots wie eine Bremse. Gewonnen wird über
**Seitenkontakt/Wackeln** (deshalb Regel 2) oder über die Mechanik.
Für den echten Wettkampf heißt das:

* **mehr Gewicht** über den Antriebsrädern (nicht über dem Stützrad) → mehr Schubkraft
* **griffige Reifen** (Gummi statt Plastik)
* **flacher Keil vorne** hebt den Gegner leicht an → seine Räder verlieren Grip

Das bringt mehr als jede weitere Optimierung des Netzes.

## CAD-Mods: Welcher schiebt am besten?

`cad/sumo_mods.py` (FreeCAD, `freecadcmd cad/sumo_mods.py < /dev/null`) baut vier
Front-Mods. Alle nutzen die **Halterung eures Teams** (Steg bei X = ±72 mm mit
M3-Löchern, Fußplatte unter der Bodenplatte, Schrauben bei X = ±60, Y = ±24),
so wie sie im Manta-Parameterblatt steht. Die Lochpositionen sind mit den STL-Teilen der Manta
abgeglichen (Steg: Ø3,4 bei Y = ±24, Z = 46; Fuß: Ø3,4 bei X = −60, Y = ±24 mit Senkung Ø6,5 von unten).
Die Fußplatte hat eine nach hinten offene U-Aussparung (Ø16) für die vordere Stützkugel.
Alle Maße stehen oben im Skript im Dict `P`.

| Mod | Idee | Volumen |
|---|---|---|
| `keil` | flache Schaufel, Spitze 1 mm über dem Boden, hebt den Gegner an | 226 cm³ |
| `keil_ballast` | gleicher Keil mit zwei Taschen für Ballast (Stahlmuttern, Bleiband) | 178 cm³ + Ballast |
| `pflug` | V-Pflug, soll den Gegner zur Seite drehen | 48 cm³ |
| `rammbock` | gerade Prallplatte | 37 cm³ |

`cad/sumo_mods_preview.png` zeigt alle vier am JetBot-Modell des Teams.
Für die Sim erzeugt `make_variants.py` daraus `jetbot_mod_*` (gleiche Form als
Kollisionskörper, PLA-Reibung, Masse).

### Turnier: jeder gegen jeden

`src/sumo_tournament.py` lässt jeden Mod gegen jeden antreten, **auf beiden Seiten**
(Hin- und Rückspiel). Ein Spiel gewinnt, wer zuerst 3 Runden gewinnt (höchstens 9 Runden).
Mehrere Spiele laufen parallel in eigenen Sims ohne Fenster. Beide Bots fahren mit demselben Netz (hier: v1).
Raus ist ein Bot, sobald er den Boden außerhalb des weißen Kreises berührt.

```bash
python3 src/sumo_tournament.py --jobs 6          # ~20 min, 30 Spiele
python3 src/sumo_tournament.py --bots jetbot jetbot_mod_keil jetbot_mod_keil_ballast
```

Ergebnis mit Start-Check (siehe Version 3), Netz v3, 29 von 30 Spielen (eins kam viermal nicht
sauber hoch). 3 Punkte pro Sieg, 1 pro Unentschieden:

| Platz | Mod | Punkte | S–U–N | Runden |
|---|---|---|---|---|
| 1 | `ballast` (nur Gewicht) | 24 | 8–0–2 | 26 : 8 |
| 2 | **`keil_ballast`** | 21 | 7–0–3 | 26 : 11 |
| 2 | `keil` | 21 | 7–0–2 | 24 : 14 |
| 4 | `rammbock` | 15 | 5–0–5 | 15 : 20 |
| 5 | ohne Mod | 6 | 2–0–8 | 13 : 25 |
| 6 | `pflug` | 0 | 0–0–9 | 1 : 27 |

Die ersten drei liegen im Rahmen des Zufalls beieinander und schlagen sich im Kreis
(`keil` > `keil_ballast`, `keil_ballast` = `ballast`, `ballast` = `keil`). Klar ist:
**Gewicht und Keil helfen, der Pflug schadet, ohne Mod verliert man.**
Seitencheck: jetbot_1 52, jetbot_2 53 Runden, also fair.

Ein früherer Lauf ohne Start-Check hatte `keil_ballast` deutlich vorn (24 Punkte) und eine
Seiten-Schieflage (47 : 57). Dort standen in manchen Spielen Bots, die nie fuhren.

**Empfehlung: `keil_ballast`**, mit 150–250 g Ballast in den Taschen. In der Sim gehört er
zur Spitzengruppe und schlägt den normalen JetBot klar (Turnier 3 : 0 und 3 : 0, Serie oben 29 : 0).
Er vereint beide Effekte, die helfen (Gewicht vorne, Keil), in einem Druckteil. Vorschau: `cad/keil_ballast_preview.png`.

**Warum, und was die Kontrolle zeigt:** Der Bot nur mit Ballast und *ohne* Keil
gewinnt in der Sim genauso (30 : 0). Entscheidend ist also das **Gewicht**. Der
Schwerpunkt des JetBot liegt 22 mm *hinter* der Antriebsachse, also teils auf dem Stützrad.
Ballast vorne verschiebt ihn auf die Antriebsräder: mehr Normalkraft, also mehr
Schubkraft, bevor die Räder durchdrehen. Der Keil allein bringt auch etwas (20 : 6),
aber weniger. Der Pflug ist schlechter als gar nichts: Die schrägen Wände lenken
den eigenen Bot vom Gegner weg.

Trotzdem Keil + Ballast und nicht nur Ballast: Auf dem echten Tisch kann ein Keil
unter den Gegner fahren und dessen Räder entlasten. Gazebos Kontaktmodell bildet das
nur grob ab. Der Keil kostet nichts und hält den Ballast gleich mit.

Hinweise zum Drucken:
* **schwarz** drucken: Die Kamera sieht den unteren Rand des Mods. Das Netz blendet ihn
  aus, aber ein schwarzer Mod stört am wenigsten (auch die Gegner-Erkennung der anderen Teams 😉).
* Keilspitze mit 1,2 mm Dicke: langsam drucken, Spitze unten aufs Bett (keine Stützen nötig).
* Vorher prüfen, ob es ein **Gewichtslimit** im Wettbewerb gibt.

## Version 2: Kann man das beste Modell noch schlagen?

Auftrag: eine zweite Version, die das beste bisherige Modell (v1) schlägt.
Getestet wurde immer **v2 gegen v1** in der Sim, beide mit `keil_ballast`, v2 je zur
Hälfte auf jeder Seite, 20 Runden pro Spiel, 6 Spiele parallel (`use_sim_time`).

Ideen, und was davon funktioniert hat:

| Versuch | Ergebnis (Runden v2 : v1) | |
|---|---|---|
| **Neues Netz** (mehr Daten, 8 schwarz/weiße Zufallsgegner, Farbdrehung) + schnelleres Suchen/Anfahren | **117 : 99** (240 Runden, mit Start-Check; siehe unten) | ✅ übernommen |
| nur die schnelleren Fahrparameter, altes Netz | 54 : 60 (ohne Start-Check) | kein Effekt |
| „Matador“: Netz schätzt zusätzlich die Blickrichtung des Gegners; fährt er frontal auf uns zu, ausweichen und in die Flanke fahren | 27 : 60 (ohne Start-Check) | ❌ deutlich schlechter, abgeschaltet (`dodge:=false`) |

**Was v2 besser macht, ist also die Wahrnehmung**, nicht die Taktik (der Vorsprung ist knapp: 54 % der
entschiedenen Runden). v2 hat dreimal so
viele Trainingsbilder und viel mehr verschiedene Gegner gesehen. Am deutlichsten zeigt das
der Test mit einem **nie gesehenen Gegner** (`--holdout opp_armor`): v1-Daten → 28 % erkannt,
v2-Daten → **96 %**. Genau das braucht ihr gegen umgebaute Bots anderer Teams.

Der Matador verliert, weil das Ausweichen Zeit kostet. Der Gegner ist danach nicht
mehr da, wo der Bot ihn erwartet, und ein frontal schiebender `keil_ballast` gewinnt
das Duell ohnehin meist. Die Blickrichtungs-Ausgabe bleibt im Netz (kostet fast nichts)
und erscheint im Log als `facing=`. Wer will, kann die Taktik mit `-p dodge:=true` wieder einschalten.

Fahrparameter seit v2: `search_w 3.5`, `cruise_speed 0.35`. (v2 liegt jetzt als `models/sumo_net_v2.onnx` bei.)
Der Fahr-Node erkennt am Netz selbst, ob es v1 (4 Ausgaben) oder v2 (6 Ausgaben) ist.
Laufzeit mit OpenCV 4.5: 0,12 ms pro Bild auf einem PC-Kern, gleich wie v1.

## Version 3: mehr Daten, größeres Netz

Auftrag: noch mehr Daten und ein besseres Modell. Was v3 anders macht:

* **Eigener Bot mit `keil_ballast`** beim Sammeln (bisher: ohne Mod). So fahren wir ja.
  Damit Körper nicht ineinander teleportiert werden (der Keil ragt 15 cm vor), hält der
  Collector dann 26 cm Mindestabstand (`-p min_sep:=0.26`).
* **27 Gegnertypen** statt 13: 16 Zufallsgegner und unsere eigenen Mods als Gegner, je in
  schwarz und weiß (andere Teams bauen auch Keile).
* **Mehr schwere Fälle:** ¼ der Szenen mit Gegner im Bild hat ihn nah vor dem Bot (< 45 cm).
* **273.000 Bilder** insgesamt (v2: 165.000), 11 GB auf der Platte.
* **Größeres Netz:** 1,5× so viele Kanäle und eine zusätzliche Schicht. Verglichen wurden vier
  Größen (je 15 Epochen, gleiche Daten):

  | Netz | Multiply-Adds | Fehler Abstand | Fehler Blickrichtung | nie gesehener Gegner |
  |---|---|---|---|---|
  | Größe v2 | 15 M | 3,2 cm | 28° | 95,6 % |
  | + 2 Schichten | 23 M | 2,7 cm | 23° | 96,3 % |
  | 1,5× breiter | 31 M | 2,7 cm | 24° | 96,3 % |
  | **1,5× breiter + 1 Schicht (v3)** | **40 M** | **2,4 cm** | **19°** | 95,6 % |

Ergebnis v3 (30 Epochen, alle Daten) gegen v2:

| | v2 | **v3** |
|---|---|---|
| Gegner erkannt | 98,6 % | **99,0 %** (schwächster der 27 Typen: 98,1 %) |
| Fehler Bildposition | 0,018 | **0,013** |
| Fehler Abstand | 2,7 cm | **2,1 cm** |
| Fehler Randabstand | 1,7 cm | **1,3 cm** |
| Fehler Blickrichtung | 21° | **11°** |

**Im Kampf (Sim, beide mit `keil_ballast`, 240 Runden, beide Seiten) ist v3 aber nicht
messbar stärker:**

| v3 mit … | v3 : v2 | Unentschieden |
|---|---|---|
| gleichen Parametern | 91 : 82 | 67 |
| Wackeln schon ab 22 cm | 22 : 42 (120 Runden) | – |
| Wackeln ab 22 cm, schon nach 0,8 s | 28 : 50 (120 Runden) | – |
| ohne Wackeln | 84 : 85 | – |

Erklärung: Beide Netze sehen schon gut genug. Wenn zwei gleich gebaute Bots frontal schieben,
entscheidet die Mechanik, nicht die Wahrnehmung. Wackeln hilft Keil gegen Keil nicht, es
dreht den eigenen Keil weg vom Gegner. Mehr Siege bringt jetzt nur noch **bessere Mechanik**
(Gewicht, Reifen, Keilwinkel) oder eine **gelernte Taktik** (z. B. Reinforcement Learning
in der Sim); das wäre ein eigenes Projekt.

Warum v3 trotzdem Standard ist: Auf dem echten Bot ist die **Wahrnehmung das größte Risiko**
(echte Bilder ≠ Sim-Bilder). Dort zählt die genauere, mit mehr Gegnertypen und mit dem
eigenen Keil trainierte Erkennung. Rechenzeit siehe Abschnitt 3; v2 bleibt als Ausweichlösung.

**Simulations-Falle, die dabei auffiel:** Bei vielen parallelen Sims verpasst der Fahr-Plugin
eines Bots beim Start manchmal die Verbindung zur Bridge und fährt nie (bei 12 Sims mit 27
Robotern etwa jeder zweite Start!). Das entscheidet ein Match unbemerkt. Der Schiedsrichter
macht deshalb vor Runde 1 einen **Start-Check** (beide Bots müssen sich drehen) und bricht sonst ab
(`ABORTED: start check failed` → Sim neu starten).
Die Ergebnisse oben wurden **mit** diesem Check gemessen. Der erste v2-gegen-v1-Test lief noch ohne ihn
und ergab 119 : 85. Wiederholt mit Check: 117 : 99. v2 bleibt vorn, aber knapper, als es zuerst aussah.
Turnier und Mod-Empfehlung wurden mit Check wiederholt (Abschnitt Turnier).

## Gegen die Manta: gezielt trainiert

Die **Manta** ist die Rüstung aus `jetbot-ag/addons/manta`, der Gegner, den wir schlagen müssen.
Sie besteht aus einer breiten Schaufel vorne (176 mm, Spitze 1 mm über dem Boden), Panzer,
Radkästen und einem zweiten Keil hinten.

**1. Die Manta in der Sim.** Das Aussehen stammt aus den Original-STLs (`gazebo/models/manta_meshes`).
Die Physik nutzt Quader, die den Konturen folgen: Schaufel in zwei Neigungen, Seitenwangen,
Radkästen, Heckkeil, Panzer. Mesh-gegen-Mesh-Kontakte sind in Gazebo instabil, deshalb Quader.
Daraus erzeugt `make_variants.py` drei Modelle:
- `jetbot_mod_manta`: mit Kamera, fährt selbst.
- `jetbot_manta_b` und `jetbot_manta_w`: schwarz bzw. weiß, als Gegner in der Garage.

**Annahme Gewicht:** Die Teile haben 400 cm³. Voll gedruckt wären das ~500 g PLA. Angesetzt sind
**250 g** (Wände + Infill). *Wenn ihr das echte Gewicht der Manta kennt, bitte in
`MANTA_KG` (make_variants.py) eintragen und neu erzeugen.* Das Gewicht ist hier der entscheidende Faktor.

**2. Sparringspartner mit perfekter Wahrnehmung.** `src/sumo_oracle_driver.py` fährt mit denselben Regeln
wie unser Bot. Statt der Kamera bekommt er die exakten Sim-Positionen, also das, was ein fehlerfreies
Netz liefern würde. Gegen diese Manta zu gewinnen ist der **schwierigste Fall**. Ein echtes Team sieht
schlechter, reagiert langsamer und fährt eine andere Taktik.

**3. Erkennung.** Wir haben 36 000 Bilder nur mit der Manta (schwarz und weiß) aufgenommen, eigener Bot
mit Keil (`-p opponents:=opp_manta`). Ein Ordner mit 3 000 Bildern wurde nie trainiert und dient als Test:

| Netz | erkannt | Abstandsfehler | Seitenfehler |
|---|---|---|---|
| v3 (Manta nie gesehen) | 97,3 % | 4,0 cm | 0,025 |
| **v3m** (v3-Architektur + Manta-Daten) | **98,6 %** | **2,6 cm** | **0,014** |

v3m ist auf allen anderen Gegnern gleich gut wie v3. Im Duell v3m gegen v3 steht es 34 : 38
(48 Unentschieden), also gleich stark. v3m war danach das Standardnetz
(seit v4: `models/sumo_net_v3m.onnx`), v3 liegt als `sumo_net_v3.onnx` daneben.

**4. Kämpfe gegen die Manta** (Runden unser Bot : Manta; je die Hälfte auf beiden Seiten;
alle mit Start-Check; Ballast = Gewicht in den Taschen des Keils):

| Unser Bot | Netz | Ergebnis | |
|---|---|---|---|
| JetBot ohne Mod | v3 | 2 : 27 | chancenlos |
| Rammbock | v3 | 4 : 14 | (nur eine Seite) |
| Keil | v3 | 8 : 25 | |
| Ballast 150 g ohne Keil | v3 | 10 : 26 | |
| Keil + 150 g | v3 | 48 : 55 | ausgeglichen |
| Keil + 150 g | v3m | 19 : 16 | |
| Keil + 250 g | v3 | 66 : 39 | |
| **Keil + 250 g** | **v3m** | **48 : 20** | **70 % der Entscheidungen**, p < 0,001 |
| Keil + 320 g | v3 | 42 : 27 | |
| Keil + 320 g | v3m | 24 : 12 | |
| Keil + 250 g + Ausweichen (`dodge:=true`) | v3m | 6 : 34 | schlecht |

**Die echte Manta ist schwarz.** Die Kämpfe oben liefen noch gegen eine weiße Manta.
`jetbot_mod_manta` ist jetzt schwarz. Schwarz auf dem schwarzen Ring hat weniger Kontrast.
Die Erkennung bleibt trotzdem gut: v3m findet die schwarze Manta zu 97,9 % (Abstandsfehler 2,9 cm),
die weiße zu 98,4 % (2,3 cm).
Wiederholte Kämpfe gegen die **schwarze** Manta (Netz v3m):

| Unser Bot | Ergebnis |
|---|---|
| Keil + 150 g | 16 : 17 |
| **Keil + 250 g** | **50 : 23** |
| Keil + 320 g | 25 : 10 |

Gleiches Bild wie mit der weißen Manta: Mit 150 g steht es ungefähr gleich, ab 250 g gewinnen wir klar.

**Was wir daraus lernen:**
- **Gewicht schlägt Schaufel.** Beide Bots haben einen Keil mit Spitze knapp über dem Boden.
  Wenn Keil gegen Keil frontal schiebt, gewinnt der Schwerere. Mit 150 g sind wir gegen die
  (angenommen 250 g schwere) Manta etwa gleich auf. Ab **250 g** gewinnen wir klar. Mit 320 g
  wird es nicht messbar besser (Unterschied im Rauschen), braucht aber Blei.
- **Nicht ausweichen.** Die Manta dreht ihre Schaufel immer zu uns. Wer seitlich vorbei will,
  zeigt ihr die eigene Flanke und fliegt raus (6 : 34).
- Das Manta-Training verbessert die **Erkennung** (wichtig am echten Bot). Im Kampf bringt es
  nur ein wenig, weil die Sim-Wahrnehmung schon vorher fast perfekt war.

**Empfehlung gegen die Manta:** `keil_ballast` drucken, beide Taschen (2 × 24 × 50 × 20 mm = 48 cm³)
**voll mit Stahlkugeln (~235 g)** oder mit **Bleischrot (~250 g reichen, voll ~340 g)** füllen.
Netz v3m, Taktik wie bisher (frontal, kein Ausweichen). Vorher prüfen, ob es ein Gewichtslimit gibt.

```bash
# Kampf gegen die Manta ansehen (Manta fährt mit perfekter Wahrnehmung):
ros2 launch jetbot_digitaltwin sumo.launch.py bot1:=jetbot_mod_keil_ballast250 bot2:=jetbot_mod_manta
ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true -p use_sim_time:=true
ros2 run jetbot_digitaltwin sumo_oracle_driver.py --ros-args -p robot:=jetbot_2 -p opponent:=jetbot_1 -p use_sim_time:=true
ros2 run jetbot_digitaltwin sumo_referee.py --ros-args -p use_sim_time:=true
# Manta-Daten sammeln (nur Manta als Gegner):
ros2 run jetbot_digitaltwin sumo_dataset_collector.py --ros-args -p min_sep:=0.26 -p opponents:=opp_manta -p out_dir:=$HOME/sumo_dataset/m/w0
```

## Version 4: echte Kamera + echte Bilder

Der erste Test mit echten Bildern (`sumo_real_capture.py`, 16.12., 380 gelabelte Bilder
im Labor) zeigte: **v3m versagt auf echten Bildern komplett.** Sie meldet immer einen
Gegner in ~16 cm, auch wenn keiner da ist.

| v3m auf echten Bildern | echt | Sim |
|---|---|---|
| Manta erkannt | 100 % | 98 % |
| „kein Gegner“ richtig | **0 %** | 98 % |
| Abstandsfehler | 55 cm | 2,6 cm |

**Ursache: Die simulierte Kamera sah ganz anders aus als die echte.** Vermessen über
die Manta an bekannten Stellen und die weiße Linie in bekanntem Abstand:

| | Sim (bis v3m) | echt |
|---|---|---|
| Bild | rundes Fisheye, schwarze Ecken | ganzes 4:3-Bild gefüllt |
| Sichtfeld horizontal | 160° | **~124°** (297 px/rad bei 640 px) |
| Neigung | 11,5° nach unten | **~9° nach oben** (Horizont bei Zeile ~287 von 480) |
| Höhe | 10 cm | 10 cm |
| Farbe | neutral | stark rosa (IMX219 am Jetson) |

**Was v4 anders macht:**
1. `sim_to_real()` in `sumo_train.py` rechnet die gespeicherten Sim-Bilder auf die
   echte Kamera um, also auf Sichtfeld, Neigung und Bildform. Neu sammeln war nicht nötig,
   weil das Sim-Fisheye mehr abdeckt als die echte Kamera. Gegner außerhalb der ~124°
   gelten als „nicht sichtbar“. Konstanten: `CAM_F`, `CAM_PITCH_UP`.
2. Echte Bilder kommen mit ins Training (`--real`, ~10 % jeder Epoche).
3. `sumo_driver_node.py` mit `sim:=true` rechnet genauso um. Alte Netze in der Sim:
   `-p fisheye:=true`.

**Ergebnis auf einer echten Runde, die nie trainiert wurde** (Runden 1–3 trainiert,
Runde 4 getestet, `models/sumo_net_v4_realtest_train.log`):

| | v3m | nur Kamera umgerechnet | **+ echte Bilder** |
|---|---|---|---|
| „kein Gegner“ richtig | 0 % | 0 % | **100 %** |
| Manta gefunden | 100 % | 100 % | 82 % (bis 0,7 m: 100 %) |
| Positionsfehler x | 0,32 | 0,30 | **0,045** (~4°) |
| Abstandsfehler | 55 cm | 56 cm | **8,5 cm** |

Die Kamera-Umrechnung allein reicht also nicht. Farbe und Umgebung sind zu
verschieden, erst die echten Bilder bringen den Sprung. Übersehen wird die Manta
nur ab 0,9 m. Die endgültige v4 (`models/sumo_net.onnx`) ist mit allen 4 Runden
trainiert. In der Sim ist sie so gut wie v3m (98–99 % erkannt, ~2 cm Abstandsfehler).

**Grenzen, ehrlich:**
- Alle echten Bilder stammen aus **einem** Raum, von **einer** Stelle, bei **einem** Licht.
  Die Testrunde hatte denselben Hintergrund. Woanders kann es schlechter sein.
- Der Rand war immer 60–70 cm weit weg. **Wie der Rand von nah aussieht, hat v4 nie echt gesehen.**
- Auf Bildern ohne Arena (Bot auf dem Tisch, Personen im Bild) meldet auch v4 fast immer
  einen Gegner. Leute direkt am Ring könnten also stören.
- Die Blickrichtung des Gegners (nur für `dodge`) ist auf echten Bildern unbrauchbar.
- In der Sim noch nicht neu gegen andere Netze gekämpft.

**Nächste Aufnahme** (je ~10 min, `sumo_real_capture.py`): Runden nah am Rand (~10 cm)
und am Rand mit Blick nach außen, ein anderer Platz im Raum, anderes Licht und
„kein Gegner“ mit Leuten um den Ring. Dann mit `--real` neu trainieren.

```bash
# v4: Sim-Daten + echte Sitzungen (je Runde ein Ordner mit labels.csv + images/)
python3 src/sumo_train.py --heading --width 1.5 --extra 1 --epochs 15 \
    --data ~/sumo_dataset/w* ~/sumo_dataset/[pqr]/w* ~/sumo_dataset/m/w{0..10} \
    --real ~/sumo_real_dl/rounds/r0 ~/sumo_real_dl/rounds/r1 ~/sumo_real_dl/rounds/r2 ~/sumo_real_dl/rounds/r3 \
    --out models/sumo_net.onnx
# Test auf echter Runde, die nicht trainiert wird: statt --real ... r3 ->  --real-test .../r3
```

## Version 5: echte JetBots und Bilder ohne Gegner

v4 kannte in echt nur die Manta. Dazu kommen jetzt zwei Bildquellen, beide von der echten Bot-Kamera:
- **570 Fotos normaler JetBots im Labor-Ring** einer anderen Gruppe (Ordner leer/weit/mittel/nah/rand/zwei).
  Gelabelt mit deren YOLO-Modell (`best.pt`, eine Klasse `jetbot`): Richtung = Kastenmitte,
  Abstand nah über die Unterkante auf dem Boden (gegen die Manta-Labels geprüft), weit über die
  Kastenhöhe. Bei zwei Bots zählt der nähere. Der Abstand ist damit nur grob (nicht gemessen).
  Kästen unter 0,5 Sicherheit verworfen: das YOLO hält Personen und Stühle sonst manchmal für JetBots.
- **981 Bilder ohne Gegner** (Bot auf dem Tisch, Leute im Raum) als „nichts sehen“.

Bei diesen Bildern ist der Randabstand unbekannt (`edge_dist = -1`), der Rand-Fehler zählt dort nicht.
Die Bilder selbst bleiben lokal (Personen darauf), nur das Netz kommt ins Repo.

Ehrlicher Test (`models/sumo_net_v5_realtest_train.log`): jeweils die letzten 20 % (zeitlich) jeder
Quelle und Manta-Runde 4 nie trainiert:

| Test | v4 | **v5** |
|---|---|---|
| Manta (Runde 4): erkannt / „nichts“ richtig | 82 % / 100 % | **94 % / 100 %** |
| Manta: Richtung / Abstand | 0,045 / 8,5 cm | 0,045 / 9,8 cm |
| normale JetBots: erkannt | 100 % | 100 % |
| normale JetBots: Richtung / Abstand | 0,17 / 54 cm | **0,030 (~2,5°) / 4,4 cm** |
| Bilder ohne Gegner mit Leuten: richtig | 0 % | **79 %** |

Grenzen: weiterhin nur ein Raum, und den Rand von nah hat auch v5 nie echt gesehen.
Leute im Bild lösen noch in etwa jedem fünften Bild einen Fehlalarm aus.

```bash
# v5 (Ordner mit labels.csv + images/, Bilder lokal)
python3 src/sumo_train.py --heading --width 1.5 --extra 1 --epochs 15 \
    --data ~/sumo_dataset/w* ~/sumo_dataset/[pqr]/w* ~/sumo_dataset/m/w{0..10} \
    --real ~/sumo_real_dl/rounds/r{0..3} ~/sumo_real_dl/jetbot_lab ~/sumo_real_dl/free_all \
    --out models/sumo_net.onnx
```

## Eigene Daten erzeugen und neu trainieren

```bash
# Sim ohne Fenster + Collector (mehrere parallel: je eigene ROS_DOMAIN_ID und IGN_PARTITION/GZ_PARTITION)
ros2 launch jetbot_digitaltwin sumo.launch.py gui:=false
ros2 run jetbot_digitaltwin sumo_dataset_collector.py --ros-args -p samples:=20000 -p out_dir:=$HOME/sumo_dataset/w0

# Training (PC mit GPU; braucht torch, torchvision, onnx)
python3 src/sumo_train.py --data ~/sumo_dataset/w* --out models/sumo_net.onnx --epochs 30
# v2 (mit Blickrichtung des Gegners), Test mit einem nie gesehenen Gegner:
python3 src/sumo_train.py --heading --width 1.5 --extra 1 --data ~/sumo_dataset/w* ~/sumo_dataset/p/w* ~/sumo_dataset/q/w* ~/sumo_dataset/r/w* --out models/sumo_net.onnx
# v3-Daten (eigener Bot mit Keil, Gegner ohne Physik = schneller):
ros2 launch jetbot_digitaltwin sumo.launch.py gui:=false bot1:=jetbot_mod_keil_ballast static_opponents:=true
ros2 run jetbot_digitaltwin sumo_dataset_collector.py --ros-args -p min_sep:=0.26 -p out_dir:=$HOME/sumo_dataset/r/w0
python3 src/sumo_train.py --holdout opp_armor --data ... --out /tmp/test.onnx
```

**CPU statt GPU?** Die Physik (DART) läuft in Gazebo nur auf der CPU, die GPU
rendert nur die Kamerabilder. Darum ist die GPU bei der Datenerzeugung kaum ausgelastet.
Training läuft komplett auf der GPU.

Der größte CPU-Fresser war das Teleportieren: Anfangs startete jeder Aufruf ein
`ign service`-Programm (Ruby), ~0,4 s CPU pro Bild. Jetzt stellt die ROS-Bridge
`set_pose` als ROS-Service bereit (`sumo.launch.py`), ein Aufruf dauert ~1 ms.
Ergebnis: ~4,5 statt ~2 Bilder/s pro Sim, mit 12 Sims ~55 statt ~22 Bilder/s
(16 Kerne). Ohne die Bridge fällt der Collector automatisch auf das CLI zurück.
Der Physik-Takt der Welt ist 4 ms statt 1 ms (2 mm pro Schritt bei 0,5 m/s).
Das spart ~4× CPU pro Sim.

## Offene Punkte – bitte am echten Bot prüfen

1. ~~Kamera-Sichtfeld~~: gemessen, siehe „Version 4“. Ändert sich die Kamerahalterung,
   `CAM_F` / `CAM_PITCH_UP` in `sumo_train.py` neu bestimmen.
2. ~~Kamera auf dem Kopf?~~ Nein, das Bild steht richtig.
3. **Echter Ring:** 165 cm Durchmesser (Sim: 150 cm), Boden grau statt schwarz.
4. **Fahrparameter kalibrieren:** `max_speed` ≤ `max_wheel_speed` des Motortreibers (0,4 m/s),
   `edge_stop` erhöhen, falls der Bot zu spät bremst (echte Motoren rollen nach).
5. **Erst mit echten Bildern testen**, bevor er fährt: `motor_driver` mit `-p backend:=dry`
   starten und im Log von `sumo_driver_node` prüfen, ob `opp`/`edge` stimmen.
6. **Mehr echte Bilder:** nah am Rand, anderer Platz, anderes Licht (siehe „Version 4“, `src/sumo_real_capture.py` unten).

### Echte Daten vom Bot: `sumo_real_capture.py`

Misst in einer Sitzung (~30 min), wie gut das Netz auf **echten** Bildern ist. Die Bilder werden
dabei gelabelt gespeichert, im selben Format wie die Sim-Daten. `sumo_train.py --data` kann sie
also direkt benutzen, z. B. für eine v4 mit echten Bildern.

Das Skript läuft **in der VM**, nicht auf dem Bot. Es liest standardmäßig
`/camera/image_raw/compressed` (JPEG, Best Effort).

**Vorbereitung:**
- Bot: `cd ~/jetbot_ros && ./start_all.sh 42`. Bot aufbocken; es darf nichts `/cmd_vel` senden
  (kein Teleop, kein `sumo_driver_node.py`).
- VM: ROS mit `ROS_DOMAIN_ID=42` und `ROS_STATIC_PEERS=192.168.50.2`; dazu `python3-opencv`.
- Maßband, die Manta, ~30 min.

Die gemessene Rechenzeit (`infer_ms`) ist die der VM. Für die Rechenzeit auf dem Nano müsste das
Skript auf dem Bot selbst laufen.

```bash
python3 src/sumo_real_capture.py        # geführte Sitzung -> ~/sumo_real/<Datum_Uhrzeit>/
```

**Ablauf** (das Skript fragt alles nacheinander ab):
1. Unseren Bot in den Ring stellen. Abstand **Frontstoßstange → weiße Linie geradeaus** in cm eingeben.
2. Wie steht die Manta? Schaufel zu uns / Rücken / Seite.
3. Das Skript nennt 17 Positionen, z. B. „40 cm geradeaus, 25 cm links“. Gemessen wird vom Boden
   **unter unserer Kamera** bis zur **Mitte der Manta**. Manta hinstellen, Enter drücken: Das Skript
   macht 5 Bilder und zeigt sofort, was das Netz gesehen hat. `s` überspringt eine Position
   (z. B. wenn sie außerhalb des Rings liegt), `n` beendet die Runde.
4. Manta aus dem Bild nehmen, Enter: Bilder „kein Gegner“.
5. Mehrere Runden: andere Stelle im Ring, andere Manta-Richtung, anderes Licht. `q` beendet.
   Vier Runden ergeben ~400 Bilder.

**Am Ende** steht ein Bericht auf dem Bildschirm und in `report_labels.txt`:
- Manta erkannt in % und „kein Gegner“ richtig in %.
- Fehler bei Position, Abstand und Rand, jeweils mit den Sim-Werten zum Vergleich.
- **echtes Sichtfeld der Kamera**, geschätzt aus den weiten Positionen (Offener Punkt 1).
- **Rechenzeit des Netzes auf dem Nano** und Bilder/s der Kamera (wichtig für die Frage v3m oder v2).

Mit `--model sumo_net_v2.onnx` lässt sich gleich auch v2 testen.

```bash
python3 sumo_real_capture.py --free      # echten Kampf mitschneiden: 2 Bilder/s ohne Labels, Ctrl-C beendet
# am PC: alte Sitzung mit einem anderen Netz neu bewerten (z. B. eine spätere v4)
python3 src/sumo_real_capture.py --report ~/sumo_real/<Sitzung> --model models/sumo_net_v2.onnx
```

Danach den Ordner `~/sumo_real` als Zip zum Training bereitstellen (z. B. als GitHub-Release).
