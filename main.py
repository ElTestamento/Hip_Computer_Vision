import os
import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from ultralytics import YOLO
import joblib
import pandas as pd
from tkinter import filedialog
import threading
import queue
import time


class HipAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hüftröntgen-Analysesystem")
        self.root.geometry("800x600")

        # Lade die Modelle
        self.model_dir = os.path.dirname(os.path.abspath(__file__))
        self.load_models()

        # Erstelle die Benutzeroberfläche
        self.create_ui()

        # Flags für den aktuellen Modus
        self.camera_active = False
        self.camera_thread = None
        self.camera = None

        # Queue für Thread-sichere Kommunikation
        self.frame_queue = queue.Queue(maxsize=1)

        # Drag & Drop-Bereich Variablen
        self.drop_area_active = False
        self.current_image = None

        # Variablen für die Kamera-Erkennung
        self.last_detection_time = 0
        self.last_detection_results = None
        self.detection_display_time = 2.0  # Sekunden, die die Erkennung angezeigt wird
        self.analyze_every_n_frames = 15  # Nur jedes n-te Frame analysieren

        # Frame-Update regelmäßig aufrufen
        self.update_frame()

    def load_models(self):
        try:
            # Pfade zu den Modellen
            yolo_model_path = os.path.join(self.model_dir, "best.pt")
            inc_model_path = os.path.join(self.model_dir, "assessment_inc_model.pkl")
            ante_model_path = os.path.join(self.model_dir, "assessment_ante_model.pkl")

            # Lade die Modelle
            self.yolo_model = YOLO(yolo_model_path)
            self.inc_model = joblib.load(inc_model_path)
            self.ante_model = joblib.load(ante_model_path)

            print("Modelle erfolgreich geladen.")
        except Exception as e:
            print(f"Fehler beim Laden der Modelle: {e}")
            self.show_error("Modellfehler", f"Die Modelle konnten nicht geladen werden: {e}")
            self.root.after(2000, self.root.destroy)

    def create_ui(self):
        # Haupt-Container
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill="both", expand=True)

        # Titel
        title_label = ttk.Label(main_frame, text="Hüftröntgen-Analysesystem", font=("Arial", 18, "bold"))
        title_label.pack(pady=10)

        # Auswahl-Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(pady=20)

        picture_btn = ttk.Button(button_frame, text="Bild analysieren", command=self.activate_picture_mode, width=20)
        picture_btn.grid(row=0, column=0, padx=10)

        video_btn = ttk.Button(button_frame, text="Kamera aktivieren", command=self.activate_camera_mode, width=20)
        video_btn.grid(row=0, column=1, padx=10)

        # Anzeige-Bereich für Bilder und Kamera
        self.display_frame = ttk.Frame(main_frame, borderwidth=2, relief="groove")
        self.display_frame.pack(fill="both", expand=True, pady=10)

        # Anfangstext im Anzeige-Bereich
        self.display_label = ttk.Label(self.display_frame, text="Wählen Sie einen Modus (Bild oder Kamera)",
                                       font=("Arial", 12), anchor="center")
        self.display_label.pack(fill="both", expand=True)

        # Ergebnis-Bereich
        self.result_frame = ttk.Frame(main_frame)
        self.result_frame.pack(fill="x", pady=10)

        self.result_label = ttk.Label(self.result_frame, text="", font=("Arial", 10), wraplength=780)
        self.result_label.pack(fill="x")

    def activate_picture_mode(self):
        # Deaktiviere Kamera, falls aktiv
        self.deactivate_camera()

        # Säubere den Anzeige-Bereich
        for widget in self.display_frame.winfo_children():
            widget.destroy()

        # Erstelle Drag & Drop-Bereich
        self.drop_area = ttk.Label(self.display_frame, text="Bild hier hineinziehen oder klicken zum Durchsuchen",
                                   font=("Arial", 12), anchor="center")
        self.drop_area.pack(fill="both", expand=True)

        # Aktiviere Drag & Drop
        self.drop_area.bind("<Button-1>", self.browse_file)

        # Prüfe, ob TkinterDnD verfügbar ist
        if hasattr(self.root, 'drop_target_register'):
            self.root.drop_target_register("DND_Files")
            self.root.dnd_bind("<<Drop>>", self.handle_drop)

        self.drop_area_active = True
        self.result_label.config(text="Bereit zum Bildimport")

    def activate_camera_mode(self):
        # Deaktiviere Drop-Bereich, falls aktiv
        self.drop_area_active = False

        # Säubere den Anzeige-Bereich
        for widget in self.display_frame.winfo_children():
            widget.destroy()

        # Erstelle Videobereich
        self.video_label = ttk.Label(self.display_frame)
        self.video_label.pack(fill="both", expand=True)

        # Zurücksetzen der Erkennungsvariablen
        self.last_detection_time = 0
        self.last_detection_results = None

        # Starte Kamera in einem separaten Thread
        self.camera_active = True
        self.camera_thread = threading.Thread(target=self.start_camera)
        self.camera_thread.daemon = True
        self.camera_thread.start()

        self.result_label.config(text="Kamera aktiviert. Halten Sie ein Röntgenbild vor die Kamera.")

    def start_camera(self):
        """Kamera-Thread-Funktion - führt nur Bilderfassung und Analyse durch, keine GUI-Updates"""
        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            # Versuche eine Webcam mit Index 1, falls 0 nicht funktioniert
            self.camera = cv2.VideoCapture(1)
            if not self.camera.isOpened():
                # Thread-sicheres GUI-Update
                self.root.after(0, lambda: self.result_label.config(
                    text="Fehler: Keine Kamera gefunden oder konnte nicht geöffnet werden!"))
                return

        frame_count = 0

        while self.camera_active:
            ret, frame = self.camera.read()
            if not ret:
                break

            # Überprüfe, ob Analyse durchgeführt werden soll
            current_time = time.time()
            should_analyze = False

            if frame_count % self.analyze_every_n_frames == 0:
                should_analyze = True

            frame_to_display = frame.copy()

            # Wenn eine Analyse durchgeführt werden soll
            if should_analyze:
                # Analysiere das Bild
                results = self.analyze_image(frame)

                # Wenn Ergebnisse vorhanden sind und beide Objekte erkannt wurden
                if results and all(results['objects'][k]['detected'] for k in ['Cup', 'aperture']):
                    # Zeichne Ergebnisse
                    frame_with_results = self.draw_results(frame.copy(), results)

                    # Speichere die Zeit und die Ergebnisse
                    self.last_detection_time = current_time
                    self.last_detection_results = results

                    # Verwende dieses Frame mit Ergebnissen
                    frame_to_display = frame_with_results

                    # Thread-sicheres GUI-Update der Ergebnisse
                    result_text = self.format_results(results)
                    self.root.after(0, lambda text=result_text: self.result_label.config(text=text))

            # Wenn keine neue Erkennung, aber letzte Erkennung noch angezeigt werden soll
            elif self.last_detection_results and current_time - self.last_detection_time < self.detection_display_time:
                # Zeichne die letzte Erkennung auf das aktuelle Frame
                frame_to_display = self.draw_results(frame.copy(), self.last_detection_results)

            frame_count += 1

            # Konvertiere das Frame für die Anzeige
            cv2_im = cv2.cvtColor(frame_to_display, cv2.COLOR_BGR2RGB)

            # Aktualisiere die Queue mit dem neuesten Frame (überschreibe alte Frames)
            try:
                # Entferne altes Frame, falls vorhanden
                if not self.frame_queue.empty():
                    self.frame_queue.get_nowait()
                # Füge neues Frame hinzu
                self.frame_queue.put_nowait(cv2_im)
            except queue.Full:
                pass  # Queue ist voll, überspringe dieses Frame

    def update_frame(self):
        """Holt das neueste Frame aus der Queue und aktualisiert die GUI im Hauptthread"""
        if hasattr(self, 'video_label') and self.camera_active:
            try:
                # Nur abholen, wenn ein Frame verfügbar ist
                if not self.frame_queue.empty():
                    cv2_im = self.frame_queue.get_nowait()

                    # Konvertiere zu PIL Image
                    img = Image.fromarray(cv2_im)

                    # Skaliere das Bild proportional zur Anzeigegröße
                    display_width = self.display_frame.winfo_width()
                    display_height = self.display_frame.winfo_height()

                    img = self.resize_image(img, display_width, display_height)

                    # Konvertiere zu PhotoImage
                    imgtk = ImageTk.PhotoImage(image=img)

                    # Update das Label
                    self.video_label.imgtk = imgtk
                    self.video_label.config(image=imgtk)
            except queue.Empty:
                pass  # Queue ist leer, kein Problem

        # Rufe diese Funktion alle 33ms auf (etwa 30 FPS)
        self.root.after(33, self.update_frame)

    def deactivate_camera(self):
        self.camera_active = False
        if self.camera:
            self.camera.release()
            self.camera = None

        # Leere die Frame-Queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def browse_file(self, event=None):
        file_path = filedialog.askopenfilename(
            title="Wähle ein Bild",
            filetypes=[("Bild Dateien", "*.png *.jpg *.jpeg")]
        )

        if file_path:
            self.process_image_file(file_path)

    def handle_drop(self, event):
        # Verarbeite die gedropten Dateien
        file_path = event.data

        # Entferne Anführungszeichen und Leerzeichen, falls vorhanden
        file_path = file_path.strip().strip('"')

        if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            self.process_image_file(file_path)
        else:
            self.show_error("Falscher Dateityp", "Bitte nur Bilddateien (PNG, JPG, JPEG) importieren.")

    def process_image_file(self, file_path):
        try:
            # Lade das Bild
            img = Image.open(file_path)
            self.current_image = img

            # Konvertiere für OpenCV
            cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            # Analysiere das Bild
            results = self.analyze_image(cv_img)

            # Wenn Ergebnisse vorhanden sind, zeichne sie auf das Bild
            if results:
                cv_img = self.draw_results(cv_img, results)

                # Konvertiere zurück zu PIL für die Anzeige
                img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
                self.display_image(img)

                # Zeige Ergebnisse
                result_text = self.format_results(results)
                self.result_label.config(text=result_text)
            else:
                self.display_image(img)
                self.result_label.config(text="Keine Objekte erkannt!")

        except Exception as e:
            self.show_error("Bildfehler", f"Fehler bei der Bildverarbeitung: {e}")

    def analyze_image(self, img):
        try:
            # YOLO-Vorhersage
            yolo_results = self.yolo_model.predict(img, conf=0.25)

            # Extrahiere Features aus den erkannten Objekten
            features = {
                'Cup': {'detected': False, 'x': None, 'y': None, 'width': None, 'height': None, 'conf': None},
                'aperture': {'detected': False, 'x': None, 'y': None, 'width': None, 'height': None, 'conf': None}
            }

            # Sammle erkannte Objekte
            for r in yolo_results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = self.yolo_model.names[cls_id]
                    conf = box.conf[0].item()

                    # Wir arbeiten nur mit Cup und aperture
                    if cls_name in ['Cup', 'aperture']:
                        if not features[cls_name]['detected'] or conf > features[cls_name].get('conf', 0):
                            # Extrahiere Koordinaten
                            xyxy = box.xyxy[0].cpu().numpy()  # Format: [x1, y1, x2, y2]
                            x_center = (xyxy[0] + xyxy[2]) / 2
                            y_center = (xyxy[1] + xyxy[3]) / 2
                            width = xyxy[2] - xyxy[0]
                            height = xyxy[3] - xyxy[1]

                            features[cls_name] = {
                                'detected': True,
                                'x': x_center,
                                'y': y_center,
                                'width': width,
                                'height': height,
                                'conf': conf,
                                'xyxy': xyxy
                            }

            # Wenn Cup und aperture erkannt wurden, berechne Features und mache Vorhersagen
            results = {'objects': features}

            if features['Cup']['detected'] and features['aperture']['detected']:
                # Berechne grundlegende Features
                dx = features['aperture']['x'] - features['Cup']['x']
                dy = features['aperture']['y'] - features['Cup']['y']
                angle = np.degrees(np.arctan2(dy, dx))
                distance = np.sqrt(dx ** 2 + dy ** 2)

                results['angle'] = angle
                results['distance'] = distance

                # Erstelle Feature-Dict für die Modelle
                feature_dict = {}

                # Direkte Features
                for cls_name, feat in features.items():
                    for k, v in feat.items():
                        if k != 'detected' and k != 'xyxy':
                            feature_dict[f'{cls_name.lower()}_{k}'] = v

                # Zusätzliche berechnete Features
                feature_dict['angle'] = angle
                feature_dict['distance'] = distance

                # Größenverhältnis
                area_ratio = (features['Cup']['width'] * features['Cup']['height']) / \
                             (features['aperture']['width'] * features['aperture']['height'])
                feature_dict['area_ratio'] = area_ratio

                # Höhen und Breitenverhältnis
                width_ratio = features['Cup']['width'] / features['aperture']['width']
                height_ratio = features['Cup']['height'] / features['aperture']['height']
                feature_dict['width_ratio'] = width_ratio
                feature_dict['height_ratio'] = height_ratio

                # Relativer Positionswinkel (normalisiert)
                normalized_angle = (angle + 180) % 360  # Normalisiere auf 0-360°
                feature_dict['normalized_angle'] = normalized_angle

                # Erstelle DataFrame für die Vorhersage
                feature_df = pd.DataFrame([feature_dict])

                # Führe Vorhersagen durch, wenn die Modelle verfügbar sind
                if hasattr(self, 'inc_model') and hasattr(self, 'ante_model'):
                    try:
                        # Stelle sicher, dass die richtigen Features vorhanden sind
                        if hasattr(self.inc_model, 'feature_names_in_'):
                            # Überprüfe, ob alle nötigen Features vorhanden sind
                            missing_features = set(self.inc_model.feature_names_in_) - set(feature_df.columns)
                            for feat in missing_features:
                                feature_df[feat] = 0  # Setze fehlende Features auf 0

                            # Sortiere die Spalten entsprechend dem Modell
                            feature_df_inc = feature_df[self.inc_model.feature_names_in_]
                        else:
                            feature_df_inc = feature_df

                        # Gleiches für das ante-Modell
                        if hasattr(self.ante_model, 'feature_names_in_'):
                            missing_features = set(self.ante_model.feature_names_in_) - set(feature_df.columns)
                            for feat in missing_features:
                                feature_df[feat] = 0

                            feature_df_ante = feature_df[self.ante_model.feature_names_in_]
                        else:
                            feature_df_ante = feature_df

                        # Mache Vorhersagen
                        inc_pred = self.inc_model.predict(feature_df_inc)[0]
                        ante_pred = self.ante_model.predict(feature_df_ante)[0]

                        # Konvertiere zu 'correct' oder 'false'
                        inc_label = 'correct' if inc_pred == 1 else 'false'
                        ante_label = 'correct' if ante_pred == 1 else 'false'

                        # Speichere die Vorhersagen
                        results['assessment_inc'] = inc_label
                        results['assessment_ante'] = ante_label

                        # Hole Wahrscheinlichkeiten, wenn verfügbar
                        if hasattr(self.inc_model, 'predict_proba'):
                            inc_probs = self.inc_model.predict_proba(feature_df_inc)[0]
                            ante_probs = self.ante_model.predict_proba(feature_df_ante)[0]

                            # Wahrscheinlichkeit für die vorhergesagte Klasse
                            inc_prob = inc_probs[1] if inc_pred == 1 else inc_probs[0]
                            ante_prob = ante_probs[1] if ante_pred == 1 else ante_probs[0]

                            results['assessment_inc_prob'] = inc_prob
                            results['assessment_ante_prob'] = ante_prob

                    except Exception as e:
                        print(f"Fehler bei der Assessment-Vorhersage: {e}")

            return results

        except Exception as e:
            print(f"Fehler bei der Bildanalyse: {e}")
            return None

    def draw_results(self, img, results):
        features = results['objects']

        # Zeichne die erkannten Objekte
        for cls_name, feat in features.items():
            if feat['detected']:
                box = feat['xyxy'].astype(int)
                color = (0, 255, 0) if cls_name == 'Cup' else (0, 0, 255)
                cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, 2)
                cv2.putText(img, f'{cls_name}', (box[0], box[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Wenn Cup und aperture erkannt wurden, zeichne Winkel und Bewertungen
        if features['Cup']['detected'] and features['aperture']['detected']:
            # Zeichne eine Verbindungslinie zwischen Cup und aperture
            cup_center = (int(features['Cup']['x']), int(features['Cup']['y']))
            aperture_center = (int(features['aperture']['x']), int(features['aperture']['y']))
            cv2.line(img, cup_center, aperture_center, (255, 0, 255), 2)

            # Zeichne den Winkel im Bild
            angle = results.get('angle', 0)
            cv2.putText(img, f'Winkel: {angle:.1f}°',
                        (cup_center[0] + 10, cup_center[1] - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            # Zeichne den Abstand
            distance = results.get('distance', 0)
            cv2.putText(img, f'Abstand: {distance:.1f} px',
                        (cup_center[0] + 10, cup_center[1] - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            # Zeichne die Assessment-Vorhersagen
            if 'assessment_inc' in results:
                inc_color = (0, 255, 0) if results['assessment_inc'] == 'correct' else (0, 0, 255)
                ante_color = (0, 255, 0) if results['assessment_ante'] == 'correct' else (0, 0, 255)

                # Erstelle einen halbtransparenten Hintergrund für den Text
                overlay = img.copy()
                cv2.rectangle(overlay, (10, 10), (500, 120), (255, 255, 255), -1)
                cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

                # Zeichne Assessment-Texte
                inc_text = f"Assessment Inc: {results['assessment_inc']}"
                if 'assessment_inc_prob' in results:
                    inc_text += f" ({results['assessment_inc_prob']:.2f})"

                ante_text = f"Assessment Ante: {results['assessment_ante']}"
                if 'assessment_ante_prob' in results:
                    ante_text += f" ({results['assessment_ante_prob']:.2f})"

                cv2.putText(img, inc_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, inc_color, 2)
                cv2.putText(img, ante_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, ante_color, 2)

        return img

    def display_image(self, img):
        # Säubere den Anzeige-Bereich
        for widget in self.display_frame.winfo_children():
            widget.destroy()

        # Skaliere das Bild proportional zur Anzeigegröße
        display_width = self.display_frame.winfo_width()
        display_height = self.display_frame.winfo_height()

        img = self.resize_image(img, display_width, display_height)

        # Konvertiere zu PhotoImage
        photo = ImageTk.PhotoImage(img)

        # Erstelle ein Label für das Bild
        img_label = ttk.Label(self.display_frame, image=photo)
        img_label.image = photo  # Halte eine Referenz!
        img_label.pack(fill="both", expand=True)

    def resize_image(self, img, width, height):
        # Skaliere das Bild proportional
        img_width, img_height = img.size

        # Wenn Anzeige-Bereich noch nicht gerendert wurde
        if width <= 1 or height <= 1:
            width = 600
            height = 400

        # Berechne das Verhältnis
        ratio = min(width / img_width, height / img_height)

        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)

        return img.resize((new_width, new_height), Image.LANCZOS)

    def format_results(self, results):
        if not results:
            return "Keine Ergebnisse verfügbar."

        text = ""

        # Überprüfe, ob Cup und aperture erkannt wurden
        features = results['objects']
        cup_detected = features['Cup']['detected']
        aperture_detected = features['aperture']['detected']

        if cup_detected and aperture_detected:
            text += f"Cup und Aperture erkannt\n"
            text += f"Winkel: {results.get('angle', 0):.1f}°\n"
            text += f"Abstand: {results.get('distance', 0):.1f} px\n"

            if 'assessment_inc' in results:
                text += f"Assessment Inc: {results['assessment_inc']}"
                if 'assessment_inc_prob' in results:
                    text += f" (Konfidenz: {results['assessment_inc_prob']:.2f})"
                text += "\n"

            if 'assessment_ante' in results:
                text += f"Assessment Ante: {results['assessment_ante']}"
                if 'assessment_ante_prob' in results:
                    text += f" (Konfidenz: {results['assessment_ante_prob']:.2f})"
                text += "\n"
        else:
            if cup_detected:
                text += "Nur Cup erkannt.\n"
            if aperture_detected:
                text += "Nur Aperture erkannt.\n"
            if not cup_detected and not aperture_detected:
                text += "Keine relevanten Objekte erkannt.\n"

        return text

    def show_error(self, title, message):
        from tkinter import messagebox
        messagebox.showerror(title, message)

    def on_closing(self):
        # Bereinige Ressourcen
        self.deactivate_camera()
        self.root.destroy()


# Für Tkinter Drag & Drop-Unterstützung
try:
    # Um TkDND zu aktivieren, müssen wir die TkinterDnD-Bibliothek importieren
    # Diese muss installiert sein: pip install tkinterdnd2
    from tkinterdnd2 import DND_FILES, TkinterDnD

    root = TkinterDnD.Tk()
except ImportError:
    # Fallback ohne Drag & Drop
    root = tk.Tk()
    print("TkinterDnD2 ist nicht installiert. Drag & Drop wird nicht verfügbar sein.")
    print("Installiere es mit: pip install tkinterdnd2")

app = HipAnalysisApp(root)
root.protocol("WM_DELETE_WINDOW", app.on_closing)
root.mainloop()