# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 
#╔══════════════════════════════════════════════════════════════════════════╗#
#║                                                                          ║#
#║   ██████╗ ██████╗ ██████╗ ███╗   ███╗███████╗                            ║#
#║  ██╔════╝ ╚════██╗██╔══██╗████╗ ████║██╔════╝                            ║#
#║  ██║       █████╔╝██████╔╝██╔████╔██║█████╗                              ║#
#║  ██║      ██╔═══╝ ██╔══██╗██║╚██╔╝██║██╔══╝                              ║#
#║  ╚██████╗ ███████╗██║  ██║██║ ╚═╝ ██║██║                                 ║#
#║   ╚═════╝ ╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝                                 ║#
#║                                                                          ║#
#║  ┌─────────────────────────────────────────────────────────────────┐     ║#
#║  │  Code by         : Adrien Tarquinio                             │     ║#
#║  │  Plac            : C2RMF                                        │     ║#
#║  │  Date            : Mai 2026                                     │     ║#
#║  │  Context         : Master 2 Internship                          │     ║#
#║  │                   (Advanced Imaging and Materials Appearance)   │     ║#
#║  └─────────────────────────────────────────────────────────────────┘     ║#
#║                                                                          ║#
#║                      ~~ Glossy Measurement ~~                            ║#
#║                                                                          ║#
#║ Project led by : Clotilde Boust (clotilde.boust@culture.gouv.fr)         ║#
#╚══════════════════════════════════════════════════════════════════════════╝#
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # 

"""
acquisitionV4.py
-------------------
Simplified acquisition script with manual ROI selection.
Auto-exposure V4: targets max(ROI)=243 ADU and min(ROI)=13 ADU
(geometric mean of both correction factors — replaces mean=220 of V3).
Outputs:
- <SampleName>_<measurement>.csv: angle theta_i(deg) | ADU
- Calibration_<SampleName>.csv: angle theta_i(deg) | ADU
- <folder>/<name>/graph_<measurement>.png

Compatible with Windows and Mac.
"""

from pypylon import pylon # type: ignore
import cv2 # type: ignore
import serial # type: ignore
import time
import numpy as np
import csv
import math
import os
import sys
import platform
import matplotlib.pyplot as plt # type: ignore

ADU_MAX_TARGET = 243.0   # Target maximum of ROI (ADU) 95 % of 8bits dynamic
ADU_MIN_TARGET =  13.0   # Target minimum of ROI (ADU) 05 % of 8bits dynamic
# ─────────────────────────────────────────────
# Interactive ROI selection
# ─────────────────────────────────────────────

def select_roi_interactive(img, cx, cy, u, led_num, window_name="Caméra"):
    """
Displays the image with a measurement square that the user can move.

Keys:
  Arrow keys (↑ ↓ ← →) : move by 1 pixel
  W/Z  S  A/Q  D       : move by 10 pixels
  Enter or Space       : confirm and continue

Returns the updated (cx, cy).
"""
    cx, cy = int(cx), int(cy)
    h, w   = img.shape[:2]

    # Arrow key codes depending on the platform
    is_windows = platform.system() == "Windows"
    if is_windows:
        KEY_UP    = 2490368
        KEY_DOWN  = 2621440
        KEY_LEFT  = 2424832
        KEY_RIGHT = 2555904
    else:
        # macOS / Linux
        KEY_UP    = 63232   # or 65362 depending terminal
        KEY_DOWN  = 63233   # or 65364
        KEY_LEFT  = 63234   # or 65361
        KEY_RIGHT = 63235   # or 65363
        KEY_UP2   = 65362
        KEY_DOWN2 = 65364
        KEY_LEFT2 = 65361
        KEY_RIGHT2= 65363

    STEP_FINE   = 1    # Arrow
    STEP_COARSE = 10   # WASD / ZQSD

    title = f"{window_name} - LED {led_num} | Arrow=1px  WASD=10px  Entry=Validate"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    display_h = 700
    display_w = int(display_h * w / h)
    cv2.resizeWindow(title, display_w, display_h)

    while True:
        # Drawing the ROI on a copy
        vis = img.copy()
        # Measurement rectangle
        cv2.rectangle(vis, (cx - u, cy - u), (cx + u, cy + u), 255, 2)
        # Central cross
        cv2.drawMarker(vis, (cx, cy), 200, cv2.MARKER_CROSS, 20, 1)
        # Coordinate text
        cv2.putText(vis, f"CX={cx}  CY={cy}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
        cv2.putText(vis, "Arrow keys/WASD=move   Entry=Validate", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 200, 2)
        cv2.imshow(title, vis)

        key_ex = cv2.waitKeyEx(0)   # Extended key code (arrows)
        key    = key_ex & 0xFF       # ASCII code (letters)

        # ── Arrows ──────────────────────────────────────────────
        up_codes    = [KEY_UP]
        down_codes  = [KEY_DOWN]
        left_codes  = [KEY_LEFT]
        right_codes = [KEY_RIGHT]
        if not is_windows:
            up_codes   += [KEY_UP2]
            down_codes += [KEY_DOWN2]
            left_codes += [KEY_LEFT2]
            right_codes+= [KEY_RIGHT2]

        if key_ex in up_codes:
            cy = max(u, cy - STEP_FINE)
        elif key_ex in down_codes:
            cy = min(h - u - 1, cy + STEP_FINE)
        elif key_ex in left_codes:
            cx = max(u, cx - STEP_FINE)
        elif key_ex in right_codes:
            cx = min(w - u - 1, cx + STEP_FINE)

        # ── WASD / ZQSD ──────────────────────────────────────────
        elif key in [ord('w'), ord('z')]:
            cy = max(u, cy - STEP_COARSE)
        elif key == ord('s'):
            cy = min(h - u - 1, cy + STEP_COARSE)
        elif key in [ord('a'), ord('q')]:
            cx = max(u, cx - STEP_COARSE)
        elif key == ord('d'):
            cx = min(w - u - 1, cx + STEP_COARSE)

        # ── Confirm ───────────────────────────────────────────────
        elif key in [13, 32]:   # Entrée (13) ou Espace (32)
            print(f"  ROI validated : CX={cx}  CY={cy}")
            break

    cv2.destroyWindow(title)
    return cx, cy


# ─────────────────────────────────────────────
# Initial inputs
# ─────────────────────────────────────────────

PORT_DEFAUT = "/dev/tty.usbmodem2101"
use_default = input(f"Use the default port ({PORT_DEFAUT}) ? (y/n) : ").strip().lower()
if use_default not in ["oui", "o", "y", ""]:
    PORT_DEFAUT = input("Enter serial port : ").strip()


ZONE_MM    = int(input('Measurement area (side of the square) in mm: '))
DIR_SCRIPT = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────
# Helpers Arduino
# ─────────────────────────────────────────────

PIN_MAPPING = [6, 5, 4, 3, 2, 9, 1, 0, 14, 15, 7, 8, 19, 10, 12, 11, 13, 18, 17, 16]

def send_command(arduino, command):
    arduino.write(command.encode())
    arduino.flush()

def control_pin(arduino, pin_number, state):
    if pin_number < 0 or pin_number >= len(PIN_MAPPING):
        print(f"  ⚠️  Invalid pin number : {pin_number}")
        return
    send_command(arduino, f"{pin_number} {state}\n")
    print(f"  Pin {pin_number} → {'HIGH' if state == 1 else 'LOW'}")

# ─────────────────────────────────────────────
# Helper caméra
# ─────────────────────────────────────────────

def grab_resized_image(camera, expo_us, scale, timeout_margin_ms=2000, max_retries=3):
    """
    Captures an image with robust handling of GigE buffer errors.
    - timeout_margin_ms increased to 2000 ms for long exposures
    - max_retries: number of retry attempts in case image grabbing fails

    """
    timeout_ms = max(3000, min(int(expo_us / 1000) + timeout_margin_ms, 30000))
    camera.ExposureTime.SetValue(float(expo_us))

    for attempt in range(max_retries):
        # S'assurer que la caméra n'est pas déjà en train de graber
        if camera.IsGrabbing():
            camera.StopGrabbing()

        try:
            camera.StartGrabbingMax(1, pylon.GrabStrategy_LatestImageOnly)
            grab = camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
            try:
                if not grab.GrabSucceeded():
                    print(f"  ⚠️  Grab failed (attempt {attempt+1}/{max_retries}) : {grab.ErrorDescription}")
                    grab.Release()
                    time.sleep(0.2 * (attempt + 1))  # attente croissante avant retry
                    continue
                img = grab.Array.copy()  # copie explicite avant release
            finally:
                grab.Release()

            if img is None or img.size == 0:
                continue

            return cv2.resize(img, (0, 0), fx=scale, fy=scale)

        except Exception as e:
            print(f"  ⚠️  Exception grab (attempt {attempt+1}/{max_retries}) : {e}")
            if camera.IsGrabbing():
                camera.StopGrabbing()
            time.sleep(0.3 * (attempt + 1))

    print("  ❌  The grab failed completely after", max_retries, "attempts.")
    return None

# ─────────────────────────────────────────────
# Camera initialization
# ─────────────────────────────────────────────

tl_factory = pylon.TlFactory.GetInstance()
print("Camera search…")
while True:
    devices = tl_factory.EnumerateDevices()
    if devices:
        print("  Camera detected :", devices[0].GetFriendlyName())
        break
    time.sleep(1)

camera = pylon.InstantCamera(tl_factory.CreateFirstDevice())
camera.Open()
camera.PixelFormat.SetValue("Mono8")

# ── Buffer configuration (to be done ONLY ONCE after Open) ──────────────
camera.MaxNumBuffer = 20  # 20 buffers to absorb network spikes

# ── GigE network optimizations (packet loss reduction) ────────────
try:
    # Inter-Packet Delay: reduces network congestion (value in ticks, ~1000–5000)
    camera.GevSCPD.SetValue(1000)
    print(f"  GevSCPD (InterPacketDelay) = {camera.GevSCPD.GetValue()}")
except Exception:
    pass

try:
    # Frame Retention: maximum time (µs) to receive a complete frame
    # Increase if the "incompletely grabbed" error persists (often due to a value that is too low by default)
    camera.GevStreamChannelSelector.SetValue("StreamChannel0")
    fr = camera.GevSCFTD.GetValue()
    camera.GevSCFTD.SetValue(max(fr, 200000))  # au moins 200 ms
    print(f"  GevSCFTD (FrameTransmissionDelay) = {camera.GevSCFTD.GetValue()}")
except Exception:
    pass

try:
    # FrameRetention: frame reception timeout (in µs)
    camera.GevStreamChannelSelector.SetValue("StreamChannel0")
    camera.GevSCBWA.SetValue(True)   # autoriser la bande passante maximale
except Exception:
    pass

for attr, val in [("ExposureAuto", "Off"), ("ExposureTimeMode", "Common")]:
    try:
        getattr(camera, attr).SetValue(val)
    except Exception:
        pass

try:
    camera.AcquisitionFrameRateEnable.SetValue(False)
except Exception:
    pass

try:
    camera.Gamma.SetValue(2.2)
except Exception:
    pass

EXPO_MIN = camera.ExposureTime.GetMin()
EXPO_MAX = min(camera.ExposureTime.GetMax(), 10_000_000_000.0)
print(f" Minimal Exposition = {EXPO_MIN:.0f} us  |  Maximal Exposition = {EXPO_MAX:.0f} µs")

EXPO_INI = 5000
VAL1     = 0.8

# Default ROI parameters
U   = int(88 * VAL1 * ZONE_MM / 5.0)
CX  = int(760 * VAL1)
CY  = int(600 * VAL1) + 120

# ─────────────────────────────────────────────
# Arduino initialization
# ─────────────────────────────────────────────

arduino = serial.Serial(PORT_DEFAUT, 9600, timeout=1)
time.sleep(1)
print("Arduino connected to", PORT_DEFAUT)

quest = input("Turn off all LEDs at startup? (y/n): ").strip().lower()
if quest in ["oui", "o", "y", "yes", ""]:
    print("LEDs switched off…")
    for i in range(1, 20):
        control_pin(arduino, PIN_MAPPING[20 - i], 0)
        time.sleep(1)

# ─────────────────────────────────────────────
# Incident Angle
# ─────────────────────────────────────────────

angle = np.zeros(20)
for i in range(1, 20):
    if i < 12:
        angle[i] = (i - 1) * 2.5
    else:
        angle[i] = (i - 6) * 5.0


# ─────────────────────────────────────────────
# MAIN LOOP — returns here for each new measurement
# ─────────────────────────────────────────────

while True:

    nom = input("\nEnter the sample name (without extension):").strip()
    if not nom:
        print("Invalid name, stop.")
        sys.exit(1)

    serie = input("Enter the name of the measurement series (folder): ").strip()
    if not serie:
        print("Invalid serial number, stop.")
        sys.exit(1)

    mode = input("Mode: 0 = Calibration |  other = How many measurement? → ").strip()
    is_calibration = (mode == "0")
    nbRep = int(mode)
    # ── Output folder: Results/<series>/ next to the script ──
    DIR_RESULTS = os.path.join(DIR_SCRIPT, "Results", serie)
    os.makedirs(DIR_RESULTS, exist_ok=True)
    print(f"  Output folder : {DIR_RESULTS}")

    DIR_IMAGES = os.path.join(DIR_RESULTS, "images")
    os.makedirs(DIR_IMAGES, exist_ok=True)
    print(f"  Images folder : {DIR_IMAGES}")

    fichcalib = os.path.join(DIR_RESULTS, f"calib_{serie}_{int(ZONE_MM)}mm.npy")

    if not os.path.exists(serie):
        os.makedirs(serie)

    # ── Reset ROI to default values for each measurement ──
    U  = int(88 * VAL1 * ZONE_MM / 5.0)
    CX = int(760 * VAL1)
    CY = int(600 * VAL1) + 120

    # ─────────────────────────────────────────────
    # Loading calibration
    # ─────────────────────────────────────────────

    calib = np.zeros(20)
    if not is_calibration:
        if os.path.exists(fichcalib):
            calib = np.load(fichcalib)
            print("Calibration loaded :", fichcalib)
        else:
            print(f"⚠️  File '{fichcalib}' not found — values ​​are 0.")

    # ─────────────────────────────────────────────
    # MANUAL ROI SELECTION
    # Step 1: LED 1 turned on
    # ─────────────────────────────────────────────

    print("\n─── ROI Selection on LED 1 ───")
    control_pin(arduino, PIN_MAPPING[19], 1)   # LED 1
    time.sleep(2)

    # Fast auto-exposure to obtain a usable image
    expo_roi = EXPO_INI
    for _ in range(20):
        img_roi = grab_resized_image(camera, expo_roi, VAL1)
        if img_roi is None:
            expo_roi = min(expo_roi * 2, EXPO_MAX)
            continue
        roi_test = cv2.blur(img_roi, (20, 20))[CY-U:CY+U, CX-U:CX+U].astype(np.float32)
        cur_max = np.max(roi_test)
        cur_min = np.min(roi_test)
        print(f"  auto-expo ROI : {expo_roi:.0f} µs  max={cur_max:.1f}  min={cur_min:.1f}")
        if cur_max < 5:
            expo_roi = min(expo_roi * 5, EXPO_MAX)
        elif cur_max > ADU_MAX_TARGET:
            expo_roi = max(expo_roi * ADU_MAX_TARGET / cur_max, EXPO_MIN)
        else:
            k_max = ADU_MAX_TARGET / cur_max if cur_max > 0 else 1.0
            k_min = ADU_MIN_TARGET / cur_min if cur_min > 1 else 1.0
            k = math.sqrt(k_max * k_min)   # mean geometrique des deux facteurs de correction
            expo_roi = max(EXPO_MIN, min(expo_roi * k, EXPO_MAX))
            if 0.98 <= k <= 1.02:          # converge : les deux cibles atteintes a ~2%
                break
        if expo_roi >= EXPO_MAX or expo_roi <= EXPO_MIN:
            break

    img_roi = grab_resized_image(camera, int(expo_roi), VAL1)
    if img_roi is not None:
        print("  → Position the square on the measurement area, then press Enter.")
        CX, CY = select_roi_interactive(img_roi, CX, CY, U, led_num=1)

    control_pin(arduino, PIN_MAPPING[19], 0)   # turn off LED 1
    time.sleep(1)

    # ─────────────────────────────────────────────
    # Step 2: LED 19 turned on — verification / adjustment
    # ─────────────────────────────────────────────

    print("\n─── ROI Verification on LED 19 ───")
    control_pin(arduino, PIN_MAPPING[1], 1)    # LED 19
    time.sleep(2)

    expo_roi = EXPO_INI
    for _ in range(20):
        img_roi = grab_resized_image(camera, expo_roi, VAL1)
        if img_roi is None:
            expo_roi = min(expo_roi * 2, EXPO_MAX)
            continue
        roi_test = cv2.blur(img_roi, (20, 20))[CY-U:CY+U, CX-U:CX+U].astype(np.float32)
        cur_max = np.max(roi_test)
        cur_min = np.min(roi_test)
        print(f"  auto-expo ROI : {expo_roi:.0f} µs  max={cur_max:.1f}  min={cur_min:.1f}")
        if cur_max < 5:
            expo_roi = min(expo_roi * 5, EXPO_MAX)
        elif cur_max > ADU_MAX_TARGET:
            expo_roi = max(expo_roi * ADU_MAX_TARGET / cur_max, EXPO_MIN)
        else:
            k_max = ADU_MAX_TARGET / cur_max if cur_max > 0 else 1.0
            k_min = ADU_MIN_TARGET / cur_min if cur_min > 1 else 1.0
            k = math.sqrt(k_max * k_min)   # mean geometrique des deux facteurs de correction
            expo_roi = max(EXPO_MIN, min(expo_roi * k, EXPO_MAX))
            if 0.98 <= k <= 1.02:          # converge : les deux cibles atteintes a ~2%
                break
        if expo_roi >= EXPO_MAX or expo_roi <= EXPO_MIN:
            break

    img_roi = grab_resized_image(camera, int(expo_roi), VAL1)
    if img_roi is not None:
        print("  → Adjust if necessary, then press Enter.")
        CX, CY = select_roi_interactive(img_roi, CX, CY, U, led_num=19)

    control_pin(arduino, PIN_MAPPING[1], 0)    # turn off LED 19
    time.sleep(1)

    print(f"\n✅  Final ROI : CX={CX}  CY={CY}  U={U}")

    # ─────────────────────────────────────────────
    # ACQUISITION LOOP
    # ─────────────────────────────────────────────

    expo = EXPO_INI
    plt.ion()

    if is_calibration:
        nbRep = 1

    while nbRep > 0:
        # ── Reset arrays for each repetition ────────────────────────
        valabs = np.zeros(20)
        mesdef = np.zeros(20)
        mesure1_tab = np.zeros(20)   # white
        mesure0_tab = np.zeros(20)   # black
        angles_acquis  = []
        valeurs_acquis = []

        # ── Initialization of the real-time plot ─────────────────────
        fig_live, ax_live = plt.subplots(figsize=(9, 6))

        if is_calibration:
            line_live, = ax_live.plot([], [], linestyle='-', marker='o', markersize=7,
                                       markeredgewidth=1.5, color='#1E90FF',
                                       label="Absolute Calibration Values")
            ax_live.set_title(f"Calibration in Time — [{nom}]")
            ax_live.set_ylabel("(ADU_ON - ADU_OFF)/expo")
        else:
            line_live, = ax_live.plot([], [], linestyle='-', marker='o', markersize=7,
                                       markeredgewidth=1.5, color='#FFA500',
                                       label="ADU")
            ax_live.set_title(f"Acquisition in Time — {mode}  [{nom}]")
            ax_live.set_ylabel("(ADU_ON - ADU_OFF)/expo")

        ax_live.set_xlabel("Incident Angle θi (°)")
        ax_live.set_xlim(0, 65)
        ax_live.set_xticks(np.arange(0, 70, 5))
        ax_live.grid(True, which='both', linestyle=':', linewidth=0.8)
        ax_live.legend()
        fig_live.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)

        for i in range(1, 20):
            print(f"\n===== LED {i}  |  theta_i = {angle[i]:.1f}° =====")

            control_pin(arduino, PIN_MAPPING[20 - i], 1)
            time.sleep(5)

            # ── Auto-exposition (cibles : max=243 ADU, min=13 ADU) ──────────
            expo = max(EXPO_MIN, min(expo, EXPO_MAX))
            for _ in range(20):
                img3 = grab_resized_image(camera, expo, VAL1)
                if img3 is None:
                    expo = min(expo * 2, EXPO_MAX)
                    continue
                roi = cv2.blur(img3, (20, 20))[CY-U:CY+U, CX-U:CX+U].astype(np.float32)
                cur_max = np.max(roi)
                cur_min = np.min(roi)
                print(f"  auto-exposition : {expo:.0f} µs  max={cur_max:.1f}  min={cur_min:.1f}")
                if cur_max < 5:
                    expo = min(expo * 5, EXPO_MAX)
                elif cur_max > ADU_MAX_TARGET:
                    expo = max(expo * ADU_MAX_TARGET / cur_max, EXPO_MIN)
                else:
                    k_max = ADU_MAX_TARGET / cur_max if cur_max > 0 else 1.0
                    k_min = ADU_MIN_TARGET / cur_min if cur_min > 1 else 1.0
                    k = math.sqrt(k_max * k_min)   # moyenne geometrique des deux facteurs
                    expo = max(EXPO_MIN, min(expo * k, EXPO_MAX))
                    if 0.98 <= k <= 1.02:          # converge : les deux cibles atteintes a ~2%
                        break
                if expo >= EXPO_MAX or expo <= EXPO_MIN:
                    break

            expo = int(expo)
            print(f"  → Exposure Time Retained : {expo} µs")

            # ── Image with LED turned on ────────────────────────────────────────
            img3 = grab_resized_image(camera, expo, VAL1)
            if img3 is None:
                print(f"  ⚠️  Missing Image for LED {i}")
                mesure1 = 0.0
            else:
                img_blur = cv2.blur(img3, (20, 20))
                roi = img_blur[CY-U:CY+U, CX-U:CX+U].astype(np.float32)
                mesure1 = float(np.mean(roi))
                print(f"  Measurement LED ON : {mesure1:.2f}")

                cv2.putText(img_blur, f"LED {i}, exposition: {expo} µs", (650, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, 150, 2)
                cv2.rectangle(img_blur, (CX-U, CY-U), (CX+U, CY+U), 50, 2)
                png_name = f"{nom}_LED{i:02d}.png"
                cv2.imwrite(os.path.join(DIR_IMAGES, png_name), img_blur)
                print(f"  📷 Image saved : {png_name}")

                h, l = img_blur.shape[:2]
                lw = int(600 * l / h)
                cv2.namedWindow("Caméra", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Caméra", lw, 600)
                cv2.imshow("Caméra", img_blur)
                cv2.waitKey(1)

            # ── LED off (dark) ───────────────────────────────────────
            control_pin(arduino, PIN_MAPPING[20 - i], 0)
            time.sleep(1)

            img3 = grab_resized_image(camera, expo, VAL1)
            if img3 is None:
                mesure0 = 0.0
            else:
                roi = cv2.blur(img3, (20, 20))[CY-U:CY+U, CX-U:CX+U].astype(np.float32)
                mesure0 = float(np.mean(roi))

            # ── Absolute value ────────────────────────────────────────────
            # ── Save white / black values ────────────────────────────────
            mesure1_tab[i] = mesure1   # white
            mesure0_tab[i] = mesure0   # black

            # ── Absolute value ────────────────────────────────────────────
            mesure_nette = mesure1 - mesure0
            valabs[i] = (mesure_nette / expo)

            if not is_calibration:
                mesdef[i] = ((valabs[i]))

            print(f"  theta_i={angle[i]:.1f}°  valabs={valabs[i]:.4f}  "
                + (f"(ADU_ON - ADU_OFF)/expo ={mesdef[i]:.4f}" if not is_calibration else "(calibration)"))

            # ── Real-time plot update ────────────────────────
            angles_acquis.append(angle[i])
            valeurs_acquis.append(valabs[i] if is_calibration else mesdef[i])

            line_live.set_xdata(angles_acquis)
            line_live.set_ydata(valeurs_acquis)

            if len(valeurs_acquis) > 0:
                y_max_live = max(valeurs_acquis) if max(valeurs_acquis) != 0 else 1
                y_min_live = min(valeurs_acquis)
                marge = abs(y_max_live - y_min_live) * 0.15 if y_max_live != y_min_live else abs(y_max_live) * 0.15 + 0.01
                ax_live.set_ylim(y_min_live - marge, y_max_live + marge)

            ax_live.set_title(
                f"{'Calibration' if is_calibration else mode}  [{nom}]"
                f"  —  LED {i}/19  θ={angle[i]:.1f}°"
            )
            fig_live.canvas.draw()
            fig_live.canvas.flush_events()
            plt.pause(0.5)

        # ─────────────────────────────────────────────
        # Cleaning windows before saving
        # ─────────────────────────────────────────────
        cv2.destroyWindow("Caméra")   # Close the camera window from the loop
        cv2.waitKey(1)                 # Flush pending OpenCV events
        plt.close(fig_live)            # Close the real-time plot
        plt.ioff()                     # Switch back to non-interactive mode

        # ─────────────────────────────────────────────
        # Save CSV
        # ─────────────────────────────────────────────
        if is_calibration:
            csv_calib = os.path.join(DIR_RESULTS, f"Calibration_{nom}.csv")
            with open(csv_calib, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter=";")
                writer.writerow(["theta_i(deg)", "Mesure1_white", "Mesure0_black", "(ADU_ON - ADU_OFF)/us"])
                for i in range(1, 20):
                    writer.writerow([
                        angle[i],
                        mesure1_tab[i],
                        mesure0_tab[i],
                        valabs[i]
                    ])
            print(f"\n✅ Calibration Saved : '{csv_calib}'")

            np.save(fichcalib, valabs)
            print(f"✅ Numpy Data : '{fichcalib}'")

            # ── Final calibration graph ───────────────────────────────
            angles_plot  = [angle[i]  for i in range(1, 20)]
            valeurs_plot = [valabs[i] for i in range(1, 20)]

            y_max = max(valeurs_plot) if max(valeurs_plot) != 0 else 1
            y_min = min(valeurs_plot)

            if y_max < 0.01:     major = 0.001
            elif y_max < 0.1:    major = 0.01
            elif y_max < 1:      major = 0.1
            elif y_max < 10:     major = 1
            elif y_max < 35:     major = 5
            else:                major = 10

            y_max_grid = math.ceil(y_max / major) * major
            y_min_grid = math.floor(y_min / major) * major

            fig_final, ax_final = plt.subplots(figsize=(9, 6))
            ax_final.plot(angles_plot, valeurs_plot,
                        linestyle='-', marker='o', markersize=7,
                        markeredgewidth=1.5, color='#1E90FF',
                        label="Calibrated values")
            ax_final.set_title(f"Calibration (θr=14°) — [{nom}]")
            ax_final.set_xlabel("Incident Angle θi (°)")
            ax_final.set_ylabel("(ADU_ON - ADU_OFF)/expo")
            ax_final.set_xlim(0, 65)
            ax_final.set_xticks(np.arange(0, 70, 5))
            ax_final.set_ylim(min(y_min_grid, 0), y_max_grid)
            ax_final.set_yticks(np.arange(min(y_min_grid, 0), y_max_grid + major, major))
            ax_final.grid(True, which='both', linestyle=':', linewidth=0.8)
            ax_final.legend()
            fig_final.tight_layout()

            nom_graph = os.path.join(DIR_RESULTS, f"Calibrated_plot.png")
            fig_final.savefig(nom_graph, dpi=300)
            print(f"✅ Calibrated Plot Saved : {nom_graph}")
            plt.show(block=True)
            plt.close(fig_final)

            # Ans = str(input("New measurement ? (y/n):"))
            # if Ans in ["oui", "o", "y", ""]:
            #     continue  # New measurement → return to sample name
            # else:
            #     break
            
        else:
            csv_mesure = os.path.join(DIR_RESULTS, f"{nom}_{mode}.csv")
            with open(csv_mesure, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter=";")
                writer.writerow(["theta_i(deg)", "Mesure1_white", "Mesure0_black", "(ADU_ON - ADU_OFF)/us"])
                for i in range(1, 20):
                    writer.writerow([
                        angle[i],
                        mesure1_tab[i],
                        mesure0_tab[i],
                        mesdef[i]
                    ])
            print(f"\n✅ Measurement Saved : '{csv_mesure}'")

            # ── Final measurement graph ────────────────────────────────────
            angles_plot  = [angle[i]  for i in range(1, 20)]
            valeurs_plot = [mesdef[i] for i in range(1, 20)]

            y_max = max(valeurs_plot) if max(valeurs_plot) != 0 else 1
            y_min = min(valeurs_plot)

            if y_max < 1:        major = 0.1
            elif y_max < 10:     major = 1
            elif y_max < 35:     major = 5
            else:                major = 10

            y_max_grid = math.ceil(y_max / major) * major
            y_min_grid = math.floor(y_min / major) * major

            fig_final, ax_final = plt.subplots(figsize=(9, 6))
            ax_final.plot(angles_plot, valeurs_plot,
                        linestyle='-', marker='o', markersize=7,
                        markeredgewidth=1.5, color='#FFA500',
                        label=" measured - calibrated")
            ax_final.set_title(f"Measurements (θr=14°) - {mode}  [{nom}]")
            ax_final.set_xlabel("Incident Angle θi (°)")
            ax_final.set_ylabel("(ADU_ON - ADU_OFF)/expo")
            ax_final.set_xlim(0, 65)
            ax_final.set_xticks(np.arange(0, 70, 5))
            ax_final.grid(True, which='both', linestyle=':', linewidth=0.8)
            ax_final.legend()
            fig_final.tight_layout()

            nom_graph = os.path.join(DIR_RESULTS, f"plot_{nom}_{mode}.png")
            fig_final.savefig(nom_graph, dpi=300)
            print(f"✅ Plot Save : {nom_graph}")
            plt.show(block=True)
            plt.close(fig_final)

        nbRep = nbRep - 1
        mode = str(nbRep)

    Ans = str(input("New measurement ? (y/n):"))
    if Ans in ["oui", "o", "y", ""]:
        continue  # new measurement → return to sample name
    else:
        break

# ─────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────

cv2.destroyAllWindows()
camera.Close()
arduino.close()
print("\nAcquisition Ended.")