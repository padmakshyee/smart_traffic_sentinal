"""
======================================================================
 TEST SCRIPT - Downloads and Tests Real Traffic Images
 Save this as: test_real_image.py
======================================================================
"""

import os
import sys
import cv2
import numpy as np
import urllib.request

sys.path.insert(0, os.getcwd())


def download_with_headers(url, filepath):
    """Download image with browser headers"""
    req = urllib.request.Request(url, headers={
        'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                      'AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/120.0.0.0 Safari/537.36'),
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
        'Referer': 'https://www.google.com/'
    })
    with urllib.request.urlopen(req, timeout=15) as resp:
        with open(filepath, 'wb') as f:
            f.write(resp.read())
    return True


def download_images():
    """Download real traffic images"""
    print("=" * 60)
    print("  DOWNLOADING REAL TRAFFIC IMAGES")
    print("=" * 60)
    
    test_dir = "test_images"
    os.makedirs(test_dir, exist_ok=True)
    
    created = []
    
    sources = [
        {
            "name": "real_traffic_1.jpg",
            "urls": [
                "https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?w=800&q=80",
            ]
        },
        {
            "name": "real_traffic_2.jpg",
            "urls": [
                "https://images.unsplash.com/photo-1558618666-fcd25c85f82e?w=800&q=80",
                "https://images.unsplash.com/photo-1558981806-ec527fa84c39?w=800&q=80",
            ]
        },
        {
            "name": "real_motorcycle.jpg",
            "urls": [
                "https://images.unsplash.com/photo-1558981806-ec527fa84c39?w=800&q=80",
                "https://images.unsplash.com/photo-1571188654248-7a89213915f7?w=800&q=80",
            ]
        }
    ]
    
    for source in sources:
        filepath = os.path.join(test_dir, source["name"])
        
        if os.path.exists(filepath):
            print(f"  [EXISTS]  {source['name']}")
            created.append(filepath)
            continue
        
        for url in source["urls"]:
            try:
                print(f"  Downloading {source['name']}...", end=" ")
                download_with_headers(url, filepath)
                img = cv2.imread(filepath)
                if img is not None and img.shape[0] > 50:
                    print("SUCCESS ✓")
                    created.append(filepath)
                    break
                else:
                    os.remove(filepath)
                    print("Invalid, trying next...")
            except Exception as e:
                print(f"Failed")
                continue
        else:
            print(f"  [FAILED]  {source['name']}")
    
    # Also create enhanced synthetic images
    print("\n  Creating enhanced test images...")
    created.extend(create_synthetic_images(test_dir))
    
    return created


def create_synthetic_images(test_dir):
    """Create enhanced synthetic test images"""
    created = []
    
    # ── Scene 1: Multiple cars on road ──
    print("  [1/3] Highway scene with vehicles...")
    img = np.zeros((640, 800, 3), dtype=np.uint8)
    
    # Sky gradient
    for y in range(250):
        b = max(0, min(255, int(200 - y * 0.2)))
        g = max(0, min(255, int(180 - y * 0.15)))
        r = max(0, min(255, int(160 - y * 0.1)))
        img[y, :] = [b, g, r]
    
    # Ground
    img[250:300, :] = [70, 130, 50]
    
    # Road with texture
    road = np.random.randint(70, 90, (340, 800, 3), dtype=np.uint8)
    img[300:640, :] = road
    
    # Lane markings
    cv2.rectangle(img, (0, 300), (800, 305), (255, 255, 255), -1)
    cv2.rectangle(img, (0, 635), (800, 640), (255, 255, 255), -1)
    for x in range(0, 800, 80):
        cv2.rectangle(img, (x, 465), (x + 40, 475), (255, 255, 255), -1)
    
    # Car 1 - Blue sedan
    cv2.rectangle(img, (100, 370), (280, 440), (50, 100, 180), -1)
    pts1 = np.array([[120, 370], [140, 330], [240, 330], [260, 370]], np.int32)
    cv2.fillPoly(img, [pts1], (50, 110, 190))
    cv2.circle(img, (140, 445), 18, (30, 30, 30), -1)
    cv2.circle(img, (140, 445), 8, (60, 60, 60), -1)
    cv2.circle(img, (240, 445), 18, (30, 30, 30), -1)
    cv2.circle(img, (240, 445), 8, (60, 60, 60), -1)
    
    # Car 2 - Red car
    cv2.rectangle(img, (380, 365), (560, 438), (40, 40, 180), -1)
    pts2 = np.array([[400, 365], [415, 320], [535, 320], [550, 365]], np.int32)
    cv2.fillPoly(img, [pts2], (50, 50, 190))
    cv2.circle(img, (420, 443), 18, (30, 30, 30), -1)
    cv2.circle(img, (420, 443), 8, (60, 60, 60), -1)
    cv2.circle(img, (520, 443), 18, (30, 30, 30), -1)
    cv2.circle(img, (520, 443), 8, (60, 60, 60), -1)
    
    # Car 3 - White car
    cv2.rectangle(img, (620, 370), (770, 440), (200, 200, 210), -1)
    pts3 = np.array([[635, 370], [648, 332], [750, 332], [758, 370]], np.int32)
    cv2.fillPoly(img, [pts3], (210, 210, 220))
    cv2.circle(img, (650, 445), 18, (30, 30, 30), -1)
    cv2.circle(img, (650, 445), 8, (60, 60, 60), -1)
    cv2.circle(img, (740, 445), 18, (30, 30, 30), -1)
    cv2.circle(img, (740, 445), 8, (60, 60, 60), -1)
    
    # Trees
    for x in range(50, 800, 100):
        cv2.circle(img, (x, 230), 35, (30, 100, 30), -1)
        cv2.rectangle(img, (x - 4, 255), (x + 4, 295), (50, 70, 30), -1)
    
    path1 = os.path.join(test_dir, "synthetic_highway.jpg")
    cv2.imwrite(path1, img)
    created.append(path1)
    print(f"    Saved: {path1}")
    
    # ── Scene 2: Intersection with traffic light ──
    print("  [2/3] Intersection scene...")
    img2 = np.zeros((640, 800, 3), dtype=np.uint8)
    
    # Sky
    img2[0:200, :] = [200, 180, 160]
    
    # Roads
    cv2.rectangle(img2, (0, 300), (800, 520), (80, 80, 80), -1)
    cv2.rectangle(img2, (280, 200), (520, 640), (80, 80, 80), -1)
    cv2.rectangle(img2, (280, 300), (520, 520), (80, 80, 80), -1)
    
    # Lane lines
    for x in range(0, 280, 60):
        cv2.rectangle(img2, (x, 400), (x + 30, 410), (255, 255, 255), -1)
    for x in range(520, 800, 60):
        cv2.rectangle(img2, (x, 400), (x + 30, 410), (255, 255, 255), -1)
    for y in range(520, 640, 60):
        cv2.rectangle(img2, (395, y), (405, y + 30), (255, 255, 255), -1)
    
    # Stop line
    cv2.rectangle(img2, (280, 510), (520, 520), (255, 255, 255), -1)
    
    # Traffic light
    cv2.rectangle(img2, (530, 160), (540, 350), (60, 60, 60), -1)
    cv2.rectangle(img2, (518, 160), (552, 290), (40, 40, 40), -1)
    cv2.circle(img2, (535, 185), 12, (0, 0, 220), -1)    # Red ON
    cv2.circle(img2, (535, 225), 12, (0, 60, 0), -1)      # Yellow OFF
    cv2.circle(img2, (535, 265), 12, (0, 60, 0), -1)      # Green OFF
    cv2.circle(img2, (535, 185), 18, (0, 0, 100), 2)      # Glow
    
    # Car at intersection (running red)
    cv2.rectangle(img2, (310, 350), (490, 430), (40, 150, 40), -1)
    pts4 = np.array([[330, 350], [345, 310], [455, 310], [470, 350]], np.int32)
    cv2.fillPoly(img2, [pts4], (50, 160, 50))
    cv2.circle(img2, (360, 435), 16, (30, 30, 30), -1)
    cv2.circle(img2, (440, 435), 16, (30, 30, 30), -1)
    
    # Motorcycle with rider (no helmet)
    cv2.rectangle(img2, (140, 365), (220, 415), (30, 30, 30), -1)
    cv2.circle(img2, (155, 420), 15, (20, 20, 20), -1)
    cv2.circle(img2, (205, 420), 15, (20, 20, 20), -1)
    cv2.rectangle(img2, (165, 345), (195, 375), (0, 0, 150), -1)
    cv2.circle(img2, (180, 330), 12, (200, 170, 140), -1)  # Bare head!
    
    # Pedestrian
    cv2.circle(img2, (95, 465), 10, (200, 170, 140), -1)
    cv2.rectangle(img2, (88, 475), (102, 520), (50, 50, 180), -1)
    cv2.line(img2, (95, 520), (87, 560), (50, 50, 180), 3)
    cv2.line(img2, (95, 520), (103, 560), (50, 50, 180), 3)
    
    # Another car
    cv2.rectangle(img2, (560, 360), (720, 425), (180, 60, 60), -1)
    pts5 = np.array([[575, 360], [585, 325], [700, 325], [710, 360]], np.int32)
    cv2.fillPoly(img2, [pts5], (190, 70, 70))
    cv2.circle(img2, (595, 430), 15, (30, 30, 30), -1)
    cv2.circle(img2, (685, 430), 15, (30, 30, 30), -1)
    
    path2 = os.path.join(test_dir, "synthetic_intersection.jpg")
    cv2.imwrite(path2, img2)
    created.append(path2)
    print(f"    Saved: {path2}")
    
    # ── Scene 3: Motorcycle with 2 riders (no helmets) ──
    print("  [3/3] Motorcycle violation scene...")
    img3 = np.zeros((640, 800, 3), dtype=np.uint8)
    
    # Sky
    for y in range(250):
        b = max(0, min(255, int(190 - y * 0.15)))
        g = max(0, min(255, int(175 - y * 0.12)))
        r = max(0, min(255, int(155 - y * 0.08)))
        img3[y, :] = [b, g, r]
    
    # Ground
    img3[250:300, :] = [65, 125, 45]
    
    # Road
    road3 = np.random.randint(72, 88, (340, 800, 3), dtype=np.uint8)
    img3[300:640, :] = road3
    
    # Road markings
    cv2.rectangle(img3, (0, 300), (800, 305), (255, 255, 255), -1)
    cv2.rectangle(img3, (0, 635), (800, 640), (255, 255, 255), -1)
    for x in range(0, 800, 80):
        cv2.rectangle(img3, (x, 465), (x + 40, 475), (255, 255, 255), -1)
    
    # Large motorcycle
    cv2.rectangle(img3, (280, 380), (480, 470), (30, 30, 30), -1)
    cv2.circle(img3, (310, 475), 28, (20, 20, 20), -1)
    cv2.circle(img3, (310, 475), 12, (60, 60, 60), -1)
    cv2.circle(img3, (450, 475), 28, (20, 20, 20), -1)
    cv2.circle(img3, (450, 475), 12, (60, 60, 60), -1)
    
    # Rider 1 - NO helmet
    cv2.rectangle(img3, (345, 365), (380, 400), (0, 0, 160), -1)
    cv2.circle(img3, (362, 345), 14, (200, 170, 140), -1)  # Bare head
    
    # Rider 2 - NO helmet
    cv2.rectangle(img3, (400, 368), (435, 400), (160, 40, 40), -1)
    cv2.circle(img3, (417, 348), 13, (190, 160, 130), -1)  # Bare head
    
    # Background car
    cv2.rectangle(img3, (550, 390), (700, 455), (150, 50, 50), -1)
    pts6 = np.array([[560, 390], [570, 360], [690, 360], [695, 390]], np.int32)
    cv2.fillPoly(img3, [pts6], (160, 60, 60))
    cv2.circle(img3, (585, 460), 14, (30, 30, 30), -1)
    cv2.circle(img3, (670, 460), 14, (30, 30, 30), -1)
    
    # Buildings
    cv2.rectangle(img3, (0, 100), (100, 260), (140, 135, 155), -1)
    cv2.rectangle(img3, (700, 80), (800, 260), (150, 145, 165), -1)
    for y in range(120, 240, 40):
        cv2.rectangle(img3, (15, y), (35, y + 25), (100, 140, 180), -1)
        cv2.rectangle(img3, (55, y), (75, y + 25), (100, 140, 180), -1)
    
    path3 = os.path.join(test_dir, "synthetic_motorcycle_violation.jpg")
    cv2.imwrite(path3, img3)
    created.append(path3)
    print(f"    Saved: {path3}")
    
    return created


def run_tests(image_paths):
    """Run the traffic analyzer on images"""
    print("\n" + "=" * 60)
    print("  RUNNING TRAFFIC VIOLATION SYSTEM")
    print("=" * 60)
    
    try:
        from traffic_analyzer import TrafficMonitorSystem
    except ImportError as e:
        print(f"\n  ERROR: Cannot import traffic_analyzer.py")
        print(f"  Make sure both files are in the same folder!")
        print(f"  Error: {e}")
        return
    
    system = TrafficMonitorSystem()
    
    for img_path in image_paths:
        if not os.path.exists(img_path):
            print(f"\n  Skipping (not found): {img_path}")
            continue
        
        print(f"\n{'─' * 55}")
        print(f"  Processing: {os.path.basename(img_path)}")
        print(f"{'─' * 55}")
        
        try:
            result = system.process_image(img_path)
            system.display_results(result)
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
    
    # Generate final report
    system.generate_final_report()


# ══════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  TRAFFIC VIOLATION SYSTEM - COMPREHENSIVE TEST")
    print("=" * 60)
    print(f"  Working Directory: {os.getcwd()}\n")
    
    # Check main file exists
    if not os.path.exists("traffic_analyzer.py"):
        print("  ERROR: 'traffic_analyzer.py' not found!")
        print(f"  Navigate to: cd C:\\Users\\Prabin\\Desktop\\traffic_violation-system")
        sys.exit(1)
    
    # Download/create images
    images = download_images()
    
    if images:
        print(f"\n  Total images ready: {len(images)}")
        run_tests(images)
    else:
        print("\n  No images available for testing")
    
    print("\n" + "=" * 60)
    print("  TEST COMPLETE!")
    print("=" * 60)