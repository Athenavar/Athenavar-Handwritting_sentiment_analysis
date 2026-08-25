import cv2
import numpy as np
import os
import csv

CLEANED_DIR = r'D:\kannada_cleaned'

class HandwritingAnalyzer:
    def __init__(self, image_path, label_path=None):
        self.image_path = image_path
        self.image      = cv2.imread(image_path)
        self.gray       = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.thresh     = None
        self.word       = None
        if label_path and os.path.exists(label_path):
            with open(label_path, 'r', encoding='utf-8') as f:
                self.word = f.read().strip()

    def preprocess(self):
        _, self.thresh = cv2.threshold(
            self.gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        self.thresh = cv2.medianBlur(self.thresh, 3)
        return self.thresh

    def get_baseline_angle(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5:
            return 0.0
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        return round(float(angle), 2)

    def get_pressure(self):
        stroke_pixels = self.thresh[self.thresh > 0]
        if len(stroke_pixels) == 0:
            return 0.0
        return round(float(np.mean(stroke_pixels)), 2)

    def get_letter_size(self):
        contours, _ = cv2.findContours(
            self.thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return 0.0
        heights = [cv2.boundingRect(c)[3] for c in contours if cv2.contourArea(c) > 10]
        return round(float(np.mean(heights)), 2) if heights else 0.0

    def get_stroke_density(self):
        total_pixels  = self.thresh.size
        stroke_pixels = np.count_nonzero(self.thresh)
        return round(stroke_pixels / total_pixels, 4) if total_pixels > 0 else 0.0

    def get_slant(self):
        coords = np.column_stack(np.where(self.thresh > 0))
        if len(coords) < 5:
            return 0.0
        # Fix: extract scalar values properly
        [vx, vy, x, y] = cv2.fitLine(coords, cv2.DIST_L2, 0, 0.01, 0.01)
        slant = float(np.degrees(np.arctan2(float(vy), float(vx))))
        return round(slant, 2)

    def calculate_sentiment(self, angle, pressure, size, density, slant):
        score  = 0
        traits = []

        if angle > 2.0:
            score += 1
            traits.append("Rising Baseline (Optimistic)")
        elif angle < -2.0:
            score -= 1
            traits.append("Falling Baseline (Pessimistic)")

        if pressure > 200:
            score -= 0.5
            traits.append("Heavy Pressure (Stressed)")
        elif pressure < 150:
            score += 0.5
            traits.append("Light Pressure (Calm)")

        if size > 30:
            score += 0.5
            traits.append("Large Letters (Confident)")
        elif size < 10:
            score -= 0.5
            traits.append("Small Letters (Anxious)")

        if density > 0.3:
            score -= 0.5
            traits.append("High Density (Tense)")
        elif density < 0.1:
            score += 0.5
            traits.append("Low Density (Relaxed)")

        if score >= 1:
            sentiment = "POSITIVE"
        elif score <= -1:
            sentiment = "NEGATIVE"
        else:
            sentiment = "NEUTRAL"

        return sentiment, round(score, 2), traits

    def analyze(self):
        self.preprocess()
        angle    = self.get_baseline_angle()
        pressure = self.get_pressure()
        size     = self.get_letter_size()
        density  = self.get_stroke_density()
        slant    = self.get_slant()
        sentiment, score, traits = self.calculate_sentiment(
            angle, pressure, size, density, slant
        )
        return {
            'image'    : os.path.basename(self.image_path),
            'word'     : self.word or 'Unknown',
            'angle'    : angle,
            'pressure' : pressure,
            'size'     : size,
            'density'  : density,
            'slant'    : slant,
            'score'    : score,
            'sentiment': sentiment,
            'traits'   : ' | '.join(traits)
        }


def analyze_full_dataset():
    img_path = os.path.join(CLEANED_DIR, 'images')
    lbl_path = os.path.join(CLEANED_DIR, 'labels')
    out_csv  = r'D:\kannada_results_full.csv'

    images      = sorted(os.listdir(img_path))
    total       = len(images)
    results     = []
    errors      = 0

    print(f"Starting full dataset analysis: {total} images\n")

    for i, img_file in enumerate(images):
        if (i + 1) % 1000 == 0:
            print(f"  Progress: {i+1}/{total} ({round((i+1)/total*100, 1)}%)")

        stem     = os.path.splitext(img_file)[0]
        img_full = os.path.join(img_path, img_file)
        lbl_full = os.path.join(lbl_path, stem + '.txt')

        try:
            analyzer = HandwritingAnalyzer(img_full, lbl_full)
            result   = analyzer.analyze()
            results.append(result)
        except Exception as e:
            errors += 1

        # Save every 5000 to avoid losing progress
        if len(results) % 5000 == 0 and len(results) > 0:
            mode = 'w' if len(results) == 5000 else 'a'
            with open(out_csv, mode, newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                if mode == 'w':
                    writer.writeheader()
                writer.writerows(results[-5000:])
            print(f"  Saved checkpoint: {len(results)} rows written")

    # Save remaining results
    remaining = results[-(len(results) % 5000):] if len(results) % 5000 != 0 else []
    if remaining:
        with open(out_csv, 'a', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writerows(remaining)

    # Final summary
    sentiments = [r['sentiment'] for r in results]
    positive   = sentiments.count('POSITIVE')
    neutral    = sentiments.count('NEUTRAL')
    negative   = sentiments.count('NEGATIVE')

    print(f"\n{'='*55}")
    print(f"  Total analyzed   : {len(results)}")
    print(f"  POSITIVE         : {positive} ({round(positive/len(results)*100, 1)}%)")
    print(f"  NEUTRAL          : {neutral}  ({round(neutral/len(results)*100, 1)}%)")
    print(f"  NEGATIVE         : {negative} ({round(negative/len(results)*100, 1)}%)")
    print(f"  Errors skipped   : {errors}")
    print(f"  Results saved to : {out_csv}")
    print(f"{'='*55}")

if __name__ == "__main__":
    analyze_full_dataset()