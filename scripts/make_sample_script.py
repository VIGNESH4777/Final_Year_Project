"""
Create sample handwritten answer scripts (scanned-looking PDFs, no text layer)
plus the matching exam definition, for demos and end-to-end tests.

The handwriting uses fonts that were held out of OCR training, so the demo
measures recognition on unseen writing styles.

    python scripts/make_sample_script.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "ml" / "ocr" / "fonts"
OUT = ROOT / "samples"

EXAM = {
    "title": "Machine Learning - Internal Assessment II",
    "subject": "Machine Learning",
    "questions": [
        {"number": 1, "max_marks": 5, "reference_source": "teacher",
         "question": "What is overfitting and how can it be reduced?",
         "reference_answer": "Overfitting occurs when a model learns the training data too well, including its noise, "
                             "so it performs well on training data but poorly on unseen test data. It can be reduced "
                             "by regularization, dropout, early stopping, cross validation or using more training data."},
        {"number": 2, "max_marks": 5, "reference_source": "teacher",
         "question": "Explain the backpropagation algorithm.",
         "reference_answer": "Backpropagation trains a neural network by computing the gradient of the loss function "
                             "with respect to every weight using the chain rule. The error is propagated backward from "
                             "the output layer to the input layer and the weights are updated with gradient descent."},
        {"number": 3, "max_marks": 5, "reference_source": "teacher",
         "question": "Differentiate between supervised and unsupervised learning.",
         "reference_answer": "Supervised learning trains a model on labelled data where each input has a known output, "
                             "for example classification and regression. Unsupervised learning uses unlabelled data and "
                             "finds hidden patterns or structure, for example clustering and dimensionality reduction."},
        {"number": 4, "max_marks": 5, "reference_source": "teacher",
         "question": "What is the role of an activation function in a neural network?",
         "reference_answer": "An activation function introduces non linearity into the network so that it can learn "
                             "complex patterns. Without it the network would behave like a linear model. Common "
                             "activation functions are ReLU, sigmoid and tanh."},
    ],
}

STUDENTS = [
    {"file": "sample_answer_script.pdf", "font": "Kalam-Light.ttf", "name": "Arjun Kumar", "roll": "21AD001", "answers": {
        1: "Overfitting happens when a model learns the training data too well including the noise. "
           "It gives high accuracy on training data but performs poorly on new test data. "
           "We can reduce it using regularization, dropout and early stopping.",
        2: "Backpropagation is used to train neural networks. It finds the gradient of the loss with "
           "respect to each weight using the chain rule and sends the error backward from output layer "
           "to input layer. Then weights are updated by gradient descent.",
        3: "In supervised learning the data is labelled, so every input has an output, like classification. "
           "Unsupervised learning has no labels and it finds patterns, like clustering.",
        4: "Activation function decides if a neuron fires. Example sigmoid.",
    }},
    {"file": "sample_answer_script_2.pdf", "font": "IndieFlower-Regular.ttf", "name": "Priya S", "roll": "21AD047", "answers": {
        1: "Overfitting means the model is very simple and cannot learn the training data properly.",
        2: "Backpropagation moves the error backward through the network and changes the weights.",
        3: "Supervised learning uses labelled data. Unsupervised learning uses unlabelled data to find "
           "groups such as clustering.",
        4: "It adds non linearity so the network can learn complex patterns, otherwise it is just a "
           "linear model. Examples are ReLU and sigmoid and tanh.",
    }},
]


def write_page(lines: list[str], font_path: Path, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    W, H, top, gap = 1240, 1754, 150, 68
    page = Image.new("L", (W, H), 250)
    d = ImageDraw.Draw(page)
    for y in range(top + gap, H - 60, gap):  # ruled sheet
        d.line([(60, y), (W - 60, y)], fill=205, width=2)
    d.line([(110, 40), (110, H - 40)], fill=190, width=2)
    font = ImageFont.truetype(str(font_path), 40)
    y = top + gap - 46
    for line in lines:
        x = 130 + rng.randint(-4, 6)
        for word in line.split(" "):
            dy = rng.randint(-3, 3)
            d.text((x, y + dy), word, font=font, fill=rng.randint(20, 55))
            x += font.getlength(word + " ") + rng.randint(-2, 5)
        y += gap
    img = np.array(page)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-1.2, 1.2), 1)  # scanner skew
    img = cv2.warpAffine(img, M, (W, H), borderValue=245)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    noise = np.random.default_rng(seed).normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if font.getlength(t) > width and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def make(student: dict, seed: int):
    fp = FONTS / student["font"]
    font = ImageFont.truetype(str(fp), 40)
    lines = [f"Name: {student['name']}   Roll No: {student['roll']}", ""]
    for q in EXAM["questions"]:
        body = wrap(student["answers"][q["number"]], font, 1000)
        lines += [f"Q{q['number']}. " + body[0]] + body[1:] + [""]
    per_page = 22
    pages = [lines[i:i + per_page] for i in range(0, len(lines), per_page)]
    imgs = [Image.fromarray(write_page(p, fp, seed + k)) for k, p in enumerate(pages)]
    out = OUT / student["file"]
    imgs[0].save(out, "PDF", resolution=150, save_all=True, append_images=imgs[1:])
    imgs[0].save(OUT / (Path(student["file"]).stem + "_page1.jpg"), quality=85)
    print(f"{out.name}: {len(imgs)} page(s)")


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "sample_exam.json").write_text(json.dumps({**EXAM, "student_name": STUDENTS[0]["name"],
                                                      "roll_number": STUDENTS[0]["roll"]}, indent=2))
    truth = {s["file"]: s["answers"] for s in STUDENTS}
    (OUT / "ground_truth_answers.json").write_text(json.dumps(truth, indent=2))
    for i, s in enumerate(STUDENTS):
        make(s, 100 * (i + 1))


if __name__ == "__main__":
    main()
