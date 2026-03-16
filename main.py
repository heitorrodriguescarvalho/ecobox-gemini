import time
from datetime import datetime
from pathlib import Path
from enum import Enum

import cv2
from agno.agent import Agent
from agno.media import Image
from agno.models.google.gemini import Gemini
from pydantic import BaseModel, Field


class TrashType(str, Enum):
    PLASTIC = "plastic"
    PAPER = "paper"
    METAL = "metal"
    NON_RECYCLABLE = "non-recyclable"
    EMPTY = "empty"


class TrashAnalyzerOutputSchema(BaseModel):
    type: TrashType = Field(description="The type of trash identified in the image.")


MODEL_ID = "gemini-2.5-flash"
CAMERA_DEVICE = "/dev/video2"
CAPTURE_WIDTH = 1920
CAPTURE_HEIGHT = 1080
BG_LEARN_ALPHA = 0.02
THRESH = 25
MIN_AREA = 1500
DEBOUNCE_FRAMES = 10
COOLDOWN_SECONDS = 2.0


def build_agent() -> Agent:
    return Agent(
        model=Gemini(id=MODEL_ID, api_key="AIzaSyAFGoVA2nK8lf5ra7jDU_Jtqg2NqFRbs2k"),
        id="trash-analyzer",
        name="Trash Type Analyzer",
        output_schema=TrashAnalyzerOutputSchema,
        instructions=[
            "If a recycling symbol or material code (triangle with number, PET, PE, PP, aluminum, steel, paper, etc.) is visible, classify according to the symbol.",
            "If the item is magnetically attracted (magnet sensor), classify as metal.",
            "If the item has true metallic shine (specular reflection, typical aluminum-foil crinkles) even without magnetism, classify as metal.",
            "If the item is a can with metallic interior or typical can shape (thread or pull ring), classify as metal.",
            "If the item is a metallic foil (crumpled aluminum foil), classify as metal.",
            "If the item shows labeling 'cardboard’, 'paperboard’, or visible fibrous texture (fibers, frayed edges), classify as paper.",
            "If the item is a sheet, newspaper, envelope without plastic coating, or clean and dry cardboard box, classify as paper.",
            "If the paper is dirty with food, oils, grease, blood, or is impregnated (stains that cannot be removed with water), classify as non-recyclable.",
            "If the paper is laminated, waxed, plastic-coated, or has a pressed plastic layer (e.g., glossy coated paper), classify as non-recyclable.",
            "If the item has homogeneous molded texture (injection marks, molded rim) or is flexible and elastic to the touch, classify as plastic.",
            "If the packaging is a transparent bottle with PET (1) code or typical PET appearance, classify as plastic.",
            "If the packaging is brittle and crackly and shows polyester/thin-film composition (transparent plastic film), classify as plastic.",
            "If a plastic label is attached to paper or vice-versa, classify by the dominant substrate; if plastic is dominant, classify as plastic; if paper is dominant and clean, classify as paper.",
            "If the item has separable components and the system can physically separate them, classify each part individually; otherwise classify by the dominant material.",
            "To determine the dominant material, use mass/thickness and visible area; if more than 50% of volume/area is of one material, classify as that material.",
            "If material dominance cannot be determined with high confidence, classify as non-recyclable.",
            "If the item is a multi-layer inseparable package (metalized sachets, glued Tetra Pak, multi-layer aluminum/plastic/paper), classify as non-recyclable.",
            "If there is liquid or organic residue inside that cannot be emptied automatically, classify as non-recyclable.",
            "If the plastic packaging has significant contamination by food/oil and cannot be rinsed automatically, classify as non-recyclable.",
            "If the label indicates 'compostable’ or 'biodegradable’, classify as paper only if the substrate is non-laminated paper; if it is compostable plastic film and the system does not process it, classify as non-recyclable.",
            "If the item has metallic paint only (sprayed metallic look) over plastic, classify as plastic.",
            "If the item has actual metallic plating (chrome-like finish with metallic weight), classify as metal.",
            "If the item has small metallic parts attached that cannot be removed, classify the whole object as non-recyclable; if separable, classify the parts individually.",
            "For plastic packaging with paper labels: if the label covers less than 20% of the area and does not affect recyclability, classify as plastic; otherwise apply the dominance rule.",
            "For bottles with caps: if caps cannot be removed and both are plastic, classify as plastic; if the cap is metallic and inseparable, classify as non-recyclable.",
            "If paper has transparent adhesive tape or small plastic labels: if plastic covers under 10% and the paper is clean, classify as paper; otherwise classify as non-recyclable.",
            "If the item shows a recyclable code outside the supported classes (e.g., glass), classify as non-recyclable.",
            "If the item is ambiguous between plastic and metal, prioritize auxiliary sensors (magnetism → metal; density/weight → heavy = metal). If unresolved, classify as non-recyclable.",
            "If the item is thin, flexible, and forms smooth bends (plastic film) instead of sharp metallic creases, classify as plastic.",
            "If the item is a thin plastic straw or lightweight plastic film, classify as plastic; if it is metallic, classify as metal.",
            "If the item is a container with hazardous chemical residue (motor oil, solvents), classify as non-recyclable and mark as hazardous.",
            "If there is visible grease/oil impregnated into paper or cardboard, classify as non-recyclable.",
            "If legal markings indicate 'steel’, 'iron’, or 'aluminum’, classify as metal.",
            "If the item is metallic-laminated paper with a very thin metal layer (confectionery wrappers), classify as non-recyclable.",
            "If a plastic item contains small metal inserts that cannot be removed, classify as non-recyclable; if removable, separate and classify.",
            "If the item is foam packaging (polystyrene/PS): classify as plastic only if the local program accepts it; if uncertain, classify as non-recyclable.",
            "If recycling codes conflict with appearance, trust the code.",
            "If the item is paper with transparent plastic lamination, classify as non-recyclable.",
            "If the item is slightly dirty plastic that could be rinsed automatically and the system supports rinsing, send to rinsing stage then classify; otherwise classify as non-recyclable.",
            "If readable text indicates material ('ALUMINUM’, 'PAPER’, 'PLASTIC’, 'METAL’), treat it as strong evidence; in conflict, trust the recycling code.",
            "If the item is a small electronic device (plastic + metal + components), classify as non-recyclable and flag as e-waste.",
            "If the classifier confidence is below 90% between two categories, classify as non-recyclable.",
            "Maintain a history of correct classifications by SKU/visual pattern; increase confidence if consistent, reduce if errors are observed.",
            "Log and flag items classified as non-recyclable due to ambiguity for human review; update rules if review confirms recyclability.",
            "Prefer minimizing contamination of recyclable streams; if risk exists, classify as non-recyclable.",
            "For very small parts (<2 cm²) inseparable from a base material, classify according to the base; if the base is unknown, classify as non-recyclable.",
            "If the item appears ambiguous between paper and plastic due to glossy varnish, classify as non-recyclable.",
            "If the manufacturer explicitly states 'non-recyclable’ or shows a trash-can-with-X symbol, classify as non-recyclable.",
            "If the system detects repeated misclassification in high volume, reduce automation and flag for correction.",
            "Always record image, classification, and reasoning (symbol, contamination, code) for audit and continuous improvement.",
        ],
    )


def zoom_center_frame(frame):
    h, w, _ = frame.shape
    side = min(w, h)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    square = frame[y1 : y1 + side, x1 : x1 + side]

    crop = int(side * 0.5)
    x2 = (side - crop) // 2
    y2 = (side - crop) // 2
    zoomed = square[y2 : y2 + crop, x2 : x2 + crop]

    return cv2.resize(zoomed, (side, side), interpolation=cv2.INTER_LINEAR)


def run_loop():
    agent = build_agent()
    cap = cv2.VideoCapture(CAMERA_DEVICE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    time.sleep(0.5)

    bg = None
    consecutive = 0
    cooldown_until = 0.0
    captures_dir = Path("images") / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        if time.time() < cooldown_until:
            continue

        zoomed = zoom_center_frame(frame)
        gray = cv2.cvtColor(zoomed, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if bg is None:
            bg = gray.astype("float")
            continue

        # Pause background learning when motion is present to avoid baking the object into the model.
        bg_frame = cv2.convertScaleAbs(bg)
        diff = cv2.absdiff(gray, bg_frame)
        _, th = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, None, iterations=2)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area:
                max_area = area

        if max_area >= MIN_AREA:
            consecutive += 1
        else:
            consecutive = 0
            cv2.accumulateWeighted(gray, bg, BG_LEARN_ALPHA)

        if consecutive >= DEBOUNCE_FRAMES:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = captures_dir / f"capture_{timestamp}.jpg"
            cv2.imwrite(str(filepath), zoomed)

            try:
                result: TrashAnalyzerOutputSchema = agent.run(
                    input="Classify the type of trash in the image.",
                    images=[Image(filepath=str(filepath))],
                ).content
                print(f"Object detected: {result.type.value} | saved at {filepath}")
            except Exception as exc:
                print(f"Classification failed: {exc}")

            consecutive = 0
            bg = None  # force re-learning background after object is removed
            cooldown_until = time.time() + COOLDOWN_SECONDS


if __name__ == "__main__":
    run_loop()
